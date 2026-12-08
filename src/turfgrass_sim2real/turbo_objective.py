"""The project-specific objective used by the 2026-12-08 CycleGAN-Turbo pilot.

This is first-party training orchestration, not a vendored model implementation.
The caller supplies the pinned upstream forward function and autocast context.
No models, downloads, paths, CUDA initialization, or Torch import occur on import.

A is synthetic turf and B is real Galway turf. Inputs are unchanged NCHW RGB
400x400 tensors scaled to [-1, 1]. The native run used batch size one and BF16
autocast with FP32 optimized weights and a disabled GradScaler. One global update
performs THREE generator AdamW steps followed by TWO discriminator AdamW steps.
Combining all terms into one optimizer step does not reproduce this objective.
There is no divot-mask, semantic teacher, boundary, or grass-only colour loss.

The bundle needs optimizer_gen, optimizer_disc, generator_parameters,
discriminator_parameters, lpips, disc_a, disc_b, vae_a, and vae_b. Discriminators
must implement for_G and for_real keyword modes. The forward callback has the
signature forward(bundle, image, direction). The amp_context callback accepts
args and returns a context manager. For the native recipe args.precision is
'bf16'. Callers own model construction, seed, schedules, checkpoint/RNG restore,
parameter de-duplication, resource guards, validation, and image export.

Provenance is in experiments/galway-native400/methods/cyclegan-turbo.json.
Only function signatures, documentation, and lazy imports differ from the local
author runner's four computational bodies. No GPU execution is part of the
extraction verification.
"""

from __future__ import annotations

LOCAL_RUNNER_SHA256 = "7ed57a0f11514fec70f3e546ea5d27557a8f9182dd0a0a472030a246117bb127"
UPSTREAM_COMMIT = "86f54146590ffb4543c8cf85b5a36657da670924"
BASE_MODEL_REVISION = "b261bac6fd2cf515557d5d0707481eafa0485ec2"

def finite_backward(loss, scaler):
    import torch
    if not torch.isfinite(loss).all():
        raise RuntimeError('Nonfinite training loss')
    value = float(loss.detach())
    scaler.scale(loss).backward()
    return value

def clear_skip_activations(bundle):
    # These official forward helpers keep transient tensors on model attributes.
    # Clear only after backward/finished inference so freed graphs are not retained.
    for name in ['vae_a', 'vae_b']:
        bundle[name].encoder.current_down_blocks = None
        bundle[name].decoder.incoming_skip_acts = None

def optimizer_step(optimizer, params, scaler, max_norm):
    import torch
    scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_(params, max_norm, error_if_nonfinite=True)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    return float(norm)

def train_update(bundle, args, image_a, image_b, scaler, *, forward, amp_context):
    import torch
    values = {}
    optimizer_g, optimizer_d = bundle['optimizer_gen'], bundle['optimizer_disc']
    optimizer_g.zero_grad(set_to_none=True)
    optimizer_d.zero_grad(set_to_none=True)
    # Sum the two directional cycle losses before the SAME first G step.
    for tag, image, direction, inverse in [('a', image_a, 'a2b', 'b2a'), ('b', image_b, 'b2a', 'a2b')]:
        with amp_context(args):
            fake = forward(bundle, image, direction)
            reconstructed = forward(bundle, fake, inverse)
            loss = torch.nn.functional.l1_loss(reconstructed.float(), image.float())
            loss = loss + bundle['lpips'](reconstructed, image).mean() * 10
        values['cycle_' + tag] = finite_backward(loss, scaler)
        del loss, fake, reconstructed
        clear_skip_activations(bundle)
    values['grad_cycle'] = optimizer_step(optimizer_g, bundle['generator_parameters'], scaler, 10.)
    # Accumulate the two adversarial directions before the SAME second G step.
    fake_for_discriminator = {}
    for tag, image, direction, discriminator in [('b', image_a, 'a2b', bundle['disc_a']), ('a', image_b, 'b2a', bundle['disc_b'])]:
        with amp_context(args):
            fake = forward(bundle, image, direction)
            loss = discriminator(fake, for_G=True).mean() * .5
        values['gan_' + tag] = finite_backward(loss, scaler)
        fake_for_discriminator[tag] = fake.detach()
        del loss, fake
        clear_skip_activations(bundle)
    values['grad_gan'] = optimizer_step(optimizer_g, bundle['generator_parameters'], scaler, 10.)
    optimizer_d.zero_grad(set_to_none=True)  # discard D gradients accumulated by G's adversarial objective
    # Identity directions are summed before the SAME third G step.
    for tag, image, direction in [('a', image_b, 'a2b'), ('b', image_a, 'b2a')]:
        with amp_context(args):
            identity = forward(bundle, image, direction)
            loss = torch.nn.functional.l1_loss(identity.float(), image.float()) + bundle['lpips'](identity, image).mean()
        values['identity_' + tag] = finite_backward(loss, scaler)
        del loss, identity
        clear_skip_activations(bundle)
    values['grad_identity'] = optimizer_step(optimizer_g, bundle['generator_parameters'], scaler, 10.)
    # Upstream performs separate D optimizer steps on summed fake and real losses.
    for phase in ['fake', 'real']:
        for tag, discriminator, real in [('b', bundle['disc_a'], image_b), ('a', bundle['disc_b'], image_a)]:
            image = fake_for_discriminator[tag] if phase == 'fake' else real
            with amp_context(args):
                loss = discriminator(image, for_real=(phase == 'real')).mean() * .5 * .5
            values['discriminator_' + phase + '_' + tag] = finite_backward(loss, scaler)
            del loss
        values['grad_discriminator_' + phase] = optimizer_step(optimizer_d, bundle['discriminator_parameters'], scaler, 10.)
    del fake_for_discriminator
    return values
