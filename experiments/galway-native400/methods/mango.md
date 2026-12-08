# MANGO with turfgrass semantic labels

This audit describes the completed raw MANGO translation model. It retains MANGO's modified contrastive losses and rotated-patch discriminator. Divot labels condition feature losses; outputs have no hard pixel lock.

## Paper, implementation and licensing

Coholich, Wit, Azarcon and Kira, [Sim2real Image Translation Enables Viewpoint-Robust Policies from Fixed-Camera Datasets](https://arxiv.org/abs/2601.09605), 2026. The paper introduces MANGO in a robot-viewpoint setting; the present turfgrass adaptation is a different task. Code is the [authors' repository at 88631bc08ee62385cc2ebc2fd2202fd1b53f5666](https://github.com/jmcoholich/mango-release/tree/88631bc08ee62385cc2ebc2fd2202fd1b53f5666). The audited checkout was clean. Original code is under its [MIT license](https://github.com/jmcoholich/mango-release/blob/88631bc08ee62385cc2ebc2fd2202fd1b53f5666/LICENSE); the upstream README also declares third-party Apache 2.0 components. It references NOTICE/LICENSES paths absent from this checkout, so this audit does not certify complete third-party licensing. No upstream model/loss implementation is vendored here.

[mango.json](mango.json) binds the actual model/options files and project adapter. [mango_labels.py](../../../src/turfgrass_sim2real/mango_labels.py) provides only the project-owned saved-mask mapping and ignore adapter, to be injected around an externally installed upstream criterion.

## Executed model and labels

G is upstream9-block residual, ngf=64, instance norm, anti-aliased down/up, Xavier0.02, tanh RGB and no dropout. D uses native `netD=patch`, ndf=128, n_layers_D=3, D_patch_size=36:121 native 36 × 36 patches per 400 × 400 image with upstream arbitrary bilinear random rotations. This is not CUT's full-image basic discriminator. F has seven 256-dimensional MLP heads: five encoder and two decoder heads. Batch size 1, no replay pool, no proprioception, no pretrained network and no LoRA rank. Unlike CUT/FastCUT, MANGO does not have a matched initial G/D/F fingerprint with those methods.

The frozen renderer masks produce:

| Saved pixel condition | Feature label |
|---|---|
|Visible cavity P within valid V|1|
|Valid V outside P|0|
|Invalid/unknown, outside V|255, ignored|

Label 0 is **not certified grass**: it includes valid non-cavity content. There are two semantic classes, not three. This is unrelated to the five/six-class PlantCLEF morphotype heads used for evaluation. Labels follow the same source H/V flips as RGB.

The shared criterion is wrapped **before** its initialization backward pass. For source encoder/inter-image and decoder/intra-image criteria, feature centres labeled 255 are removed from both anchors and negatives. The criterion has a private shallow options copy; its `num_patches` is temporarily set to retained N and restored in `finally`, while model/netF's256-sample budget remains unchanged. Calls with no segmentation, or with all centres valid, pass through unchanged. Filtering is declared only for batch 1 and fails if fewer than two centres remain. It does not zero the input image or remove invalid neighbours from convolutional receptive fields.

## Executed objective and optimizer

```text
L_G = L_LSGAN
    +(modified_encoder_NCE_A +modified_encoder_NCE_B)/2
    +(0.5*decoder_intra_NCE_A_layer 28
       +1.0*decoder_intra_NCE_A_layer 31)/2.
```

GAN and encoder NCE weights are 1. Encoder layers are 0,4,8,12,16, with 256 features each, temperature 0.07 and zero soft-CE smoothing. Modified encoder NCE uses dot-product threshold 0.9 and scale 0.5. Source decoder intra-NCE uses soft_CE_param=1.0. Real-domain identity NCE is enabled but has no real segmentation labels. The upstream target intra result is not added. No RGB/Sobel divot preservation term or cycle/pixel identity term is added. A positive intra-NCE scalar alone is not evidence that labels improve preservation.

G, D and F use separate Adam optimizers with betas (0.5, 0.999) and zero weight decay. The initial rates are 0.0002 for D and 0.0001 for G and F. They stay constant for 10,000 updates and decay linearly through 20,000, reaching `2e-8` for D and `1e-8` for G and F. Over the first 500 updates of the continuation, D warms from `2e-6` toward `1e-5` and then stays there. G and F use half of D's rate during continuation. All three Adam counters reach 25,000.

A center 64 × 64 A/B/A_seg warmup creates all seven MLP heads, makes no Adam update, clears gradients, then resets seed 20261206. Actual updates use full 400 × 400. Full G/D/F, optimizer and RNG states are checkpointed every 100 updates and restored for continuation. The memory-recovery adapter recomputes generator activations using non-reentrant checkpointing with `preserve_rng_state=True`; it does not change the declared objective. That adapter must be retained for faithful runtime reconstruction.

Arithmetic is FP32, PyTorch 2.5.1+cu121; upstream AMP is disabled. TF32 and cuDNN benchmark are off, deterministic cuDNN on, two CPU threads. Upstream `opt.deterministic=False` deliberately retains its arbitrary bilinear discriminator rotations. Internal rotations and feature draws are not matched to CUT/FastCUT, even though external image order/flips are shared.

## Data and comparison scope

The [frozen cohort](../README.md#frozen-data) contains 3,176 synthetic training crops, 91 real training crops, 100 synthetic validation crops and 34 real validation crops. The models use native 400 × 400 RGB and original rectified real targets. The split holds out render families and real captures. See the [experiment record](../README.md) for the appearance-based selection and reserved synthetic test split.

The reported checkpoint is at 25,000 global updates. All four longer runs share external source and target draws and flip flags from updates 20,001 through 25,000. CUT, FastCUT and MANGO also share their first 20,000 external draws. CycleGAN used different earlier draws and learning rates. One run per recipe gives a fixed-update pilot comparison with differing compute budgets and training objectives.

The 100 exports are direct generator outputs converted from tanh RGB to 8-bit PNG by rounding and clamping. The validation outputs were inspected repeatedly during development. The [evaluation tables](../results/README.md) describe appearance and synthetic divot preservation on this split.

## Artifact verification and replay

The [method record](mango.json) identifies the archived source files, checkpoint, receipt and raw-export manifest by SHA-256. It also records the executed settings and schedule. The original plans pin file bytes, including their line endings. The Git revision describes the source checkout. Exact training replay requires the archived runners, private input data, saved state and corresponding runtime. The historical commands below use quoted placeholders for those local artifacts.

Historical commands below describe the archived orchestration; they are **not executable from this public checkout alone**. Replace `<ARCHIVED_CODE>` with the preserved code tree and retain its required guarded runtime/data configuration; placeholders do not make those scripts relocatable.

The original run plans bound source SHA-256 values rather than a Git revision. Checkout revisions cited below were verified locally during this publication audit; the pinned source files define the executed version if a checkout differs. Public availability of a fork revision was not verified. Different CUDA/library/hardware combinations need numerical revalidation; bit-identical GPU replay is not promised.

Historical guarded orchestration uses the memory adapter and matched controller:

```text
python "<ARCHIVED_CODE>/galway_gan_matched_25000_20261207/resume_mango_low_memory.py" run --through 20000
python "<ARCHIVED_CODE>/galway_gan_matched_25000_20261207/run_comparison.py" verify
python "<ARCHIVED_CODE>/galway_gan_matched_25000_20261207/run_comparison.py" run
```

An archived extension child interface is:

```text
python "<ARCHIVED_CODE>/galway_gan_matched_25000_20261207/resume_mango_low_memory.py" extension-worker --arm mango --target 25000 --anchor "<PRIVATE_PARENT_20000_RECEIPT>" --anchor-sha256 "<PINNED_SHA>" --stage "<UNIQUE_STAGE>" --deadline "<UNIX_SECONDS>"
```

These commands require the pinned historical runtime, inputs, code and parent guardian; they are not public one-command training entry points. The upstream paper's robotics defaults are not interchangeable with this saved turfgrass preset. Artifact identity can be checked without importing any model:

```python
import hashlib
from pathlib import Path
path = Path("<PRIVATE_ARCHIVE>/<artifact-relative-path>")
assert hashlib.sha256(path.read_bytes()).hexdigest() == "<sha256-from-method-json>"
```

Checkpoint continuation requires the saved full training state and matching data/source/plan contracts, not only generator weights. The archived guardian permits one GPU worker at a time and monitors resources. Its machine-specific paths/guards are not a portable launcher shipped here.
