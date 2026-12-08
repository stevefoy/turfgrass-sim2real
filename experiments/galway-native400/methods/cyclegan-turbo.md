# CycleGAN-Turbo native 400 pilot

“TurboGAN” is the nickname used in this project for **CycleGAN-Turbo**. It is not a separate architecture. The completed 8 December 2026 experiment retained **250 global updates** and evaluated the fresh task initialization and updates 100 and 250.

The backbone was pretrained SD-Turbo, with fresh task adapters and learned VAE skips. Update 0 therefore means the initialized translation network, rather than a source-image identity baseline. This was a small pretrained pilot, not training a diffusion model from scratch.

## Implementation and external assets

The model came from [img2img-turbo at commit `86f54146590ffb4543c8cf85b5a36657da670924`](https://github.com/GaParmar/img2img-turbo/tree/86f54146590ffb4543c8cf85b5a36657da670924). Its code has an [MIT license](https://github.com/GaParmar/img2img-turbo/blob/86f54146590ffb4543c8cf85b5a36657da670924/LICENSE). The base is `stabilityai/sd-turbo` at revision `b261bac6fd2cf515557d5d0707481eafa0485ec2`. Its [model license](https://huggingface.co/stabilityai/sd-turbo/blob/b261bac6fd2cf515557d5d0707481eafa0485ec2/LICENSE.md) is the Stability AI Community License Agreement dated 5 July 2024. The upstream code license does not replace the base model terms. See the [pinned model card](https://huggingface.co/stabilityai/sd-turbo/blob/b261bac6fd2cf515557d5d0707481eafa0485ec2/README.md).

The [portable project objective](../../../src/turfgrass_sim2real/turbo_objective.py) contains only local author orchestration. It accepts model-forward and autocast callbacks. The four computational bodies match the archived local runner by AST comparison after allowing lazy Torch imports. It does not construct models, download weights, or provide an end-to-end training command. No upstream source, weights, or private photographs are bundled here.

## Data and schedule

The [cohort lock](../data/cohort-lock.json) describes the available 3,176 synthetic TRAIN crops and 91 real TRAIN crops. This pilot used the first 250 shared CUT-family draws. They visit **250 distinct synthetic crops from 196 parents** once each and all **91 real crops from 27 parents**. Of the real crops, 68 were visited three times and 23 twice. All RGB inputs remained native **400 × 400**, batch size one, with only the frozen independent horizontal and vertical flips. Real inputs were the original lens-rectified Galway RGB before deblurring.

The validation set contained 100 synthetic crops from 50 families, including 40 visible-divot crops, and 34 real crops from 18 parents. TRAIN and VAL parents did not overlap. The real VAL crops had no marked divots. Reserved TEST families were not used. **Training read no masks**, and had no divot, teacher, boundary, or grass-only colour preservation loss.

Generate the full-cohort index sequence and its private-cache remapping from the project root.

```sh
python -m turfgrass_sim2real.schedules cyclegan-turbo --output "<NEW_FULL_COHORT_SCHEDULE_JSON>"
python -m turfgrass_sim2real.schedules cyclegan-turbo --turbo-cache-order --output "<NEW_CACHE_ORDER_JSON>"
```

The remapped `schedule` list was checked against the exact 250 archived rows. Source and target cache order was independently checked against the public cohort RGB pixel digests. The historical prefix digest was `d4050ea96c47aaa7780b5beaf43c4c726c699816c1bbce81047fd1d09823dfd8`. The staged schedule file hash was `c3bfaa5e3ede8ef3edd09d560d62e6b776d2588024c538f0e72e370f9ddd4f76`. The historical schedule digest and file-byte hash are different conventions.

## Objective and optimization

A is synthetic and B is real. Inputs are NCHW RGB tensors scaled to `[-1, 1]`. Each global update performs the following five optimizer steps, with directional gradients accumulated before their shared step.

| Order | Optimizer | Summed directional objective |
| --- | --- | --- |
| 1 | G | Cycle RGB L1 + 10 × VGG LPIPS |
| 2 | G | 0.5 × vision-aided adversarial loss |
| 3 | G | Identity RGB L1 + VGG LPIPS |
| 4 | D | 0.25 × fake discriminator loss |
| 5 | D | 0.25 × real discriminator loss |

Both optimizers were AdamW with constant learning rate `1e-5`, betas `(0.9, 0.999)`, weight decay `0.01`, epsilon `1e-8`, and gradient norm clipping at 10. The G adversarial phase's D gradients were discarded before D optimization. The cached fake tensors for the D phase came from the adversarial forward before that G optimizer step. Summing all G terms into a single step would change the experiment.

The run optimized 10,892,752 generator parameters, with UNet LoRA rank 8 and VAE rank 4. Trainable weights stayed FP32 under BF16 autocast. GradScaler was disabled. The two vision-aided discriminators used CLIP `multilevel_sigmoid` with frozen visual encoders. LPIPS used frozen VGG weights. The one-step diffusion timestep was 999. Fixed prompts were `a computer rendered image of golf course turfgrass, viewed straight down` and `a photograph of golf course turfgrass, viewed straight down`.

Native SDPA, UNet gradient checkpointing, and 20 nonreentrant directional VAE block checkpoints were enabled. The CUDA caching allocator was capped at 75% of dedicated VRAM, with physical VRAM and host-resource gates. Eighteen duplicate parameter identities in the upstream trainable list were removed. The [machine-readable record](cyclegan-turbo.json) lists all declared numerical differences from upstream, including directional RNG ordering, smaller LoRA rank, BF16 and the fixed loader. This is not a bit-exact upstream replay.

## Stop and restoration

The first paced process stopped cleanly after update **104**. Its latest durable checkpoint was **100**. The second process restored all optimized G parameters, D decoder state and buffers, both optimizers, and saved RNG, then recomputed updates 101–104 and continued to 250 with scheduled idle time zero. The first process's scheduled sleep amount was not preserved in the archived protocol.

There are 254 append-only loss rows but 250 unique retained update IDs. Updates 101–104 appear twice. The final training trajectory contains 750 G and 500 D steps. The stop-and-recompute history performed four additional discarded global updates. A fresh task start and a resumed state are explicitly distinguished in the receipts.

| Checkpoint | SHA256 |
| --- | --- |
| Restored 100 | `d57bb6a18fa8a4ba3f8c3d872a18ffbb284b54e71fc64015a79094f8c9c4ca9b` |
| Final 250 | `3cf8bf9eb40f27b2a17087ae443d97fffa111729ed96f23f702898808c70405a` |

Both checkpoint byte digests were independently rehashed while preparing this record. The original paced driver digest was `c9fcd1573e5e35659874e86aff9f5f0f15342bbaf07ee270f356ebb64941a67e`. The resumed driver digest was `51842f988935b63c54b3d17af3bc5409e50947ede5d5d02f92d6a1783ec45e0a`.

## Evaluation and finding

Each of updates 0, 100 and 250 exported the same 100 native RGB crops. Inference used seed `7733100 + validation_index` in an isolated RNG context. Outputs used nearest-integer conversion to uint8 and range clamping only. There was no colour repair, resizing, mask compositing, or source-pixel replacement.

The fixed-kernel DINO comparison used 100 synthetic outputs against the same 34 real VAL crops, with L2-normalized embeddings and bandwidth fixed using the unchanged source and real reference. The backbone has 768 features and the five-class and six-class penultimate head spaces have 256 each.

| Image group | Backbone MMD² | Five-class MMD² | Six-class MMD² | Divot RGB MAE (0–255) | Boundary gradient cosine | Divot contrast retained |
| --- | --- | --- | --- | --- | --- | --- |
| Original source | 0.69264 | 0.59558 | 0.73014 | 0 | 1 | 1 |
| Turbo 0 | 0.72738 | 0.53137 | 0.62947 | 52.91 | -0.337 | 0.834 |
| Turbo 100 | 0.68185 | 0.54505 | 0.67077 | 52.35 | -0.314 | 0.559 |
| Turbo 250 | 0.39089 | 0.33505 | 0.46520 | 39.49 | 0.120 | 0.435 |

Divot RGB MAE uses RGB values on a 0–255 scale. Preservation measures are family-weighted source-relative appearance proxies over 40 positive crops. They are not segmentation accuracy or geometric ground truth.

The embedding gap fell by update 250, but this did **not** establish adequate preservation. About 43.5% of the original divot contrast and 20.8% of grass-edge strength remained, while the mean divot-boundary gradient cosine was only 0.120. The magenta-tail proxy was 0% at 250, which alone cannot establish realism. No downstream U-Net result was produced for this pilot. It is not an equal-budget comparison with the 25,000-update models and does not establish convergence.

The separate CIRCA-style comparison used 34 samples per domain. Its step-250 backbone MMD² was 0.51647, DINO Fréchet distance 378.70, grouped classifier AUC 1.0, and cross-domain 10-NN mixing 0.00441. These values use a different selection and per-comparison bandwidth, so they must not be substituted for the fixed-kernel 100-versus-34 MMD above.

## Replay environment and command

The recorded packages were Torch `2.3.1+cu121`, TorchVision `0.18.1+cu121`, Diffusers `0.25.1`, Transformers `4.35.2`, Accelerate `0.25.0`, PEFT `0.7.1`, Hugging Face Hub `0.20.3`, vision-aided-loss `0.1.0`, and LPIPS `0.1.4`. Exact SD-Turbo, CLIP and LPIPS assets must be obtained separately under their own terms.

The following is the archived driver's final zero-rest recipe with private locations replaced by placeholders. It is an external author-run-package command, **not an included executable**. Its native loader enforces its original private cache layout and imports a separate local author runner. A portable loader and equivalent upstream model builder are prerequisites for running elsewhere. The objective and schedule included in this repository do not by themselves provide those components.

```sh
python "<PRIVATE_RUN_PACKAGE>/run_pilot.py" \
  --steps 250 --max-seconds 3600 \
  --data-manifest "<PRIVATE_RUN_PACKAGE>/inputs/data_manifest.json" \
  --schedule "<PRIVATE_RUN_PACKAGE>/inputs/step_schedule.json" \
  --validation-manifest "<PRIVATE_RUN_PACKAGE>/inputs/validation_manifest.json" \
  --upstream "<UPSTREAM_CHECKOUT>" --output-dir "<PRIVATE_RUN_PACKAGE>/run" \
  --hf-home "<HF_CACHE>" --torch-home "<TORCH_CACHE>" \
  --rank-unet 8 --rank-vae 4 --precision bf16 \
  --gradient-checkpointing --vae-block-checkpointing \
  --cuda-memory-fraction 0.75 --learning-rate 1e-5 \
  --seed 20261116 --export-seed 7733100 \
  --prompt-a "a computer rendered image of golf course turfgrass, viewed straight down" \
  --prompt-b "a photograph of golf course turfgrass, viewed straight down" \
  --minimum-free-gib 3 --temperature-stop 80 --temperature-pause 74 \
  --temperature-resume 65 --minimum-rest 0
```

For the historical restart, use the same arguments with `--resume "<PRIVATE_RUN_PACKAGE>/run/checkpoints/step_00100.pt"` while its latest-checkpoint receipt still names checkpoint 100 and its matching hash. The current final receipt names checkpoint 250, so it cannot be passed unchanged to a checkpoint-100 restart. Preserve the checkpoint-100 receipt or create a separate audited replay package. A fresh run uses a new output directory.

Original private manifest hashes bind bytes containing paths. Relocating their paths changes those byte hashes. A portable adaptation must preserve crop order, IDs, schedule and encoded/decoded pixel digests and record the new mapping. The structured record retains the historical digests under logical artifact names, without workstation paths. Seeds and restored RNG do not promise bit-identical training on different hardware or software. The verified provenance and limitations are in [cyclegan-turbo.json](cyclegan-turbo.json).
