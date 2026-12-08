# CycleGAN with soft divot-preservation losses

This audit describes the completed **raw** CycleGAN export used in the four-method comparison. It is the classical bidirectional model with project-specific soft divot penalties. A separate retained-soil composite is not this arm.

## Paper, implementation and licensing

Zhu, Park, Isola and Efros, [Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks](https://arxiv.org/abs/1703.10593), 2017. The authors' [official implementation](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix) is a reference, but this run used a separate private local implementation checkout at commit `6c2d18723975162482b91a709144bd785f709375`. Architecture headers credit Aladdin Persson. The locally modified training files and exact architecture snapshots are bound by SHA-256 in [cyclegan.json](cyclegan.json).

**License limitation:** no LICENSE, NOTICE or COPYING file was found in that implementation's audited Git tree. The official CycleGAN repository's license must not be assumed to license the separate fork. This repository does not vendor that implementation. The project-owned mathematical loss helpers are provided in [cyclegan_preservation.py](../../../src/turfgrass_sim2real/cyclegan_preservation.py).

## Executed model and objective

A is synthetic turf and B is real Galway RGB. G_AB translates synthetic to real; G_BA translates real to synthetic. Each generator uses a 7 × 7 input convolution, channels 64/128/256 through two stride 2 downsamplers, nine residual blocks, two transpose-convolution upsamplers, a 7 × 7 RGB output and tanh. It has instance normalization and no long U-Net skip connections. Two 70-pixel PatchGAN discriminators produce 48 × 48 linear score maps for 400 × 400 input. The original discriminator class includes a sigmoid in its forward method, but the executed trainer bypasses it by calling `model(initial(x))` for least-squares GAN scores.

The joint generator loss was:

```text
L_G = L_LSGAN_AB + L_LSGAN_BA
    +10*(|G_BA(G_AB(A))-A|_1 +|G_AB(G_BA(B))-B|_1)
    + 5*(|G_BA(A)-A|_1 +|G_AB(B)-B|_1)
    +10*masked_L1(G_AB(A),A,C)
    + 5*masked_L1(Sobel(G_AB(A)),Sobel(A),E).
```

The image L1 terms are element means. With visible cavity P and valid support V, `C = dilate_ellipse7(P) & V` and `E = (dilate_ellipse11(P) & ~erode_ellipse11(P)) & V`. The masks use OpenCV's ellipse kernels and default border behaviour. Masked L1 divides by `max(1, sum(mask) * channels)`. Sobel gradients use luma `0.299R + 0.587G + 0.114B`, two signed 3 × 3 kernels divided by 8 and reflection padding. Both penalties apply to the synthetic-to-real direction and exclude invalid pixels. They encourage the generator to retain divot colour and edge structure.

Two 50-image replay pools feed detached generated images to D. The joint discriminator objective is half the sum of four least-squares terms for real/fake in both domains. One G optimizer step precedes one D optimizer step per global update. Both generators share one Adam; both discriminators share another; betas 0.5/0.999 and no weight decay. This run trains the full networks, with no pretrained weights or LoRA rank.

## Actual schedule and arithmetic

Initial random weights are a pinned saved checkpoint, with convolution Normal(0, 0.02), zero bias and seed 20261114. Batch size is 1. Source RGB and its masks share independent H/V augmentations; real RGB has separate H/V flips. Each stage draws repeated independent permutations of source and target pools, so the small real pool is revisited often.

| Update indices, zero-based | Joint G/D learning rate |
|---|---|
|0-4,999|0.0002|
|5,000-9,999|0.0002*max(0.01,(10000-index)/5000)|
|10,000-10,499|Linear 2e-6 to 1e-5,500-update warmup|
|10,500-17,499|1e-5|
|17,500-19,999|Linear 1e-5 to 2e-6|
|20,000-20,499|New500-update warmup from 2e-6 toward 1e-5|
|20,500-24,999|1e-5|

The first extension uses shuffle seed `20261206` and the continuation from 20,000 uses `20261207`. The runner restores generators, discriminators, both Adam optimizers, both AMP scalers, both replay pools and Python, NumPy, Torch and CUDA RNG state. It saves state every 100 updates. Training uses PyTorch 2.5.1+cu121 and float16 CUDA AMP with separate G and D GradScalers. TF32 and cuDNN benchmarking are disabled. Deterministic cuDNN is enabled. The final evaluated segment recorded zero skipped AMP optimizer steps.

## Data and comparison scope

The [frozen cohort](../README.md#frozen-data) contains 3,176 synthetic training crops, 91 real training crops, 100 synthetic validation crops and 34 real validation crops. The models use native 400 × 400 RGB and original rectified real targets. The split holds out render families and real captures. See the [experiment record](../README.md) for the appearance-based selection and reserved synthetic test split.

The reported checkpoint is at 25,000 global updates. All four longer runs share external source and target draws and flip flags from updates 20,001 through 25,000. CUT, FastCUT and MANGO also share their first 20,000 external draws. CycleGAN used different earlier draws and learning rates. One run per recipe gives a fixed-update pilot comparison with differing compute budgets and training objectives.

The 100 exports are direct generator outputs converted from tanh RGB to 8-bit PNG by rounding and clamping. The validation outputs were inspected repeatedly during development. The [evaluation tables](../results/README.md) describe appearance and synthetic divot preservation on this split.

## Artifact verification and replay

The [method record](cyclegan.json) identifies the archived source files, checkpoint, receipt and raw-export manifest by SHA-256. It also records the executed settings and schedule. The original plans pin file bytes, including their line endings. The Git revision describes the source checkout. Exact training replay requires the archived runners, private input data, saved state and corresponding runtime. The historical commands below use quoted placeholders for those local artifacts.

Historical commands below describe the archived orchestration; they are **not executable from this public checkout alone**. Replace `<ARCHIVED_CODE>` with the preserved code tree and retain its required guarded runtime/data configuration; placeholders do not make those scripts relocatable.

The original run plans bound source SHA-256 values rather than a Git revision. Checkout revisions cited below were verified locally during this publication audit; the pinned source files define the executed version if a checkout differs. Public availability of a fork revision was not verified. Different CUDA/library/hardware combinations need numerical revalidation; bit-identical GPU replay is not promised.

Historical guarded controller invocations were:

```text
python "<ARCHIVED_CODE>/cyclegan_mown500_highres_20261205/run_highres.py" freeze
python "<ARCHIVED_CODE>/cyclegan_mown500_highres_20261205/run_highres.py" run --target 2500
# Repeat with 5000, 7500 and 10000.
python "<ARCHIVED_CODE>/cyclegan_mown500_highres_20261205/extend_highres.py" run
python "<ARCHIVED_CODE>/cyclegan_mown500_highres_20261205/extend_to_30000.py" run
```

The final controller targets 30,000 updates and saves an intermediate checkpoint and export at 25,000. The comparison uses that intermediate snapshot. The following check verifies an archived artifact against its record.

```python
import hashlib
from pathlib import Path
path = Path("<PRIVATE_ARCHIVE>/<artifact-relative-path>")
assert hashlib.sha256(path.read_bytes()).hexdigest() == "<sha256-from-method-json>"
```

Checkpoint continuation requires the saved full training state and matching data/source/plan contracts, not only generator weights. The archived guardian permits one GPU worker at a time and monitors resources. Its machine-specific paths/guards are not a portable launcher shipped here.
