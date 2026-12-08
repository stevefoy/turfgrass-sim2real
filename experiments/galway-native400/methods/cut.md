# CUT

This audit describes the completed raw CUT model. It uses upstream contrastive image translation without a divot RGB/Sobel penalty or a hard mask.

## Paper, implementation and licensing

Park, Efros, Zhang and Zhu, [Contrastive Learning for Unpaired Image-to-Image Translation](https://arxiv.org/abs/2007.15651), ECCV 2020, introduces both CUT and its FastCUT configuration. The [authors' repository](https://github.com/taesungp/contrastive-unpaired-translation) is the upstream reference. This run used the local [fork checkout b3ac297708dfb6f7589d04662277e53c0d579c27](https://github.com/taesungp/contrastive-unpaired-translation/tree/b3ac297708dfb6f7589d04662277e53c0d579c27). Its [BSD-2-Clause license](https://github.com/taesungp/contrastive-unpaired-translation/blob/b3ac297708dfb6f7589d04662277e53c0d579c27/LICENSE) and exact source SHA-256 values are recorded in [cut.json](cut.json). Non-training files were dirty during the publication audit; pinned training files define the executed version. No third-party model implementation is copied into this repository.

## Executed model and objective

G is the upstream `resnet_9blocks` generator with `ngf=64`, instance normalization, tanh RGB and anti-aliased downsampling and upsampling. D is the upstream three-layer `basic` discriminator with `ndf=64`. It receives full 400 × 400 RGB and produces linear LSGAN scores. F contains five learned MLP projection heads with 256-dimensional outputs. The run trains G, D and F with Xavier initialization gain 0.02, batch size one, Adam betas (0.5, 0.999) and zero dropout, replay pool size and weight decay.

CUT uses source PatchNCE and a real-domain identity PatchNCE term: `L_G=L_LSGAN+(NCE_A+NCE_B)/2`, with lambda_NCE=1. The identity term is feature contrast, not an RGB identity loss. Flip equivariance is disabled.

PatchNCE uses layers 0,4,8,12,16, with 256 sampled locations per layer, temperature 0.07, and within-image negatives. The projected key feature branch is detached by upstream PatchNCE. The trainer supplies native400 tensors directly; the dataset resize/crop defaults are bypassed. It does not read divot masks during optimization, use a pixel identity/cycle loss, apply NDVI, or paste original pixels into outputs.

CUT/FastCUT were freshly initialized with the same seed 20261206 and their G/D/F initial-state fingerprints were checked equal. A top-left 64 × 64 data-dependent forward/backward creates the lazy F MLPs; it performs no Adam update. Gradients are cleared and the seed reset afterward. Full400 inputs are used for actual updates. This warmup is an implementation detail, not a trained 64-pixel model.

## Actual schedule and arithmetic

From 0-20k both methods use the same external draw/flip schedule, source seed 20261206, batch 1, independent concatenated source/target permutations and independent H/V flips for each domain. Their five projection heads also consume internal feature-sampling randomness. A fresh same-seed initialization does not imply equal subsequent activations or gradients.

G, D and F have equal learning rates:0.0002 for the first 10k updates, then `0.0002*min(1,(20000-index)/10000)` using zero-based indices through 19,999, ending at 2e-8. At 20k the complete network/Adam/RNG state is restored. The matched continuation deliberately reheats to the CycleGAN bridge schedule:2e-6 at index 20,000, a500-update linear rise toward 1e-5, then 1e-5 through index 24,999. This is an actual continuation choice, not the paper's epoch-default schedule. State is checkpointed every 100 updates; final G/D/F Adam step counters are verified 25,000.

Arithmetic is FP32 in PyTorch 2.5.1+cu121, CUDA 12.1 build; TF32 off, cuDNN benchmark off and deterministic cuDNN on, with two CPU threads. It differs from CycleGAN's AMP arithmetic.

## Data and comparison scope

The [frozen cohort](../README.md#frozen-data) contains 3,176 synthetic training crops, 91 real training crops, 100 synthetic validation crops and 34 real validation crops. The models use native 400 × 400 RGB and original rectified real targets. The split holds out render families and real captures. See the [experiment record](../README.md) for the appearance-based selection and reserved synthetic test split.

The reported checkpoint is at 25,000 global updates. All four longer runs share external source and target draws and flip flags from updates 20,001 through 25,000. CUT, FastCUT and MANGO also share their first 20,000 external draws. CycleGAN used different earlier draws and learning rates. One run per recipe gives a fixed-update pilot comparison with differing compute budgets and training objectives.

The 100 exports are direct generator outputs converted from tanh RGB to 8-bit PNG by rounding and clamping. The validation outputs were inspected repeatedly during development. The [evaluation tables](../results/README.md) describe appearance and synthetic divot preservation on this split.

## Artifact verification and replay

The [method record](cut.json) identifies the archived source files, checkpoint, receipt and raw-export manifest by SHA-256. It also records the executed settings and schedule. The original plans pin file bytes, including their line endings. The Git revision describes the source checkout. Exact training replay requires the archived runners, private input data, saved state and corresponding runtime. The historical commands below use quoted placeholders for those local artifacts.

Historical commands below describe the archived orchestration; they are **not executable from this public checkout alone**. Replace `<ARCHIVED_CODE>` with the preserved code tree and retain its required guarded runtime/data configuration; placeholders do not make those scripts relocatable.

The original run plans bound source SHA-256 values rather than a Git revision. Checkout revisions cited below were verified locally during this publication audit; the pinned source files define the executed version if a checkout differs. Public availability of a fork revision was not verified. Different CUDA/library/hardware combinations need numerical revalidation; bit-identical GPU replay is not promised.

Historical controller invocations were:

```text
python "<ARCHIVED_CODE>/cut_fastcut_highres_overnight_20261206/run_overnight.py" run
python "<ARCHIVED_CODE>/galway_gan_matched_25000_20261207/run_comparison.py" verify
python "<ARCHIVED_CODE>/galway_gan_matched_25000_20261207/run_comparison.py" run
```

The first controller interleaves CUT and FastCUT through 20,000 updates. The matched controller verifies the parent receipts and checkpoints, the CycleGAN continuation schedule and the frozen data, then advances the specified recipes to 25,000 updates. It also coordinates MANGO. The archived CUT worker receives these arguments.

```text
python "<ARCHIVED_CODE>/galway_gan_matched_25000_20261207/train_extension.py" --arm cut --target 25000 --anchor "<PRIVATE_PARENT_20000_RECEIPT>" --anchor-sha256 "<PINNED_SHA>" --stage "<UNIQUE_STAGE>" --deadline "<UNIX_SECONDS>"
```

The parent automatically supplies stage/deadline and enforces the guarded launch contract. Do not treat this as upstream `train.py` with ordinary epoch options. Verify artifacts using the hashes in the JSON sidecar:

```python
import hashlib
from pathlib import Path
path = Path("<PRIVATE_ARCHIVE>/<artifact-relative-path>")
assert hashlib.sha256(path.read_bytes()).hexdigest() == "<sha256-from-method-json>"
```

Checkpoint continuation requires the saved full training state and matching data/source/plan contracts, not only generator weights. The archived guardian permits one GPU worker at a time and monitors resources. Its machine-specific paths/guards are not a portable launcher shipped here.
