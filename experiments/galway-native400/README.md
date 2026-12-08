# Galway Bay native 400 × 400 pilot

The study tests unpaired synthetic-to-real RGB translation for turfgrass with visible divots. The synthetic sources are 4608 × 3456 renders with 16, 24 and 32 mm mowing-height settings. The target pool comes from the 28 October 2026 Galway Bay surveys. It uses native crops from original lens-rectified RGB and applies an RGB greenness rule to the surrounding turf. The model inputs are RGB. Where a method uses labels, its record identifies the source masks and where they enter the objective.

## Frozen data

| Domain | Split | Crops | Crops marked with a divot | Render families or captures |
|---|---|---:|---:|---:|
| Synthetic | Train | 3,176 | 616 | 400 |
| Synthetic | Validation | 100 | 40 | 50 |
| Real | Train | 91 | 10 | 27 |
| Real | Validation | 34 | 0 | 18 |

Synthetic render families and real capture identities are disjoint between training and validation. The synthetic test families were reserved and excluded from this pilot. Crop counts describe the staged training pools. The actual update schedules determine which pool members each run encountered.

### Selection rules

The 3,176 eligible synthetic training crops comprise 640 healthy, 1,271 fine-soil and 1,265 muddy-soil crops. Each eligible crop has at least four 96 × 96 style windows on a stride-8 grid. Each window is within valid non-cavity support and outside the 20 px dilation of the cavity. A window needs at least 50% green pixels, mean CIELAB `a*` at most −3, and at most 1% magenta and 1% clipped pixels. The validation subset takes two crops per family. For ten healthy families it takes two negatives. For 40 soil families it takes one visible-divot crop and one negative. The selection ranks candidates within each role by SHA-256 of `20261205:<original-crop-id>`.

The real crop filter uses the annotation-excluded neighbourhood in the rectified image. It excludes a 20 px margin around the coarse annotations and pixels with all RGB channels at or below 1. Eligible crops have at least 25% context. At least 70% of that context must meet HSV hue 75–165°, saturation ≥ 0.15 and value ≥ 0.10. Context mean CIELAB `a*` must be at most −8.424870777130128. The magenta and clipping fractions must each be at most 1%. A pixel counts as magenta if `min(R, B) − G > 10` and as clipped if any channel is ≤ 1 or ≥ 254 in 8-bit RGB. There must also be at least four fully supported 96 × 96 style windows satisfying the context colour rules. The selector prioritises coarse-positive crops (≥ 800 coarse-mask pixels), then greenness, mean `a*`, eligible window count and coordinates. It takes up to four crops per training capture and two per validation capture, preferring disjoint crops and permitting up to 20% pairwise overlap as a fallback. The filter measures RGB appearance. NDVI was outside this selection and training pipeline.

The archived preparation scripts can be identified by SHA-256.

| Script | SHA-256 |
|---|---|
| Native real crop preparation | `3e3e37996ac1318390d40da785cf9388df8135d5e96c1d4e11c9a95cf58841f4` |
| Synthetic eligibility and native real RGB recheck | `53ab85751f331c00548841b5e6b35025a90394c971261cc79615d3c8e275981a` |
| Pilot split lock | `809406d999983a9bc9052a9505795d14dbda12cbc368f654d9192714907b4104` |

### Input verification

- [Cohort lock](data/cohort-lock.json) records the source-manifest and public-manifest checksums and subset totals.
- [Cohort index](data/cohort.jsonl) is one row per crop, with a split-local index, group, marked-divot status and per-file RGB and mask checksums.
- [Balanced CIRCA sample](data/circa-paired-sample.json) records the exact 34 + 34 crop order and grouped classifier fold assignment using the public aliases.

To check a separately obtained cohort, stage each file as `<root>/<domain>/<split>/<patch_id>/<asset>.png` using the index. The permitted asset names are `rgb`, `divot`, `coarse`, `valid` and `style_support`. Encoded-file SHA-256 hashes verify the historical inputs. The optional pixel check verifies native dimensions and decoded RGB or grayscale bytes.

```bash
python -m pip install -e ".[images]"
python -m turfgrass_sim2real.inputs --manifest experiments/galway-native400/data/cohort.jsonl --root data/galway-native400 --split val --pixels
```

## Training records

| Method | Procedure | Machine-readable record |
|---|---|---|
| CycleGAN | [Run details](methods/cyclegan.md) | [JSON](methods/cyclegan.json) |
| CUT | [Run details](methods/cut.md) | [JSON](methods/cut.json) |
| FastCUT | [Run details](methods/fastcut.md) | [JSON](methods/fastcut.json) |
| MANGO | [Run details](methods/mango.md) | [JSON](methods/mango.json) |
| CycleGAN-Turbo | [Run details](methods/cyclegan-turbo.md) | [JSON](methods/cyclegan-turbo.json) |

The schedule generator replays the original independent source and target shuffles and horizontal and vertical flip flags. Each training phase is checked against its archived digest. CycleGAN, CUT, FastCUT and MANGO share the same draws for updates 20,001–25,000. The Turbo pilot uses the first 250 draws of the CUT-family schedule and uses a separate first-visit cache ordering.

```bash
python -m turfgrass_sim2real.schedules cut --output cut_schedule.json
python -m turfgrass_sim2real.schedules cyclegan-turbo --turbo-cache-order --output turbo_cache_schedule.json
```

The schedule files use zero-based crop indices and chronological update order. The unremapped indices correspond to `split_index` in the training rows. The Turbo cache schedule includes both index maps from cache positions to full-cohort indices. Historical trainer commands and their original software requirements are documented in the method records. The public package replays inputs, losses and scoring components. End-to-end retraining requires the archived local runners and private assets.

### Upstream source checkouts

CUT and FastCUT share one checkout. MANGO and CycleGAN-Turbo each use a separate upstream repository. To obtain the exact upstream revisions, run these commands from the repository root.

```bash
git clone --filter=blob:none --no-checkout https://github.com/taesungp/contrastive-unpaired-translation.git third_party/cut
git -C third_party/cut checkout --detach b3ac297708dfb6f7589d04662277e53c0d579c27
git clone --filter=blob:none --no-checkout https://github.com/jmcoholich/mango-release.git third_party/mango
git -C third_party/mango checkout --detach 88631bc08ee62385cc2ebc2fd2202fd1b53f5666
git clone --filter=blob:none --no-checkout https://github.com/GaParmar/img2img-turbo.git third_party/img2img-turbo
git -C third_party/img2img-turbo checkout --detach 86f54146590ffb4543c8cf85b5a36657da670924
```

Each checkout carries its authors' license terms. The Turbo initialization uses a separately licensed [SD-Turbo snapshot](https://huggingface.co/stabilityai/sd-turbo/tree/b261bac6fd2cf515557d5d0707481eafa0485ec2). The [CycleGAN run record](methods/cyclegan.md) identifies the archived local generator and discriminator by file hash.

## Evaluation

[Results and metric definitions](results/README.md) include all eight CIRCA rows, source-relative colour and edge checks and the separate fixed-kernel MMD² protocol. The comparisons use raw generated RGB. Checkpoints were evaluated on the same synthetic validation crop IDs and aligned with their original masks. The real crops form an unpaired appearance reference. This single-course pilot and the absence of marked divots in that reference limit the scope of the comparison. Establishing transfer to a divot detector requires a separate evaluation on labelled real divots.
