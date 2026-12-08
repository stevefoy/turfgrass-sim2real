# Turfgrass sim-to-real

This repository records a PhD pilot on translating synthetic golf-course turfgrass into the appearance of Galway Bay survey imagery while preserving visible divots. The inputs are native 400 × 400 RGB crops from full-resolution Blender renders and lens-rectified Parrot Sequoia and Sequoia+ photographs. The pilot measures both the image-domain gap and source-relative changes to divot and grass edges.

## Evaluated methods

| Method | Retained generator updates | Implementation used |
|---|---:|---|
| [CycleGAN](experiments/galway-native400/methods/cyclegan.md) | 25,000 | Two-way local ResNet-9 implementation with masked RGB and Sobel losses around the source divot. [Paper](https://openaccess.thecvf.com/content_ICCV_2017/papers/Zhu_Unpaired_Image-To-Image_Translation_ICCV_2017_paper.pdf) |
| [CUT](experiments/galway-native400/methods/cut.md) | 25,000 | Pinned CUT implementation with PatchNCE and identity NCE. [Paper](https://arxiv.org/abs/2007.15651) |
| [FastCUT](experiments/galway-native400/methods/fastcut.md) | 25,000 | FastCUT mode of the same upstream implementation. [Paper](https://arxiv.org/abs/2007.15651) |
| [CycleGAN-Turbo](experiments/galway-native400/methods/cyclegan-turbo.md) | 0, 100, 250 | Pinned img2img-turbo with SD-Turbo initialization and a project-specific training objective. [Paper](https://arxiv.org/abs/2403.12036) |
| [MANGO](experiments/galway-native400/methods/mango.md) | 25,000 | Pinned MANGO with source semantic labels derived from synthetic turf and divot masks. [Paper](https://www.jeremiahcoholich.com/mango/) |

The four 25,000-update arms share a frozen crop pool and validation protocol. Their method records specify the schedules, initialization and optimizer settings. CycleGAN-Turbo is a separate short pilot with pretrained weights, evaluated on the same validation crops.

## Pilot results

| Raw synthetic-to-real output | Updates | DINOv2 Fréchet ↓ | CIRCA MMD² ↓ | Divot boundary gradient cosine ↑ |
|---|---:|---:|---:|---:|
| Original synthetic RGB | 0 | 641.62 | 0.7518 | 1.000 |
| CycleGAN | 25,000 | 393.00 | 0.3518 | 0.951 |
| CUT | 25,000 | 311.91 | 0.3874 | 0.700 |
| FastCUT | 25,000 | 319.81 | 0.3922 | 0.599 |
| MANGO | 25,000 | 543.30 | 0.4691 | 0.811 |
| CycleGAN-Turbo | 250 | 378.70 | 0.5165 | 0.120 |

The domain metrics use the same 34 synthetic and 34 real validation crops for every row. The boundary metric uses 40 synthetic crops with visible divots, measured against the original RGB using the synthetic masks. CUT had the lowest DINOv2 Fréchet distance. CycleGAN had the lowest CIRCA MMD² and the highest boundary gradient agreement among translated rows. Grouped domain-classifier AUC remained 1.00 for every arm. The real reference comes from one course and contains zero crops marked as visible divots. These validation results describe appearance and preservation and do not establish a segmentation benefit. [Full KPI tables, definitions and replay instructions](experiments/galway-native400/results/README.md)

## Reproducibility

The [experiment record](experiments/galway-native400/README.md) contains run settings, upstream revisions, checkpoint and export hashes, the frozen split, and reference commands. The [Python package](src/turfgrass_sim2real) includes the turfgrass-specific loss and label code, sampling schedules, input checks and the CIRCA scorer.

```bash
python -m pip install -e ".[scoring]"
python -m unittest discover -s tests
python -m turfgrass_sim2real.schedules cyclegan-turbo --output turbo_schedule.json
```

The public release includes the method records, executable components, checksums and aggregate results. Scoring replay uses the verified feature archives. Complete training replay also needs the original images, masks, weights where applicable, and archived training runners. These assets require separate access.

For academic use, cite the source method papers from [references.bib](references.bib) and the Git commit of this experiment record using [CITATION.cff](CITATION.cff).
