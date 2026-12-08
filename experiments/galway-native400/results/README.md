# Galway native 400 × 400 results

The tables evaluate raw RGB translations on the same held-out synthetic crops. The real reference is 34 unpaired crops from 18 captures across the October Galway Bay Sequoia and Sequoia+ surveys. They are original rectified RGB crops without restoration. All 34 were labelled negative under the review protocol, which could miss small or unmarked divots. The synthetic validation split has 100 crops from 50 render families and includes 40 crops with visible divots. The qualified training pools contained 3,176 synthetic crops and 91 real crops. The split holds out synthetic render families and real capture IDs. These results use the validation split. The test split was held out of the analysis.

The four 25,000-update rows are the matched CycleGAN, CUT, FastCUT and MANGO pilot. CycleGAN-Turbo is a separate short run initialised from SD-Turbo, with the same validation crops and a 250-update schedule that used 250 distinct source crops from the qualified training pool. The zero-update Turbo row shows the initialised model's outputs. Update counts and initialisation differ between Turbo and the four longer runs.

## Balanced CIRCA-style comparison

[circa_kpis.csv](circa_kpis.csv) uses the same 34 synthetic and 34 real crops for every row. The original seed `20261206` selects 34 distinct synthetic families and one crop per selected family. The frozen order contains 17 source crops with visible divots. Classifier folds follow that order with synthetic rows first. The replay verifies the archived selection and folds.

The 768-dimensional features are frozen DINOv2 ViT-B/14 with registers, from the evaluation checkpoint below. The evaluator bicubically resizes RGB crops to 256 px and takes a 224 px centre crop. It normalises RGB with ImageNet means `[0.485, 0.456, 0.406]` and standard deviations `[0.229, 0.224, 0.225]`. The evaluator then extracts the backbone pre-logits.

| Column | Definition |
|---|---|
| `auc` | Mean ROC AUC of five grouped folds with a training-fold standard scaler and balanced logistic regression. Groups are synthetic render family and real capture ID. |
| `proxy_a_distance` | Mean of `max(0, 4 × balanced accuracy − 2)` over the same folds. |
| `knn_mix` | Fraction of the ten Euclidean neighbours in the other domain, excluding the query's family or capture. |
| `knn_domain_accuracy` | Cosine ten-neighbour domain accuracy with the same exclusions. Ties count as half-correct. |
| `dino_frechet` | Gaussian Fréchet distance of the raw DINOv2 feature banks using empirical covariances. Inception FID uses a different feature extractor. |
| `circa_mmd_squared` | Biased RBF MMD² including within-domain diagonal terms. The kernel is `exp(-distance² / b)`, where `b` is the median positive squared distance among distinct-index pairs in the pooled dataset for each comparison. |

### Replay from verified external feature archives

Install the CPU scoring dependencies with `python -m pip install -e ".[scoring]"`. Supply the two frozen archives separately. This repository distributes the report aggregates and scoring code. The underlying photos, masks, embeddings and weights require separate access.

```text
python -m turfgrass_sim2real.circa --features /path/to/circa_features_final.npz --features-sha256 87fad8110a05cccc6f24c1e1d0935a11004c65d1cad9950f2ff37b47826eb537 --turbo-features /path/to/circa_turbo_features.npz --turbo-features-sha256 75da24901de5f5f0feee00c733479ccf8fffc1bb9b5bab9595285da5ce22d85c
```

Omit both Turbo flags to replay the source and four 25,000-update rows. The scorer reads verified NPZ bytes with pickle loading disabled. The baseline archive contains an `evidence` JSON scalar, `real` and `source` banks, and the four method banks. The Turbo archive contains `turbo_00000`, `turbo_00100` and `turbo_00250` banks plus `evidence` that binds the baseline hash, exact ordered IDs and feature protocol. The output JSON includes the score rows and test-fold indices without archive paths or image IDs. `turfgrass_sim2real.circa.compare` accepts raw feature arrays and their family and capture groups.

The archived scoring environment used NumPy 1.24.1, SciPy 1.10.1 and scikit-learn 1.3.0. With access to the private archives, set `TURFGRASS_CIRCA_BASE_FEATURES` and `TURFGRASS_CIRCA_TURBO_FEATURES` to their paths and run `python -m unittest discover -s tests -p test_circa.py`. The archive test checks all eight table rows within `1e-8`, the exact grouped fold indices and the ordered sample-selection hash. This hash covers the canonical JSON of the ordered synthetic crop and family IDs, ordered real crop and capture IDs and synthetic visible-divot count.

## Fixed-kernel MMD²

[fixed_kernel_mmd.csv](fixed_kernel_mmd.csv) records a second protocol. It uses all 100 synthetic crops, or the 60 synthetic negatives, against the same 34 Galway reference crops. It row-L2-normalises the features and uses the unbiased within-group estimator. For each feature space the kernel is `exp(-distance² / (2 × sigma_squared))`, with bandwidth fixed to the median squared distance among the 8,911 distinct-index pairs of the original 100 synthetic and 34 real embeddings. Translated images do not affect bandwidth selection. The backbone has 768 dimensions and the five- and six-class morphotype heads contribute 256-dimensional hidden representations before their final classifiers. Each review namespace retains its own saved source row and bandwidth because the two independent CPU embedding passes produced slightly different baseline values.

## Preservation

[preservation.csv](preservation.csv) averages crop measurements within each render family and then weights the families equally. Soil-core and divot-boundary metrics use the 40 visible-divot crops. Grass edge and colour metrics use all 100 crops. The original source soil masks define measurement regions for both the source and the translated image. The source RGB is the reference for each crop.

- Magenta tail measures the percentage of context pixels where `min(R, B) − G > 10` in 8-bit RGB. The Lab columns are mean CIELAB context values.
- Soil RGB MAE measures the per-channel absolute change inside the eroded source soil core on the 0–255 scale.
- Divot contrast retention divides translated soil-core to grass-ring CIELAB contrast by source contrast. Boundary gradient cosine and MAE compare the gradients in the band around the source soil outline.
- Grass edge strength retention is the output-to-source gradient magnitude ratio at the strong edge locations selected from the source turf context. Grass edge gradient cosine measures agreement at those locations.

These are source-relative image diagnostics. Low magenta tail describes the specified colour artifact, and a high gradient cosine can coexist with weak edges. Lower DINOv2 Fréchet or MMD² can accompany loss of soil cues. CIRCA AUC remained 1.00 for every row. The small, single-course reference and its imbalance in visible divot content limit generalisation. Evaluating segmentation would require a matched downstream Dice and recall experiment across these raw exports on labelled real divots.

## Provenance

SHA-256 hashes identify the original external artifacts.

| Artifact | SHA-256 |
|---|---|
| Frozen 400 px cohort manifest | `49235ff07dbbf10fa19438fd60ea21bd9f8e9015945f81abe9cc8fe8caf7bb30` |
| CIRCA ordered selection | `e24c7905a0d12f6959ddc60c23e43f7342665d62b0ffba0cd349d1dff21ecf45` |
| Frozen DINOv2 evaluation protocol | `08effadd0d77f5c012f19c597e85f618bddcd59c3dbc2026cff6b207028e2259` |
| DINOv2 backbone checkpoint | `41270e9355020ee327ff3e34ba8af685e92579f670d8be74a1be87338bb2e7f6` |
| Five-class morphotype weights | `7617f8db761e03809c941784cbddc9b77714be1882789e5ebe64cb22f425d7af` |
| Six-class morphotype weights | `2cdb397d6b80d93b45ecda2ffc41c6a0bebcac743ad358f41d26c58db35c883e` |
| Original CIRCA score report | `9fd0a34ab34b7240861152b11fce25922f6b1506553a5d44074049bc404b1cbb` |
| Extended CIRCA score report with Turbo | `96e566f8960df6d95385daab511a50be4319d427539b673eef8c382ad379f96b` |
| Matched preservation and fixed-kernel report | `01f10c13ab7fb00c86c57fc90de93966b08855660958c2cfba1d4ce80c4097c8` |
| Turbo preservation and fixed-kernel report | `57639d40154157651a347daa290676c12e99fa901c0ce28160f1e0bc9a9c2a9e` |

| Raw output | Qualified training checkpoint SHA-256 | RGB export-manifest SHA-256 |
|---|---|---|
| CycleGAN 25,000 | `7537f183a8669bc59db5676bc35692b9f1a4948d1571112f4adae54d3da4ff11` | `0e938e01758fb5f53df94e8eb9406c7f6f518d0253560b0587ab16d17d269a4d` |
| CUT 25,000 | `fab1bc107bf2056faaca253b372612c1aa43d6c5fefe462e799d88f1a27e7946` | `1037b65f0a710063d0c74e95d66ed5c139971b807ff8cde862841fe9ebd2a8a7` |
| FastCUT 25,000 | `fa0f5d50045f3a07bee29a88ed9adfc01aaaca88fd0e32a6f74da8e7ed813e8b` | `e6f7458a98acb3f9c34eb68727fb6fb7940f0d3a1725ee084f491d033a15654f` |
| MANGO 25,000 | `0ebd98cb02554bb8fd8b403e3254e197e6b2b80a31c09c655beab393b464e9d2` | `78a7d8543cc8a6edcf0d87206fedced04df5835e25981f8c83d6800f4de6a4e6` |
| CycleGAN-Turbo 0 | SD-Turbo initialisation | `60061334ebc86c67f535c3361e4c2b4437f1e66c933755d1206a341a399b690c` |
| CycleGAN-Turbo 100 | Intermediate raw export | `b77bfb6aed13c282e130ec46773474b4530d80b0420693caf55be019ecb3e37e` |
| CycleGAN-Turbo 250 | `3cf8bf9eb40f27b2a17087ae443d97fffa111729ed96f23f702898808c70405a` | `cc67db698d227e32d2df4bbf428867260ea652abf77075c2ae2913566c08b18` |

The Turbo run used the upstream img2img-turbo commit `86f54146590ffb4543c8cf85b5a36657da670924` and SD-Turbo revision `b261bac6fd2cf515557d5d0707481eafa0485ec2`. The review verified the RGB file and decoded-pixel hashes for all 100 source-aligned exports at each Turbo stage.
