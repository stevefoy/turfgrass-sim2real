import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from turfgrass_sim2real.circa import compare, score_archives


BASELINE_SHA = "87fad8110a05cccc6f24c1e1d0935a11004c65d1cad9950f2ff37b47826eb537"
TURBO_SHA = "75da24901de5f5f0feee00c733479ccf8fffc1bb9b5bab9595285da5ce22d85c"
SELECTION_SHA = "e24c7905a0d12f6959ddc60c23e43f7342665d62b0ffba0cd349d1dff21ecf45"
EXACT_FOLDS = [
    [0, 9, 21, 26, 29, 34, 35, 44, 45, 46, 65, 66, 67],
    [1, 11, 12, 17, 22, 28, 33, 38, 39, 49, 50, 55, 56],
    [3, 4, 5, 6, 10, 13, 32, 42, 43, 51, 52, 61, 62],
    [2, 8, 14, 15, 16, 19, 25, 27, 36, 37, 47, 48, 57, 58],
    [7, 18, 20, 23, 24, 30, 31, 40, 41, 53, 54, 59, 60, 63, 64],
]


class CircaTests(unittest.TestCase):
    def setUp(self):
        x = np.arange(20) / 20
        self.source = np.column_stack((10 + x, x, 1 + x))
        self.real = np.column_stack((x, 20 + x, 1 + x))
        self.ids = [f"observation-{i:02}" for i in range(len(x))]

    def test_feature_metrics(self):
        score = compare(self.source, self.real, self.ids, self.ids)
        self.assertEqual(score["auc"], 1.0)
        self.assertEqual(score["proxy_a_distance"], 2.0)
        self.assertEqual(score["knn_mix"], 0.0)
        self.assertEqual(score["knn_domain_accuracy"], 1.0)
        self.assertAlmostEqual(score["dino_frechet"], 500.0)
        self.assertGreater(score["circa_mmd_squared"], 0)
        identity = compare(self.source, self.source, self.ids, self.ids)
        self.assertAlmostEqual(identity["dino_frechet"], 0.0)
        self.assertAlmostEqual(identity["circa_mmd_squared"], 0.0)

    def test_invalid_cohort(self):
        with self.assertRaisesRegex(ValueError, "equal source and real"):
            compare(self.source, self.real[:-1], self.ids, self.ids[:-1])
        broken = self.source.copy()
        broken[0] = 0
        with self.assertRaisesRegex(ValueError, "nonzero row norms"):
            compare(broken, self.real, self.ids, self.ids)
        with self.assertRaisesRegex(ValueError, "disjoint train and test groups"):
            compare(self.source, self.real, self.ids, ["one-capture"] * len(self.ids))

    def test_archive_hash_and_row_binding(self):
        selection = dict(synthetic_patch_ids=self.ids, synthetic_family_ids=self.ids, real_patch_ids=self.ids,
                         real_capture_ids=self.ids, synthetic_visible_divot=0)
        evidence = dict(embedding_dimension=3, validation={"sha256": "validation"},
                        model_protocol={"sha256": "protocol"}, model_pins={}, model_loader_pins=[],
                        **selection)
        with TemporaryDirectory() as work_dir:
            baseline = Path(work_dir) / "baseline.npz"
            np.savez(baseline, evidence=json.dumps(evidence), real=self.real, source=self.source)
            sha = hashlib.sha256(baseline.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                score_archives(baseline, "0" * 64)
            self.assertEqual(score_archives(baseline, sha)["scores"]["source"]["auc"], 1.0)
            turbo = Path(work_dir) / "turbo.npz"
            turbo_evidence = dict(selection={**selection, "synthetic_patch_ids": self.ids[::-1]},
                                  original_circa={"features": {"sha256": sha}})
            np.savez(turbo, evidence=json.dumps(turbo_evidence), turbo_00000=self.source)
            turbo_sha = hashlib.sha256(turbo.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, "feature rows"):
                score_archives(baseline, sha, turbo_features_path=turbo, turbo_features_sha256=turbo_sha)

    @unittest.skipUnless(os.environ.get("TURFGRASS_CIRCA_BASE_FEATURES")
                         and os.environ.get("TURFGRASS_CIRCA_TURBO_FEATURES"),
                         "requires the two external frozen feature archives")
    def test_frozen_archive_replay(self):
        scored = score_archives(
            os.environ["TURFGRASS_CIRCA_BASE_FEATURES"], BASELINE_SHA,
            turbo_features_path=os.environ["TURFGRASS_CIRCA_TURBO_FEATURES"],
            turbo_features_sha256=TURBO_SHA,
        )
        self.assertEqual(scored["n_per_domain"], 34)
        self.assertEqual(scored["feature_dimension"], 768)
        self.assertEqual(scored["synthetic_visible_divot"], 17)
        self.assertEqual(scored["selection_sha256"], SELECTION_SHA)
        self.assertEqual(scored["classifier_test_folds"], EXACT_FOLDS)
        csv_path = Path(__file__).resolve().parents[1] / "experiments/galway-native400/results/circa_kpis.csv"
        with csv_path.open(encoding="utf-8", newline="") as stream:
            published = {row["arm"]: row for row in csv.DictReader(stream)}
        self.assertEqual(scored["scores"].keys(), published.keys())
        for arm, metrics in scored["scores"].items():
            for name, value in metrics.items():
                with self.subTest(arm=arm, metric=name):
                    self.assertAlmostEqual(value, float(published[arm][name]), delta=1e-8)


if __name__ == "__main__":
    unittest.main()
