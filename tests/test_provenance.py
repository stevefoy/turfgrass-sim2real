import hashlib
import json
from pathlib import Path
import unittest

from turfgrass_sim2real.inputs import rows
from turfgrass_sim2real.schedules import retained_schedule, stage_turbo_schedule


DATA = Path(__file__).resolve().parents[1] / "experiments" / "galway-native400" / "data"


class CohortTest(unittest.TestCase):
    def test_public_cohort_and_split(self):
        manifest = DATA / "cohort.jsonl"
        lock = json.loads((DATA / "cohort-lock.json").read_text(encoding="utf-8"))
        self.assertEqual(hashlib.sha256(manifest.read_bytes()).hexdigest(), lock["public_cohort_sha256"])
        cohort = list(rows(manifest))
        groups = {}
        for key, counts in lock["subsets"].items():
            split, domain = key.split("_")
            subset = [row for row in cohort if row["split"] == split and row["domain"] == domain]
            groups[key] = {row["group"] for row in subset}
            self.assertEqual([row["split_index"] for row in subset], list(range(counts["crops"])))
            self.assertEqual(sum(row["marked_divot"] for row in subset), counts["marked_divot_crops"])
            self.assertEqual(len(groups[key]), counts["parents"])
        for domain in ("synthetic", "real"):
            self.assertFalse(groups[f"train_{domain}"] & groups[f"val_{domain}"])

    def test_circa_selection_and_grouped_folds(self):
        cohort = {row["patch_id"]: row for row in rows(DATA / "cohort.jsonl")}
        rows_by_feature = json.loads((DATA / "circa-paired-sample.json").read_text(encoding="utf-8"))["rows"]
        self.assertEqual([row["feature_row"] for row in rows_by_feature], list(range(68)))
        self.assertEqual([row["domain"] for row in rows_by_feature], ["synthetic"] * 34 + ["real"] * 34)
        self.assertEqual(sum(row["marked_divot"] for row in rows_by_feature[:34]), 17)
        folds_by_group = {}
        for row in rows_by_feature:
            asset = cohort[row["patch_id"]]
            self.assertEqual(asset["split"], "val")
            self.assertEqual(asset["group"], row["group"])
            self.assertEqual(asset["assets"]["rgb"]["sha256"], row["rgb_sha256"])
            group = (row["domain"], row["group"])
            self.assertEqual(folds_by_group.setdefault(group, row["test_fold"]), row["test_fold"])
        self.assertEqual({row["test_fold"] for row in rows_by_feature}, set(range(5)))


class ScheduleTest(unittest.TestCase):
    def test_retained_prefixes_and_turbo_cache_mapping(self):
        cut = retained_schedule("cut")
        for method in ("cyclegan", "cut", "fastcut", "mango"):
            schedule = retained_schedule(method)
            self.assertEqual(len(schedule), 25000)
            self.assertEqual(schedule[20000:], cut[20000:])
            if method in {"cut", "fastcut", "mango"}:
                self.assertEqual(schedule, cut)
        turbo = retained_schedule("cyclegan-turbo")
        self.assertEqual(turbo, cut[:250])
        remapped, index_maps = stage_turbo_schedule(turbo)
        self.assertEqual(len(index_maps["a"]), 250)
        self.assertEqual(len(index_maps["b"]), 91)
        original = [dict(row, a=index_maps["a"][row["a"]], b=index_maps["b"][row["b"]]) for row in remapped]
        self.assertEqual(original, turbo)


if __name__ == "__main__":
    unittest.main()
