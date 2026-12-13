"""Release checks independent of the v2.3 export runner."""
import unittest

import pandas as pd

import run_v23 as release


class ReleaseTests(unittest.TestCase):
    def test_release_contains_the_selected_queues(self):
        for period, path in (("validation", release.RESULTS / "submission_14_VALIDATION.csv"),
                             ("test", release.OUTPUT / "submission_TEST.csv")):
            actual = pd.read_csv(path)
            self.assertEqual(actual.columns.tolist(),
                             ["case_rank", "member_record_ids", "typology_tags", "score", "reason_codes"])
            expected = pd.read_csv(release.activity.OUT / period / "recurring.csv").drop(columns="original_rank")
            pd.testing.assert_frame_equal(actual, expected, check_exact=True)
            self.assertTrue(actual.member_record_ids.map(lambda v: frozenset(v.split("|"))).is_unique)
            self.assertTrue(actual.reason_codes.str.len().between(1, 300).all())

    def test_blind_queue_preserves_case_content(self):
        previous = release.previous.OUTPUT
        policy = "policy_findings_TEST.csv"
        self.assertEqual((previous / policy).read_bytes(), (release.OUTPUT / policy).read_bytes())
        old = pd.read_csv(previous / "submission_TEST.csv")
        new = pd.read_csv(release.OUTPUT / "submission_TEST.csv")
        pd.testing.assert_frame_equal(old.head(10), new.head(10), check_exact=True)
        fields = ["member_record_ids", "typology_tags", "reason_codes"]
        pd.testing.assert_frame_equal(old[fields].sort_values(fields[0], ignore_index=True),
                                      new[fields].sort_values(fields[0], ignore_index=True))
        manifest = release.read(release.OUTPUT / "run_manifest.json")
        self.assertEqual(manifest["ranking"]["variant"], "recurring")
        self.assertTrue(manifest["validation_used_for_development"])
        self.assertFalse(manifest["test_labels_used"])
        for name, entry in manifest["files"].items():
            self.assertEqual(release.rp.file_digest(release.OUTPUT / name), entry["sha256"])
