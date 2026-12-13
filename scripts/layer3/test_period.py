"""Focused checks for the isolated graph experiment. No fresh graph build required."""
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

import period_model as model
import run_period as runner

if "meridian" not in sys.modules:
    runner.load_method()
from meridian.detectors.base import Candidate


T = pd.Timestamp


class PeriodTests(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(window=["2025-01-01", "2025-12-31"], snapshot="2025-12-31",
                        labels=None, ranking={"calibration": "prior"},
                        params=dict(sponsor=dict(min_new=3, window_days=60), geography=dict(min_new=4)))
        ids = list("ABCDEF")
        self.view = SimpleNamespace(
            as_of=T("2025-12-31"),
            third_parties=pd.DataFrame(dict(record_id=ids, onboarding_date=T("2023-01-01"),
                                           declared_parent_group=None, terminated_date=pd.NaT, country="US")),
            tp_engagement_approvals=pd.DataFrame(dict(
                approval_id=["a1", "a2", "a3", "a4"], engagement_id=list("ABCF"),
                approval_type="financial", approver_employee_id=["ap", "ap", "ap", None],
                approval_date=pd.to_datetime(["2024-02-01"] * 3 + ["2025-02-15"]))),
        )
        self.eng = pd.DataFrame(dict(
            engagement_id=ids, record_id=ids, sponsor_employee_id="s", market="US",
            start_date=pd.to_datetime(["2024-01-01"] * 3 + ["2025-02-01"] * 3),
            end_date=pd.NaT, cat_flags_possible=[{"int"}] * 6, cat_primary="A.X", parent="A",
            contract_type="sow"))
        self.entities = {k: k for k in ids}

    def evidence(self):
        with patch("meridian.context.Context") as context:
            context.return_value.engagements = self.eng
            return model.PeriodEvidence(self.view, self.entities, self.cfg)

    def test_sponsor_threshold_is_local_and_observation_time_is_separate(self):
        dates = pd.to_datetime(["2025-02-01", "2025-02-03", "2025-02-06"])
        g = pd.DataFrame(dict(record_id=list("DEF"), start_date=dates,
                              observed_at=pd.to_datetime(["2025-02-09", "2025-02-03", "2025-02-06"])))
        original = Candidate("DEF", (), 1., T("2024-05-01"), "sponsor_concentration", "",
                             evidence={"engagements": [2, 0, 1], "window": (dates[0], dates[-1])})
        got = model.sponsor_event(original, g, self.evidence().entity_joined, 3)
        self.assertEqual(original.emerged_at, T("2024-05-01"))
        self.assertEqual(got.emerged_at, T("2025-02-06"))
        self.assertEqual(got.evidence["threshold_observed"], T("2025-02-09"))
        self.assertEqual(got.features["new_share"], 0)
        original.evidence["window"] = (T("2024-05-01"), dates[-1])
        with self.assertRaises(ValueError):
            model.sponsor_event(original, g, self.evidence().entity_joined, 3)

    def test_address_requires_distinct_entities_and_simultaneous_physical_address(self):
        self.view.tp_address_history = a = pd.DataFrame(dict(
            record_id=list("AB"), raw_address="3 Oak Lane", address_country="US",
            address_type="commercial", valid_to=pd.NaT,
            valid_from=pd.to_datetime(["2025-01-01", "2025-02-01"])))
        self.assertEqual(next(self.evidence().moves()).members, set("AB"))
        self.entities["B"] = "A"
        self.assertFalse(list(self.evidence().moves()))
        self.entities["B"] = "B"
        a.loc[0, "valid_to"] = T("2025-01-15")
        self.assertFalse(list(self.evidence().moves()))
        a.loc[0, "valid_to"] = pd.NaT
        a["address_type"] = "virtual_office"
        self.assertFalse(list(self.evidence().moves()))

    def test_approval_gaps_exclude_unattributed_rows_and_future_history(self):
        candidate, = self.evidence().approval_gaps()
        self.assertEqual(candidate.evidence["missing"], ["D", "E"])
        self.assertEqual(candidate.evidence["approvals"], ["a1", "a2", "a3"])
        self.assertNotIn("F", candidate.members)
        self.view.tp_engagement_approvals.loc[0, "approval_date"] = T("2025-03-01")
        self.assertFalse(list(self.evidence().approval_gaps()))

    def test_contract_peak_pair_needs_a_link_to_third_entity(self):
        self.eng.loc[3:, "end_date"] = T("2025-05-31")
        self.eng.loc[4, "sponsor_employee_id"] = "s2"
        self.eng.loc[5, "cat_primary"] = "A.Y"
        self.view.tp_payments_monthly = pd.DataFrame(dict(
            engagement_id=list("DDDDEEEEFFFF"),
            month=list(pd.date_range("2025-02-01", periods=4, freq="MS")) * 3,
            amount_usd=[10, 10, 30, 10] * 2 + [10] * 4))
        candidate, = self.evidence().payments()
        self.assertEqual(candidate.detector, "linked_contract_end")
        self.assertEqual(candidate.members, set("DEF"))
        self.eng.loc[5, "sponsor_employee_id"] = "unrelated"
        self.assertFalse(list(self.evidence().payments()))
        self.eng.loc[4:, "sponsor_employee_id"] = "s"
        self.assertEqual(next(self.evidence().payments()).detector, "joint_contract_end")
        self.view.tp_payments_monthly["amount_usd"] = 10
        self.assertFalse(list(self.evidence().payments()))

    def test_standing_requires_current_payment_on_new_contract(self):
        self.view.tp_payments_monthly = pd.DataFrame(dict(
            record_id=list("ADEF"), engagement_id=list("ADEF"), amount_usd=[1, 1, 0, 1],
            month=pd.to_datetime(["2025-04-01"] * 3 + ["2025-01-01"])))
        ev = self.evidence()
        self.assertEqual(ev.current_activity(False), set("ADF"))
        self.assertEqual(ev.current_activity(True), {"D"})
        case = SimpleNamespace(window_basis="standing", window_weight=.1, members={"A"},
                               candidates=[Candidate("A", (), 1, T("2022-01-01"), "corridor", "")])
        self.assertEqual(model.priority(case, ev.current_activity(True), ev.days)[0], .1)

    def test_geography_requires_several_services_and_sponsors(self):
        ev = self.evidence()
        ev.first = pd.DataFrame({"record_id": list("ABCDE"), "contract_type": ["sow"] * 5,
                                 "start_date": T("2023-11-01")})
        ev.eng["contract_type"] = ["agency"] * 4 + ["sow"] * 2
        ev.eng.loc["A", "cat_primary"] = "A.Y"
        original = Candidate("ABCDEF", (), 1, T("2025-02-01"), "geography", "",
                             evidence=dict(engagements=list("ABCDEF"), market="US",
                                           window_start=T("2024-01-01")), features={"ratio": 3.})
        self.assertIs(ev.geography(original), original)
        ev.eng.loc["D", "sponsor_employee_id"] = "s2"
        self.assertEqual(ev.geography(original).members, set("ABCD"))
        ev.first["contract_type"] = "agency"
        self.assertIs(ev.geography(original), original)

    def test_calendar_caveat_is_retained_and_other_benign_evidence_kept(self):
        caveat = "business event: Biotech acquisition integration"
        original = Candidate("AB", (), 1., T("2025-01-01"), "sponsor_burst", "New group",
                             benign=[caveat, "central role", "central role"])
        adjusted = model.business_context(original)
        self.assertEqual(adjusted.benign, ["central role"])
        self.assertIn(caveat, adjusted.reason)
        self.assertIn(caveat, original.benign)

    def test_no_label_or_later_snapshot_inference(self):
        empty = SimpleNamespace(view=self.view)
        with self.assertRaisesRegex(ValueError, "label-free"):
            model.predict(empty, {**self.cfg, "labels": "key.csv"})
        self.view.as_of += pd.Timedelta(days=1)
        with self.assertRaisesRegex(ValueError, "snapshot"):
            model.predict(empty, self.cfg)


@unittest.skipUnless((runner.OUT / "validation/manifest.json").exists(), "No local experiment yet")
class OutputTests(unittest.TestCase):
    def test_full_key_reproduces_saved_scores(self):
        from meridian.scorer import load_labels

        dest = runner.OUT / "validation"
        sub = pd.read_csv(dest / "ranked_cases.csv")
        labels = load_labels(runner.ROOT / "Full Dataset/validation_student_safe.csv")
        actual, _ = runner.score_queue(sub, labels, "full_dataset", "VALIDATION", "period")
        saved = pd.read_csv(dest / "ablation.csv").set_index("variant").loc["period"]
        self.assertEqual(actual["n_planted"], len(labels))
        for col in ("hits@10", "hits@25", "hits@50", "hits@100", "found", "mean_iou", "AP"):
            self.assertAlmostEqual(actual[col], saved[col])
        cases = pd.read_csv(dest / "case_comparison.csv")
        self.assertTrue(cases.loc[cases["v2.1_rank"].notna(), "same_members"].eq(True).all())

    def test_audit_files_and_test_isolation(self):
        for period in ("validation", "test"):
            dest = runner.OUT / period
            if not (dest / "manifest.json").exists():
                continue
            meta = json.loads((dest / "manifest.json").read_text(encoding="utf8"))
            self.assertIsNone(meta["configuration"]["labels"])
            self.assertEqual(meta["model"], runner.file_digest(Path(model.__file__)))
            self.assertEqual(meta["runner"], runner.file_digest(Path(runner.__file__)))
            self.assertEqual(meta["evaluation_label_hash"] is None, period == "test")
            for name, digest in meta["outputs"].items():
                self.assertEqual(runner.file_digest(dest / name), digest)
            if period == "test":
                archive = pd.read_csv(runner.ROOT / "output/v2.1/submission_TEST.csv")
                new = pd.read_csv(dest / "ranked_cases.csv")
                pd.testing.assert_frame_equal(archive.head(10), new[archive.columns].head(10), check_exact=True)
