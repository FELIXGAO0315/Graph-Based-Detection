"""Contract-level evidence and replay checks for the Top 100 study."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace as Obj
import unittest

import pandas as pd

import recurring_evidence as recheck
import run_top100 as run

if "meridian" not in sys.modules:
    run.load_method()


class PaidPathsTests(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(labels=None, window=["2025-01-01", "2025-12-31"], snapshot="2025-12-31")
        eng = pd.DataFrame([
            ("old_a", "a", "s", "A", "2024-01-01"),
            ("old_b", "b", "s", "A", "2024-01-01"),
            ("old_c", "c", "other", "A", "2024-01-01"),
            ("renewed", "a", "s", "B", "2025-04-20"),
            ("other", "b", "other", "B", "2025-04-20"),
        ], columns=["engagement_id", "record_id", "sponsor_employee_id", "market", "start_date"])
        eng["observed_at"] = eng["start_date"] = pd.to_datetime(eng.start_date)
        payments = pd.DataFrame(
            [(name, record, f"2025-{m:02d}-01", 100.) for name, record in
             (("old_a", "a"), ("renewed", "a"), ("other", "b")) for m in (3, 4, 4, 5, 6)] +
            [("renewed", "a", "2025-07-01", -5.), ("renewed", "b", "2025-08-01", 90.),
             ("renewed", "a", "2026-01-01", 100.)],
            columns=["engagement_id", "record_id", "month", "amount_usd"])
        payments.month = pd.to_datetime(payments.month)
        view = Obj(as_of=pd.Timestamp("2025-12-31"), tp_engagements=eng, tp_payments_monthly=payments)
        self.snap = Obj(view=view, entity_of={k: k for k in "abc"})
        self.paths = recheck.PaidPaths(self.snap, self.cfg)

    def test_contract_months_and_cutoff(self):
        self.assertEqual(self.paths.paid["renewed"], 3)
        with self.assertRaises(ValueError):
            recheck.PaidPaths(self.snap, dict(self.cfg, labels="not-allowed"))
        with self.assertRaises(ValueError):
            recheck.PaidPaths(self.snap, dict(self.cfg, snapshot="2025-06-30"))

    def test_renewal_needs_the_same_owner_and_sponsor(self):
        owner = Obj(detector="common_owner", features=dict(declared_share=0),
                    evidence=dict(person="o", paths={"a": "", "b": ""}))
        overlap = Obj(detector="ownership_overlap", members={"a", "b"},
                      evidence=dict(person="o", shared={"sponsor": [("s", ["a", "b"], pd.Timestamp("2024-01-01"))]}))
        def contracts(members):
            return [r.engagement_id for r in self.paths.owner_renewal([owner, overlap], members)]
        self.assertEqual(contracts({"a", "b"}), ["renewed"])
        self.assertEqual(contracts({"a"}), [])
        overlap.evidence["person"] = "else"
        self.assertEqual(contracts({"a", "b"}), [])

    def test_exclude_unrelated_payments_on_another_workflow(self):
        c = Obj(detector="contact_paths", active_until=None,
                evidence=dict(core=list("abc"), engagements=["old_a", "old_b", "old_c"]))
        row = Obj(member_record_ids="a|b|c", typology_tags=recheck.DENSE)
        case = Obj(candidates=[c], support=[])
        self.assertEqual(self.paths.assess(case, row)["contact_workflow"], 4)
        c.evidence["engagements"].remove("old_b")
        self.assertEqual(self.paths.assess(case, row)["contact_workflow"], 0)
        c.evidence["engagements"].append("old_b")
        row.member_record_ids = "a|b"
        self.assertEqual(self.paths.assess(case, row)["contact_workflow"], 0)

    def test_route_requires_both_markets_and_an_active_link(self):
        c = Obj(detector="opaque_routing", active_until=None,
                evidence=dict(paths={"a": "route"}), features=dict(sink=True, undisclosed=True))
        row = Obj(member_record_ids="a", typology_tags=recheck.ROUTE)
        case = Obj(candidates=[c], support=[])
        self.assertEqual(self.paths.assess(case, row)["multi_market_route"], 3)
        c.active_until = pd.Timestamp("2025-01-01")
        self.assertEqual(self.paths.assess(case, row)["multi_market_route"], 0)
        c.active_until = None
        self.paths.paid.pop("renewed")
        self.assertEqual(self.paths.assess(case, row)["multi_market_route"], 0)

    def test_previous_period_is_inclusive_but_older_workflows_expire(self):
        c = Obj(detector="contact_paths", active_until=None,
                evidence=dict(core=list("abc"), engagements=["old_a", "old_b", "old_c"]))
        row = Obj(member_record_ids="a|b|c", typology_tags=recheck.DENSE)
        case = Obj(candidates=[c], support=[])
        self.assertEqual(self.paths.assess(case, row)["contact_workflow"], 4)
        self.paths.start += pd.Timedelta(days=1)
        evidence = self.paths.assess(case, row)
        self.assertEqual(evidence["contact_workflow"], 0)
        self.assertEqual(evidence["all_ages"], 4)
        self.assertEqual(evidence["contracts"], "")

    def test_conditional_prefix_and_no_second_bonus(self):
        q = pd.DataFrame(dict(original_rank=range(1, 15), score=[.6] * 10 + [.2, .12, .05, .02]))
        a = q.assign(window="standing", weight=.1, discounts="", owner_renewal=0,
                     contact_workflow=0, multi_market_route=0)
        a.loc[1, "discounts"] = "missing_support"
        a.loc[11:, "owner_renewal"] = [2, 3, 3]
        a.loc[13, "weight"] = .65
        revised = q.copy()
        revised.loc[1, "score"] = .01
        out = recheck.reorder(q, revised, a, .5)
        self.assertEqual(out.original_rank.tolist(), [1, *range(3, 11), 13, 11, 12, 14, 2])
        self.assertTrue(out.score.is_monotonic_decreasing)


@unittest.skipUnless((run.OUT / "validation/metrics.csv").exists(), "Run the Top 100 study first")
class StudyReplay(unittest.TestCase):
    def test_saved_rankings(self):
        from meridian.scorer import load_labels
        for period in ("validation", "test"):
            dest = run.OUT / period
            if not (dest / "manifest.json").exists():
                continue
            manifest = json.loads((dest / "manifest.json").read_text(encoding="utf8"))
            self.assertEqual(manifest["evaluation_label_hash"] is None, period == "test")
            for source, digest in manifest["code"].items():
                self.assertEqual(run.file_digest(Path(run.__file__).with_name(source)), digest)
            for filename, digest in manifest["outputs"].items():
                self.assertEqual(run.file_digest(dest / filename), digest)
            before = pd.read_csv(dest / "conditional.csv")
            after = pd.read_csv(dest / "recurring.csv")
            grid = pd.read_csv(dest / "sensitivity.csv")
            self.assertEqual(len(grid.drop_duplicates(["prior_months", "paid_months", "strength"])), 27)
            self.assertEqual("hits@100" in grid, period == "validation")
            chosen = grid[(grid.prior_months == "12") & grid.paid_months.eq(3) & grid.strength.eq(.5)].iloc[0]
            self.assertEqual(chosen.new_top100, len(set(after.original_rank[:100]) - set(before.original_rank[:100])))
            self.assertEqual(chosen.same_top50_order, after.original_rank[:50].equals(before.original_rank[:50]))
            self.assertTrue(after.score.is_monotonic_decreasing)
            self.assertEqual(after.case_rank.tolist(), list(range(1, len(before) + 1)))
            cols = ["member_record_ids", "typology_tags", "reason_codes"]
            pd.testing.assert_frame_equal(before.set_index("original_rank")[cols].sort_index(),
                                          after.set_index("original_rank")[cols].sort_index())
            if period == "validation":
                labels = load_labels(run.ROOT / "Full Dataset/validation_student_safe.csv")
                metrics = pd.read_csv(dest / "metrics.csv").set_index("variant")
                self.assertEqual(chosen["hits@100"], metrics.at["recurring", "hits@100"])
                for key, queue in (("conditional", before), ("recurring", after)):
                    values, matches, _ = run.study.rp.measure(queue, labels)
                    for k in run.study.rp.CUTOFFS:
                        self.assertEqual(matches.head(k).matched_case.count(), metrics.at[key, f"hits@{k}"])
                    self.assertAlmostEqual(values["AP"], metrics.at[key, "AP"])
