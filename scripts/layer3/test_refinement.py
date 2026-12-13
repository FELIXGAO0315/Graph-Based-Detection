"""Regression tests for evidence-based case boundaries and typology decisions."""
import json
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace as Obj

import pandas as pd

import case_refinement as cr
import run_refinement as rr
import run_period as rp

if "meridian" not in sys.modules:
    rr.load_method()


class BoundaryTests(unittest.TestCase):
    def test_registry_resolution_preserves_aliases_and_independently_supported_records(self):
        matches = pd.DataFrame([
            ("a", "one", "lei", 1., "accepted"),
            ("b", "one", "name_fuzzy", .75, "accepted"),
            ("c", "one", "name_fuzzy", .72, "accepted"),
            ("d", "one", "name_fuzzy", .72, "accepted"),
            ("e", "two", "name_fuzzy", .74, "accepted"),
            ("f", "two", "name_jurisdiction", .9, "candidate"),
        ], columns=["record_id", "statement_id", "method", "confidence", "status"])
        entity = dict(zip("abcdef", "aabdef"))
        self.assertEqual(cr.registry_conflicts(matches, entity, {"d"}), {"c"})

    def test_disjoint_or_equally_supported_approvals_do_not_force_a_merge(self):
        self.assertEqual(cr.connected_core(["ab", "cd", "bc", "e"]), set("abcd"))
        self.assertEqual(cr.connected_core(["ab", "cd"]), set())
        self.assertEqual(cr.connected_core([]), set())

    def test_overlap_is_checked_against_other_proposals_and_the_original_queue(self):
        cases = [Obj(rank=1, members=frozenset("abc")), Obj(rank=2, members=frozenset("def"))]
        proposals = {i: cr.Decision(frozenset("abcd"), ()) for i in (1, 2)}
        self.assertEqual(set(cr.conflict_reasons(cases, proposals, 15)), {1, 2})
        proposals[2].members = frozenset("abc")
        self.assertEqual(cr.conflict_reasons(cases, proposals, 15)[2], "overlap")
        self.assertEqual(cr.conflict_reasons(cases, proposals, 3)[1], "size")

    def test_sponsor_window_requires_batches_and_same_financial_path(self):
        review = cr.Review.__new__(cr.Review)
        review.start = pd.Timestamp("2025-01-01")
        review.entity = dict(zip("abcdef", "abcdef"))
        dates = pd.to_datetime(["2025-02-01", "2025-02-01", "2025-03-24",
                                "2025-03-24", "2025-01-05", "2025-01-06"])
        review.first = pd.DataFrame(dict(market="M", sponsor_employee_id="S", start_date=dates,
                                         engagement_id=list("abcdef"), entity=list("abcdef"),
                                         record_id=list("abcdef")))
        review.fin = review.first.assign(approver_employee_id=list("xxyyxy"))
        review.fin.loc[5, "approver_employee_id"] = "other"
        candidate = Obj(evidence=dict(sponsor="S", engagements=list("abcd"), window=(dates[0], dates[3])),
                        edges=["edge"])
        def members():
            d = cr.Decision(frozenset("abcd"), ())
            review.sponsor_window(d, candidate)
            return d.members
        self.assertEqual(members(), set("abcde"))
        review.first.loc[4, "start_date"] = pd.Timestamp("2024-12-01")
        self.assertEqual(members(), set("abcd"))
        review.first.loc[4, "start_date"] = dates[4]
        review.first.loc[1, "start_date"] += pd.Timedelta(days=3)
        review.first.loc[2, "start_date"] -= pd.Timedelta(days=5)
        self.assertEqual(members(), set("abcd"))

    def test_bridge_and_ownership_layers_must_intersect_on_one_record(self):
        review = cr.Review.__new__(cr.Review)
        review.entity = {"a": "a", "b": "b"}
        review.by_vendor = {}
        bridge = Obj(detector="bridge", members={"a"}, edges=["bridge"], reason="Bridge")
        layer = Obj(detector="layered_ownership", members={"b"}, edges=["layer"], features={"layers": 3})
        link = Obj(detector="ownership_overlap", members={"a", "b"}, edges=["link"], reason="Shared")
        case = Obj(members=frozenset("ab"), selected_tags=(cr.OWNER,),
                   candidates=[bridge, layer, link], support=[])
        self.assertEqual(review.decide(case).tags, (cr.OWNER,))
        layer.members = {"a"}
        d = review.decide(case)
        self.assertEqual(d.tags, (cr.BRIDGE, cr.LAYERS, cr.OVERLAP))
        self.assertEqual(d.references, {"bridge", "layer", "link"})
        self.assertEqual(case.selected_tags, (cr.OWNER,))

    def test_labels_or_wrong_snapshot_rejected_before_inference(self):
        snap = Obj(view=Obj(as_of=pd.Timestamp("2025-06-30")))
        for cutoff, source in (("2024-06-30", None), ("2025-06-30", "key")):
            with self.assertRaises(ValueError):
                cr.Review(snap, dict(snapshot=cutoff, labels=source), [], None)


@unittest.skipUnless((rr.OUT / "validation/manifest.json").exists(), "Run the local experiment first")
class RefinementResults(unittest.TestCase):
    def test_fixed_alerts_and_decision_records(self):
        for period in ("validation", "test"):
            folder = rr.OUT / period
            if not (folder / "manifest.json").exists():
                continue
            meta = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
            self.assertEqual(meta["evaluation_label_hash"] is None, period == "test")
            for name, digest in meta["code"].items():
                self.assertEqual(rp.file_digest(Path(__file__).parent / name), digest)
            for name, digest in meta["outputs"].items():
                self.assertEqual(rp.file_digest(folder / name), digest)
            old = pd.read_csv(rp.OUT / period / "ranked_cases.csv").set_index("case_rank")
            new = pd.read_csv(folder / "ranked_cases.csv").set_index("case_rank")
            audit = json.loads((folder / "decisions.json").read_text(encoding="utf8"))
            pd.testing.assert_series_equal(old.score, new.score, check_exact=True)
            self.assertFalse(new.member_record_ids.duplicated().any())
            edits = old.member_record_ids.ne(new.member_record_ids) | old.typology_tags.ne(new.typology_tags)
            self.assertEqual(set(old.index[edits]), {x["case_rank"] for x in audit if x["rules"]})
            for item in audit:
                i = item["case_rank"]
                a = set(old.at[i, "member_record_ids"].split("|"))
                b = set(new.at[i, "member_record_ids"].split("|"))
                self.assertEqual(a - b, set(item["removed"]))
                self.assertEqual(b - a, set(item["added"]))
                self.assertEqual(item["revised_tags"], new.at[i, "typology_tags"].split("|"))
                if edits.at[i]:
                    self.assertTrue(item["references"] and item["reasons"])
            if period == "test":
                self.assertTrue(old.head(50).member_record_ids.equals(new.head(50).member_record_ids))

    def test_full_membership_and_tag_sets_are_scored_independently(self):
        from meridian.scorer import load_labels
        key = load_labels(rr.ROOT / "Full Dataset/validation_student_safe.csv")
        folder = rr.OUT / "validation"
        metrics = pd.read_csv(folder / "metrics.csv").set_index("variant")
        table = pd.read_csv(folder / "cases.csv")
        self.assertEqual(set(key.case_id), set(table.case_id))
        self.assertTrue(table.period_rank.equals(table.joint_rank))
        for name, dest in [("period", rp.OUT / "validation"), ("joint", folder)]:
            queue = pd.read_csv(dest / "ranked_cases.csv")
            row, hits = rp.score_queue(queue, key, "full_dataset", "VALIDATION", name)
            for k in (*["hits@" + str(k) for k in rp.CUTOFFS], "found", "AP", "tag_exact", "mean_iou"):
                self.assertAlmostEqual(row[k], metrics.at[name, k])
            expected = key.set_index("case_id").loc[hits.index]
            both = sum(set(r.typology_tags.split("|")) == t.tags and
                       set(r.member_record_ids.split("|")) == t.members
                       for r, t in zip(hits.itertuples(), expected.itertuples()))
            self.assertEqual(both, metrics.at[name, "both_exact"])
        self.assertTrue((table.dropna(subset=["period_iou"]).eval("joint_iou >= period_iou")).all())
        self.assertTrue(table.loc[table.period_tags_equal.eq(True), "joint_tags_equal"].eq(True).all())
