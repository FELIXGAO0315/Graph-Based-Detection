"""Checks on ranking-only decisions and the saved evaluation."""
import json
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace as Obj

import pandas as pd

import evidence_ranking as er
import run_rank_study as study

if "meridian" not in sys.modules:
    study.load_method()


class RankingRules(unittest.TestCase):
    def test_unrelated_approver_cannot_validate_the_flagged_pair(self):
        graph = er.Evidence.__new__(er.Evidence)
        graph.entity = {"a": "a", "b": "b"}
        graph.joined = dict.fromkeys("ab", pd.Timestamp("2024-01-01"))
        graph.start, graph.end = pd.Timestamp("2025-01-01"), pd.Timestamp("2025-12-31")
        graph.registered = dict.fromkeys("ab", set())
        graph.sponsors = dict.fromkeys("ab", [("s", graph.start)])
        graph.approvers = dict.fromkeys("ab", [("other", graph.start)])
        graph.financial_paths = {("s", "ap"): {"a"}, ("s", "other"): {"a", "b"}}
        candidate = Obj(detector="sponsor_approver_pair", members=set("ab"), features={"pair_n": 5, "surprise": 5},
                        evidence=dict(sponsor="s", approver="ap", compliance_review_gaps=0,
                                      under_authority=5, unapproved_engagements=[]))
        case = Obj(candidates=[candidate], support=[], window_basis="emerged", primary_tag=er.PAIR,
                   effective=.5, calibrated=.5, window_weight=1.)
        row = Obj(member_record_ids="a|b", typology_tags=er.PAIR, case_rank=1)
        self.assertIn("single_current_approval", graph.extract(case, row)["discounts"])
        graph.financial_paths["s", "ap"].add("b")
        self.assertEqual(graph.extract(case, row)["discounts"], "")

    def test_repeated_sources_are_not_independent(self):
        self.assertEqual(er.family_score(["routing", "routing"]), 0)
        self.assertEqual(er.family_score(["ownership", "routing", "routing"]), 1)
        self.assertEqual(er.family_score(["location", "onboarding", "ownership", "routing"]), 2)

    def test_no_bonus_for_standing_signals(self):
        f = pd.DataFrame(dict(votes=[2, 2], events="move", final_tag=er.DENSE, prior_tag=er.OWNER,
                              current_links="address", original_score=.35, window=["standing", "finding"],
                              growth_credit=0., discounts=""))
        amounts = er.contributions(f).sum(axis=1)
        self.assertEqual(amounts.iloc[0], 0)
        self.assertGreater(amounts.iloc[1], 0)

    def test_prefix_and_ties(self):
        q = pd.DataFrame(dict(case_rank=[1, 2, 3, 4], score=[.55, .44, .39, .39]))
        f = q.rename(columns={"case_rank": "original_rank", "score": "original_score"})
        change = pd.Series([0., -.1, .5, .5])
        revised = er.adjust(q, f, change, keep=1)
        self.assertEqual(revised.original_rank.tolist(), [1, 3, 4, 2])
        self.assertEqual(revised.score.iloc[0], .55)
        self.assertTrue(revised.score.is_monotonic_decreasing)
        self.assertEqual(er.adjust(q, f, change, keep=0).original_rank.tolist(), [3, 4, 1, 2])
        with self.assertRaises(ValueError):
            er.adjust(q, f.iloc[::-1], change)


@unittest.skipUnless((study.OUT / "validation/metrics.csv").exists(), "Run the ranking study first")
class RankingStudyChecks(unittest.TestCase):
    def test_cutoff_review_against_individual_rankings(self):
        for period in ("validation", "test"):
            dest = study.OUT / period
            if not (dest / "manifest.json").exists():
                continue
            review = pd.read_csv(dest / "cutoff_review.csv")
            ranked = pd.read_csv(dest / "guarded_120.csv")
            self.assertEqual(review.rank_120.iloc[:50].tolist(), list(range(1, 51)))
            self.assertEqual(review.original_rank.iloc[:50].tolist(), ranked.original_rank.iloc[:50].tolist())
            self.assertEqual("guarded_120_match" in review, period == "validation")
            for k in (25, 50):
                self.assertEqual(review[f"runs_in_top{k}"].sum(), k * len(study.STRENGTHS))
                flags = review[f"change_at_{k}"]
                self.assertEqual(flags.eq("entered").sum(), flags.eq("left").sum())
                self.assertEqual(flags.eq("entered").sum(), ranked.head(k).original_rank.gt(k).sum())
                if period == "validation":
                    metrics = pd.read_csv(dest / "metrics.csv").set_index("variant")
                    for col, name, rank in (("v22_match", "v2.2", "original_rank"),
                                            ("guarded_120_match", "guarded_120", "rank_120")):
                        self.assertEqual(review.loc[review[rank].le(k), col].count(), metrics.at[name, f"hits@{k}"])

    def test_reproduce_primary_scores_from_full_labels(self):
        from meridian.scorer import load_labels
        labels = load_labels(study.ROOT / "Full Dataset/validation_student_safe.csv")
        folder = study.OUT / "validation"
        metrics = pd.read_csv(folder / "metrics.csv").set_index("variant")
        for name in study.PICKS:
            sub = pd.read_csv(folder / (name + ".csv"))
            values, matches, _ = study.rp.measure(sub, labels)
            hits = matches.loc[matches.matched_case.notna(), "case_rank"]
            for k in study.rp.CUTOFFS:
                self.assertEqual(hits.le(k).sum(), metrics.at[name, f"hits@{k}"])
            self.assertAlmostEqual(values["AP"], metrics.at[name, "AP"])
            for col in ("found", "mean_iou", "tag_exact", "exact_recovery"):
                self.assertAlmostEqual(values[col], metrics.at["v2.2", col])

    def test_revisions_only_reorder_and_rescore(self):
        for period in ("validation", "test"):
            dest = study.OUT / period
            if not (dest / "manifest.json").exists():
                continue
            meta = json.loads((dest / "manifest.json").read_text(encoding="utf8"))
            self.assertEqual(meta["evaluation_label_hash"] is None, period == "test")
            self.assertEqual(meta["scorer"], study.rp.file_digest(Path(er.__file__)))
            self.assertEqual(meta["runner"], study.rp.file_digest(Path(study.__file__)))
            for filename, digest in meta["outputs"].items():
                self.assertEqual(study.rp.file_digest(dest / filename), digest)
            prior = pd.read_csv(study.rr.OUT / period / "ranked_cases.csv")
            for name in study.PICKS:
                ranked = pd.read_csv(dest / (name + ".csv"))
                self.assertTrue(ranked.score.is_monotonic_decreasing)
                original = ranked.sort_values("original_rank").reset_index(drop=True)
                self.assertEqual(original.original_rank.tolist(), prior.case_rank.tolist())
                for col in ["typology_tags", "member_record_ids", "reason_codes"]:
                    pd.testing.assert_series_equal(original[col], prior[col])
                if name.startswith("guarded"):
                    self.assertEqual(ranked.original_rank[:10].tolist(), list(range(1, 11)))
                    pd.testing.assert_series_equal(ranked.score[:10], prior.score[:10], check_exact=True)
