"""Local ranking experiments on v2.2. No release or submission writes."""
from pathlib import Path
import argparse

import pandas as pd

import evidence_ranking as er
import run_period as rp
import run_refinement as rr
from run_feedback import ROOT, load_method, log

OUT = ROOT / "results/graph/ranking_study"
PICKS = ("guarded", "guarded_120", "open", "open_120")
STRENGTHS = (60, 80, 100, 120, 140)


def infer(cfg, snap, prepared, full=True):
    """Reproduce v2.2, freeze its final rows, and rerank before reading labels."""
    _, cases, _, reg = prepared
    queues, _ = rr.infer(snap, cfg, *prepared)
    q = queues["joint"].reset_index(drop=True)
    f = er.features(snap, cfg, reg, cases, q)
    prior = cfg["ranking"]["prior"]
    terms = er.contributions(f, prior)
    change = terms.sum(axis=1)
    variants = {"v2.2": q.assign(original_rank=q.case_rank)}
    if full:
        variants["replay_final_tags"] = er.rerank(cases, q, f, [1.] * len(f))
        naive = .1 * (f.detectors - 1).clip(0, 2)
        variants["detector_count"] = er.adjust(q, f, naive, unit=prior)
        variants["sources_only"] = er.adjust(q, f, terms.independent_sources, unit=prior)
        variants["discounts_only"] = er.adjust(q, f, terms.weak_support, unit=prior)
        variants["multiplicative"] = er.adjust(q, f, change, unit=f.original_score)
        for col in terms:
            variants["without_" + col] = er.adjust(q, f, change - terms[col], unit=prior)
    for keep, mode in ((10, "guarded"), (0, "open")):
        for pct in STRENGTHS:
            name = mode if pct == 100 else f"{mode}_{pct}"
            variants[name] = er.adjust(q, f, change, keep=keep, strength=pct / 100., unit=prior)
    for name, ranked in variants.items():
        rp.verify(ranked, snap, cfg)
        restored = ranked.sort_values("original_rank").reset_index(drop=True)
        pd.testing.assert_frame_equal(restored[["member_record_ids", "typology_tags", "reason_codes"]],
                                      q[["member_record_ids", "typology_tags", "reason_codes"]])
        if name.startswith("guarded"):
            pd.testing.assert_frame_equal(ranked[q.columns].head(10), q.head(10))
    evidence = pd.concat([f, terms], axis=1)
    for name in PICKS:
        evidence[name + "_rank"] = f.original_rank.map(variants[name].set_index("original_rank").case_rank)
    return variants, evidence


def compare(variants, labels, period, dataset):
    rows = []
    assignment = {}
    for name, queue in variants.items():
        row, hits = rp.score_queue(queue, labels, dataset, period, name)
        rows.append(row)
        assignment[name] = hits.case_rank
    return pd.DataFrame(rows), pd.DataFrame(assignment)


def turnover(variants):
    rows = []
    for name, frame in variants.items():
        for k in rp.CUTOFFS:
            top = frame.original_rank.head(k).tolist()
            rows.append(dict(variant=name, k=k, same_order=top == list(range(1, k + 1)),
                             retained=sum(i <= k for i in top), moved_in="|".join(str(i) for i in top if i > k),
                             moved_out="|".join(str(i) for i in range(1, k + 1) if i not in top)))
    return pd.DataFrame(rows)


def cutoff_review(variants, evidence):
    """Review membership changes and sensitivity across the guarded runs."""
    audit = evidence[["original_rank", "final_tag", "window", "families", "events", "discounts"]].copy()
    ranks = []
    for pct in STRENGTHS:
        key = "guarded" if pct == 100 else f"guarded_{pct}"
        column = f"rank_{pct}"
        audit[column] = audit.original_rank.map(variants[key].set_index("original_rank").case_rank)
        ranks.append(column)
    for k in (25, 50):
        audit[f"runs_in_top{k}"] = audit[ranks].le(k).sum(axis=1)
        audit[f"change_at_{k}"] = "out"
        audit.loc[audit.original_rank.le(k), f"change_at_{k}"] = "left"
        audit.loc[audit.rank_120.le(k), f"change_at_{k}"] = "entered"
        audit.loc[audit.original_rank.le(k) & audit.rank_120.le(k), f"change_at_{k}"] = "kept"
    return audit[audit.original_rank.le(50) | audit.runs_in_top50.gt(0)].sort_values("rank_120")


def full_run(period, cfg, snap, prepared, root=OUT):
    from meridian.ranking import SUBMISSION_COLUMNS
    if period not in ("VALIDATION", "TEST"):
        raise ValueError(period)
    variants, evidence = infer(cfg, snap, prepared)
    archive = (ROOT / "results/graph/v2.2/submission_14_VALIDATION.csv" if period == "VALIDATION"
               else ROOT / "output/v2.2/submission_TEST.csv")
    q = variants["v2.2"]
    pd.testing.assert_frame_equal(q[SUBMISSION_COLUMNS], pd.read_csv(archive), check_exact=True)
    dest = root / period.lower()
    dest.mkdir(parents=True, exist_ok=True)
    stability = turnover(variants)
    review = cutoff_review(variants, evidence)
    files = {"turnover.csv": stability, "evidence.csv": evidence, "cutoff_review.csv": review}
    for name in PICKS:
        files[name + ".csv"] = variants[name][["original_rank", *SUBMISSION_COLUMNS]]
    label_hash = None
    if period == "VALIDATION":
        from meridian.scorer import load_labels
        key = ROOT / "Full Dataset/validation_student_safe.csv"
        labels = load_labels(key)
        if not labels.split.str.upper().eq(period).all() or not labels.emergence_date.between(*cfg["window"]).all():
            raise ValueError("Unexpected label period")
        label_hash = rp.file_digest(key)
        metrics, ranks = compare(variants, labels, period, "full_dataset")
        files["metrics.csv"] = metrics
        files["matched_ranks.csv"] = labels[["case_id", "typology_tags"]].merge(
            ranks.reset_index(), left_on="case_id", right_on="matched_case", how="left").drop(columns="matched_case")
        diag = evidence.copy()
        diag["matched_case"] = diag.original_rank.map({k: name for name, k in ranks["v2.2"].items()})
        review["v22_match"] = diag.matched_case
        review["guarded_120_match"] = review.rank_120.map({k: name for name, k in ranks["guarded_120"].items()})
        diag["lead_detector"] = q.lead_detector
        diag["reason"] = q.reason_codes
        diag["diversity_and_overlap_factor"] = diag.original_score / diag.before_decay
        files["below_50.csv"] = diag[diag.matched_case.notna() & diag.original_rank.gt(50)]
        files["unmatched_top50.csv"] = diag[diag.matched_case.isna() & diag.original_rank.le(50)]
        log(metrics[["variant", "hits@10", "hits@25", "hits@50", "hits@100", "AP"]].to_string(index=False))
    else:
        log(stability[stability.variant.isin(PICKS)][["variant", "k", "retained", "same_order"]].to_string(index=False))
    for name, data in files.items():
        rp.save_csv(data, dest / name)
    rp.save_json(dict(version="local ranking study on v2.2", graph=snap.graph_summary,
                      release_file=rp.file_digest(archive), evaluation_label_hash=label_hash,
                      scorer=rp.file_digest(Path(er.__file__)), runner=rp.file_digest(Path(__file__)),
                      outputs={name: rp.file_digest(dest / name) for name in files}), dest / "manifest.json")


def starter(base, get_data, root=OUT):
    from meridian.data import load_bundle
    from meridian.scorer import PERIODS, case_periods, load_labels
    rows, matches = [], []
    b = load_bundle(ROOT / "student_bundle")
    labels = load_labels(ROOT / "student_bundle/labelled_cases_TRAINING_SET.csv")
    splits = case_periods(labels, b.third_parties)
    for period in PERIODS:
        variants, _ = infer(*get_data(b, rp.options(base, "starter", period), period), full=False)
        truth = labels[labels.case_id.isin(splits.loc[splits.period.eq(period), "case_id"])]
        metrics, ranks = compare(variants, truth, period, "starter")
        rows.append(metrics)
        matches.append(ranks.reset_index().assign(period=period))
    root.mkdir(parents=True, exist_ok=True)
    rp.save_csv(pd.concat(rows, ignore_index=True), root / "starter.csv")
    rp.save_csv(pd.concat(matches, ignore_index=True), root / "starter_ranks.csv")


def build(bundle, cfg, period):
    snap = rp.snapshot(bundle, cfg)
    return cfg, snap, rr.inputs(snap, cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("validate", "test", "all"), default="validate")
    stage = parser.parse_args().stage
    base, _ = load_method()
    from meridian.data import load_bundle
    if stage != "test":
        starter(base, build)
    bundle = load_bundle(ROOT / "Full Dataset")
    for period in {"validate": ["VALIDATION"], "test": ["TEST"], "all": ["VALIDATION", "TEST"]}[stage]:
        full_run(period, *build(bundle, rp.options(base, "full_dataset", period), period))


if __name__ == "__main__":
    main()
