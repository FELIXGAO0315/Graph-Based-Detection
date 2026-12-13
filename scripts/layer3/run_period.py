"""Evaluate period-specific graph rules alongside the immutable v2.1 model."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

import period_model as model
from run_feedback import ROOT, config_for, json_default, load_method, log, measure

OUT = ROOT / "results/graph/period_model"
CUTOFFS = (10, 25, 50, 100)
STAGES = ("v2.1", "dates", "groups", "any_payment", "period")


def snapshot(bundle, cfg):
    """Same graph and candidate order as the selected observed-role run."""
    from meridian.context import Context
    from meridian.data import as_of
    from meridian.detectors import run_detectors
    from meridian.graph import validate

    if cfg["ranking"]["calibration"] != "prior" or cfg["labels"] is not None:
        raise ValueError("Period inference requires label-free settings")
    ctx = Context.for_detection(as_of(bundle, cfg["snapshot"]), cfg)
    errors = validate(ctx.graph)
    if errors:
        raise ValueError(errors)
    log(f"Graph ready at {cfg['snapshot']}")
    candidates = run_detectors(ctx, cfg["detectors"], cfg.get("exclude_detectors", ()))
    candidates.sort(key=lambda c: c.detector == "sponsor_approver_pair")
    edges = ctx.graph.edges
    edges = edges.loc[edges.source_table.isin(["tp_engagements", "tp_engagement_approvals",
                                              "tp_address_history", "tp_institution_links", "third_parties"]),
                      ["edge_id", "source_table", "source_record_id", "source_node_id", "target_node_id",
                       "relation_type", "valid_to"]]
    return SimpleNamespace(view=ctx.b, entity_of=ctx.entity_of, candidates=candidates,
                           edges=edges, graph_summary=ctx.graph.summary())


def options(base, dataset, period):
    cfg = config_for(base, "redundant_cleanup", period, dataset)
    cfg["labels"] = None
    return cfg


def save_csv(frame, path):
    frame.to_csv(path, index=False, lineterminator="\n", float_format="%.10g")


def save_json(data, path):
    with path.open("w", encoding="utf8", newline="\n") as target:
        json.dump(data, target, indent=2, default=json_default, sort_keys=True,
                  ensure_ascii=False, allow_nan=False)
        target.write("\n")


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(sub, snap, cfg):
    if sub.case_rank.tolist() != list(range(1, len(sub) + 1)) or not sub.score.is_monotonic_decreasing:
        raise ValueError("Non-contiguous ranks or increasing scores")
    visible = set(snap.view.third_parties.record_id)
    if not all(set(m.split("|")) <= visible for m in sub.member_record_ids):
        raise ValueError("Unobservable member")
    dates = pd.to_datetime(sub.emerged_at)
    if dates.isna().any() or dates.gt(cfg["snapshot"]).any():
        raise ValueError("Missing or future case date")
    if sub.typology_tags.str.contains("POLICY_VIOLATION").any():
        raise ValueError("Policy-only finding in the review queue")


def score_queue(sub, truth, dataset, period, stage):
    metrics, matched, _ = measure(sub, truth)
    hits = matched.dropna(subset=["matched_case"]).copy()
    row = dict(dataset=dataset, period=period, variant=stage, candidates=len(sub),
               standing_top100=int(sub.head(100).window_basis.eq("standing").sum()),
               **{f"hits@{k}": int(hits.case_rank.le(k).sum()) for k in CUTOFFS},
               **{k: metrics[k] for k in ("found", "n_planted", "AP", "mean_iou", "member_recall",
                                           "exact_recovery", "tag_exact", "tag_any", "worst_tag_recall")})
    details = hits.merge(sub[["case_rank", "typology_tags", "lead_detector", "member_record_ids"]],
                         on="case_rank", validate="one_to_one")
    return row, details.set_index("matched_case")


def comparison(truth, matches, visible, pools):
    from meridian.scorer import overlap

    key = truth.set_index("case_id")
    df = key[["typology_tags", "difficulty_tier"]].copy()
    df["members"] = key.members.map(len)
    df["visible"] = key.members.map(lambda group: len(group & visible))
    for name, pool in pools.items():
        df[name + "_best_iou"] = key.members.map(
            lambda group: max((overlap(group, m, "iou") for m in pool if group & m), default=0.))
    for name, hits in matches.items():
        df[name + "_rank"] = hits.case_rank.astype("Int64")
        if name in ("v2.1", "period"):
            df[name + "_iou"] = hits.overlap
            df[name + "_tags"] = hits.typology_tags
            df[name + "_lead"] = hits.lead_detector
    old, new = matches["v2.1"], matches["period"]
    shared = old.index.intersection(new.index)
    df["same_members"] = old.loc[shared, "member_record_ids"].eq(new.loc[shared, "member_record_ids"])
    return df.reset_index()


def review_bands(queues, matches):
    rows = []
    for name in ("v2.1", "period"):
        sub = queues[name]
        for lo, hi in zip((1, 11, 26, 51), CUTOFFS):
            band = sub[sub.case_rank.between(lo, hi)]
            for detector, g in band.groupby("lead_detector"):
                hits = g.case_rank.isin(matches[name].case_rank).sum()
                rows.append(dict(variant=name, ranks=f"{lo}-{hi}", lead_detector=detector,
                                 reviewed=len(g), matched=hits, unmatched=len(g) - hits))
    return pd.DataFrame(rows)


def sensitivity(queues, truth):
    """Repeat one-to-one assignment from scratch as the overlap bar rises."""
    from meridian.scorer import ScorerConfig, match, prepare_submission

    rows = []
    for variant in ("v2.1", "period"):
        sub = prepare_submission(queues[variant])
        for threshold in (.5, .6, .75, 1.):
            matches = match(sub, truth, ScorerConfig(threshold=threshold))
            hits = matches.loc[matches.matched_case.notna(), "case_rank"]
            rows.append(dict(variant=variant, min_iou=threshold, found=len(hits),
                             **{f"hits@{k}": int(hits.le(k).sum()) for k in CUTOFFS}))
    return pd.DataFrame(rows)


def evidence_tables(cases, candidates, dest):
    rows = []
    sponsors = []
    for c in candidates:
        if c.detector == "sponsor_concentration":
            ev = c.evidence
            start, end = ev["window"]
            if not start <= c.emerged_at <= end:
                raise ValueError("Sponsor date outside its own window")
            sponsors.append({"sponsor": ev["sponsor"], "window_start": start, "window_end": end,
                             "prior_date": ev["first_historical_reach"], "group_date": c.emerged_at,
                             "threshold_observed": ev["threshold_observed"],
                             "new_share": c.features["new_share"]})
        if c.detector in model.PRIORS or c.features.get("refined"):
            rows.append({"detector": c.detector, "members": sorted(c.members),
                         "date": c.emerged_at, "reason": c.reason, "evidence": c.evidence,
                         "edges": sorted(c.edges)})
    save_csv(pd.DataFrame(sponsors), dest / "sponsor_dates.csv")
    save_json(rows, dest / "additional_evidence.json")
    return pd.DataFrame([{"case_rank": c.rank, "priority_basis": c.priority_basis,
                          "priority_weight": c.window_weight} for c in cases if c.rank])


def evaluate_full(snap, cfg, period, digest, root=OUT):
    """Predict before opening the validation key. Never score TEST on other periods."""
    from meridian.ranking import SUBMISSION_COLUMNS

    dest = root / period.lower()
    dest.mkdir(parents=True, exist_ok=True)
    queues, pools = {}, {}
    for stage in STAGES if period == "VALIDATION" else ("v2.1", "period"):
        sub, cases, candidates, ctx = model.predict(snap, cfg, stage)
        verify(sub, snap, cfg)
        queues[stage] = sub
        if period == "VALIDATION" and stage in ("v2.1", "period"):
            pools[stage + "_detected"] = [c.members for c in candidates if "POLICY_VIOLATION" not in c.tags]
            pools[stage + "_assembled"] = [c.members for c in ctx.all_cases]
            pools[stage + "_in_window"] = [c.members for c in cases]
            pools[stage + "_queue"] = [set(m.split("|")) for m in sub.member_record_ids]
        if stage == "v2.1":
            archive = pd.read_csv(ROOT / f"results/graph/v2.1/full_dataset/{period.lower()}_cases.csv")
            pd.testing.assert_frame_equal(sub[SUBMISSION_COLUMNS], archive[SUBMISSION_COLUMNS], check_exact=True)
            if period == "TEST":
                submitted = pd.read_csv(ROOT / "output/v2.1/submission_TEST.csv")
                pd.testing.assert_frame_equal(sub[SUBMISSION_COLUMNS], submitted, check_exact=True)
            baseline_policy = ctx.policy_sub[SUBMISSION_COLUMNS]
    pd.testing.assert_frame_equal(ctx.policy_sub[SUBMISSION_COLUMNS], baseline_policy)
    audit = evidence_tables(cases, candidates, dest)
    ranked = sub.merge(audit, on="case_rank", validate="one_to_one")
    save_csv(ranked, dest / "ranked_cases.csv")
    if period == "VALIDATION":
        from meridian.scorer import load_labels
        path = ROOT / "Full Dataset/validation_student_safe.csv"
        truth = load_labels(path)
        if not (truth.split.str.lower().eq("validation").all() and
                truth.emergence_date.between(*cfg["window"]).all()):
            raise ValueError("Labels outside validation period")
        rows, matches = [], {}
        for stage, queue in queues.items():
            row, matches[stage] = score_queue(queue, truth, "full_dataset", period, stage)
            rows.append(row)
        save_csv(pd.DataFrame(rows), dest / "ablation.csv")
        save_csv(comparison(truth, matches, set(snap.view.third_parties.record_id), pools),
                 dest / "case_comparison.csv")
        save_csv(review_bands(queues, matches), dest / "review_bands.csv")
        save_csv(sensitivity(queues, truth), dest / "sensitivity.csv")
        log(pd.DataFrame(rows).to_string(index=False))
    else:
        old = queues["v2.1"]
        rows = []
        for k in CUTOFFS:
            a, b = old.head(k), sub.head(k)
            rows.append({"k": k, "common_groups": len(set(a.member_record_ids) & set(b.member_record_ids)),
                         "same_order": a.member_record_ids.equals(b.member_record_ids),
                         "same_five_columns": a[SUBMISSION_COLUMNS].equals(b[SUBMISSION_COLUMNS]),
                         "standing": int(b.window_basis.eq("standing").sum())})
        save_csv(pd.DataFrame(rows), dest / "stability.csv")
        log(pd.DataFrame(rows).to_string(index=False))
    files = ["ranked_cases.csv", "sponsor_dates.csv", "additional_evidence.json"]
    files += (["ablation.csv", "case_comparison.csv", "review_bands.csv", "sensitivity.csv"]
              if period == "VALIDATION" else ["stability.csv"])
    save_json({"period": period, "scope": "period experiment, no submission or historical carry-forward",
               "configuration": cfg, "graph": snap.graph_summary, "input_hashes": snap.view.input_hashes,
               "v21_modules": digest, "model": file_digest(Path(model.__file__)),
               "runner": file_digest(Path(__file__)), "priors": model.PRIORS,
               "evaluation_label_hash": file_digest(path) if period == "VALIDATION" else None,
               "outputs": {name: file_digest(dest / name) for name in files}}, dest / "manifest.json")


def evaluate_starter(bundle, base, root=OUT):
    from meridian.scorer import load_labels, case_periods, PERIODS

    truth = load_labels(ROOT / "student_bundle/labelled_cases_TRAINING_SET.csv")
    splits = case_periods(truth, bundle.third_parties)
    rows = []
    for period in PERIODS:
        cfg = options(base, "starter", period)
        snap = snapshot(bundle, cfg)
        labels = truth[truth.case_id.isin(splits.loc[splits.period == period, "case_id"])]
        for stage in ("v2.1", "period"):
            sub = model.predict(snap, cfg, stage)[0]
            verify(sub, snap, cfg)
            rows.append(score_queue(sub, labels, "starter", period, stage)[0])
    root.mkdir(parents=True, exist_ok=True)
    save_csv(pd.DataFrame(rows), root / "starter.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("validate", "test", "all"), default="validate")
    args = parser.parse_args()
    base, digest = load_method()
    from meridian.data import load_bundle
    if args.stage != "test":
        evaluate_starter(load_bundle(ROOT / "student_bundle"), base)
    bundle = load_bundle(ROOT / "Full Dataset")
    for period in {"validate": ["VALIDATION"], "test": ["TEST"], "all": ["VALIDATION", "TEST"]}[args.stage]:
        cfg = options(base, "full_dataset", period)
        evaluate_full(snapshot(bundle, cfg), cfg, period, digest)


if __name__ == "__main__":
    main()
