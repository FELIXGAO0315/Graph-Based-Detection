"""Run and evaluate case refinement without changing either archived queue."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import case_refinement as cr
import period_model
import run_period as rp
from run_feedback import ROOT, load_method, log

OUT = ROOT / "results/graph/case_refinement"


def inputs(snap, cfg):
    from meridian.context import Context
    sub, cases, candidates, _ = period_model.predict(snap, cfg)
    registry = Context(snap.view, cfg).reg_matches
    return sub, cases, candidates, registry


def infer(snap, cfg, seed, cases, candidates, registry, ablate=False):
    review = cr.Review(snap, cfg, candidates, registry)
    queues = {"period": seed}
    if ablate:
        queues["boundaries"] = cr.refine(review, seed, cases, cfg, classify=False)[0]
        queues["tags"] = cr.refine(review, seed, cases, cfg, boundaries=False)[0]
    queues["joint"], audit = cr.refine(review, seed, cases, cfg)
    for q in queues.values():
        rp.verify(q, snap, cfg)
    return queues, audit


def evaluate(queues, truth, visible, dataset, period):
    """Score each queue independently against the untrimmed answer key."""
    table = truth.set_index("case_id")[["typology_tags"]].copy()
    table["members"] = truth.set_index("case_id").members.map(len)
    table["visible"] = truth.set_index("case_id").members.map(lambda group: len(group & visible))
    metrics = []
    for name, sub in queues.items():
        row, hits = rp.score_queue(sub, truth, dataset, period, name)
        details = truth.set_index("case_id").loc[hits.index]
        tags = hits.typology_tags.map(lambda t: set(t.split("|")))
        members = hits.member_record_ids.map(lambda m: set(m.split("|")))
        same_tags = tags.eq(details.tags)
        same_group = members.eq(details.members)
        row.update(exact_groups=int(same_group.sum()), exact_tags=int(same_tags.sum()),
                   both_exact=int((same_tags & same_group).sum()),
                   both_exact_top50=int((same_tags & same_group & hits.case_rank.le(50)).sum()),
                   members_extra=sum(len(m - t) for m, t in zip(members, details.members)),
                   visible_missing=sum(len((t & visible) - m) for m, t in zip(members, details.members)),
                   tags_extra=sum(len(m - t) for m, t in zip(tags, details.tags)),
                   tags_missing=sum(len(t - m) for m, t in zip(tags, details.tags)),
                   tag_jaccard=sum(len(m & t) / len(m | t) for m, t in zip(tags, details.tags)) / max(1, len(hits)))
        metrics.append(row)
        if name in ("period", "joint"):
            table[name + "_rank"] = hits.case_rank.astype("Int64")
            table[name + "_iou"] = hits.overlap
            table[name + "_tags"] = hits.typology_tags
            table[name + "_tags_equal"] = same_tags
            for suffix, actual, expected in (("member", members, details.members), ("tag", tags, details.tags)):
                table.loc[hits.index, name + "_missing_" + suffix] = [
                    "|".join(sorted(t - m)) for m, t in zip(actual, expected)]
                table.loc[hits.index, name + "_extra_" + suffix] = [
                    "|".join(sorted(m - t)) for m, t in zip(actual, expected)]
        if name == "joint":
            table.loc[hits.index, "missing_visible"] = [
                "|".join(sorted((t & visible) - m)) for m, t in zip(members, details.members)]
    return pd.DataFrame(metrics), table.reset_index()


def stability(seed, final):
    rows = []
    for k in (*rp.CUTOFFS, len(seed)):
        a, b = seed.head(k), final.head(k)
        members = a.member_record_ids.ne(b.member_record_ids)
        tags = a.typology_tags.ne(b.typology_tags)
        rows.append(dict(k=k, member_edits=int(members.sum()), tag_edits=int(tags.sum()),
                         changed_rows=int((members | tags).sum()), same_scores=a.score.equals(b.score)))
    return pd.DataFrame(rows)


def run_full(snap, cfg, period, digest, prepared=None, root=OUT):
    from meridian.ranking import SUBMISSION_COLUMNS
    if period not in ("VALIDATION", "TEST"):
        raise ValueError(period)
    validation = period == "VALIDATION"
    seed, cases, candidates, registry = prepared if prepared is not None else inputs(snap, cfg)
    queues, audit = infer(snap, cfg, seed, cases, candidates, registry, ablate=validation)
    # Read the archive only after inference. It is never used as a feature.
    previous = rp.OUT / period.lower() / "ranked_cases.csv"
    if previous.exists():
        prior = pd.read_csv(previous)
        pd.testing.assert_frame_equal(seed[SUBMISSION_COLUMNS], prior[SUBMISSION_COLUMNS], check_exact=True)
    dest = root / period.lower()
    dest.mkdir(parents=True, exist_ok=True)
    final = queues["joint"]
    stability_table = stability(seed, final)
    # Preserve the time and detector that originally raised the alert, without
    # implying that all later corroborating records already existed then.
    ranked = final.rename(columns={"emerged_at": "alert_emerged_at", "all_tags": "evidence_tags"})
    ranked["review_as_of"] = cfg["snapshot"]
    rules = {a["case_rank"]: "|".join(a["rules"]) for a in audit}
    ranked["review_rules"] = ranked.case_rank.map(rules).fillna("")
    files = {"ranked_cases.csv": ranked, "stability.csv": stability_table}
    key_hash = None
    if validation:
        from meridian.scorer import load_labels
        key = ROOT / "Full Dataset/validation_student_safe.csv"
        truth = load_labels(key)
        if not (truth.split.str.upper().eq(period).all() and truth.emergence_date.between(*cfg["window"]).all()):
            raise ValueError("Unexpected answer key")
        key_hash = rp.file_digest(key)
        metrics, comparisons = evaluate(queues, truth, set(snap.view.third_parties.record_id),
                                        "full_dataset", period)
        files["metrics.csv"] = metrics
        files["cases.csv"] = comparisons
        log(metrics[["variant", "found", "exact_groups", "exact_tags", "both_exact", "mean_iou"]].to_string(index=False))
    else:
        log(stability_table.to_string(index=False))
    for name, table in files.items():
        rp.save_csv(table, dest / name)
    rp.save_json(audit, dest / "decisions.json")
    rp.save_json(dict(period=period, graph=snap.graph_summary, input_hashes=snap.view.input_hashes,
                      configuration=cfg, evaluation_label_hash=key_hash, v21_modules=digest,
                      code={p.name: rp.file_digest(p) for p in map(Path, (
                          __file__, cr.__file__, rp.__file__, period_model.__file__))},
                      outputs={name: rp.file_digest(dest / name) for name in [*files, "decisions.json"]}),
                 dest / "manifest.json")


def run_starter(bundle, base, root=OUT):
    from meridian.scorer import PERIODS, case_periods, load_labels
    truth = load_labels(ROOT / "student_bundle/labelled_cases_TRAINING_SET.csv")
    splits = case_periods(truth, bundle.third_parties)
    rows = []
    for period in PERIODS:
        cfg = rp.options(base, "starter", period)
        snap = rp.snapshot(bundle, cfg)
        queues, _ = infer(snap, cfg, *inputs(snap, cfg))
        labels = truth[truth.case_id.isin(splits.loc[splits.period == period, "case_id"])]
        rows.append(evaluate(queues, labels, set(snap.view.third_parties.record_id), "starter", period)[0])
    root.mkdir(parents=True, exist_ok=True)
    rp.save_csv(pd.concat(rows, ignore_index=True), root / "starter.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("validate", "test", "all"), default="validate")
    stage = parser.parse_args().stage
    base, digest = load_method()
    from meridian.data import load_bundle
    if stage != "test":
        run_starter(load_bundle(ROOT / "student_bundle"), base)
    bundle = load_bundle(ROOT / "Full Dataset")
    for period in {"validate": ["VALIDATION"], "test": ["TEST"], "all": ["VALIDATION", "TEST"]}[stage]:
        cfg = rp.options(base, "full_dataset", period)
        run_full(rp.snapshot(bundle, cfg), cfg, period, digest)


if __name__ == "__main__":
    main()
