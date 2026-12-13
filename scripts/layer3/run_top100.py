"""Local experiments on persistent activity in the v2.2 review queue."""
import argparse
from pathlib import Path

import pandas as pd

import recurring_evidence as recurring
import run_rank_study as study
from run_feedback import ROOT, load_method, log
from run_period import file_digest, options, save_csv, save_json, verify

OUT = ROOT / "results/graph/top100_study"


def infer(cfg, snap, prepared, grid=None):
    queues, f = study.infer(cfg, snap, prepared, full=False)
    base = queues["v2.2"]
    activity = recurring.collect(cfg, snap, prepared[1], base, f)

    def run(**kwargs):
        return recurring.reorder(base, queues["open_120"], activity, cfg["ranking"]["prior"], **kwargs)

    variants = {"v2.2": base, "conditional": run(rules=()),
                "any_payment": run(rules=("any_months",), months=1),
                "paid_quarter": run(rules=("any_months",)),
                "unlimited_age": run(rules=("all_ages",)),
                "short_lookback": run(rules=("short_lookback",)),
                **{key: run(rules=(key,)) for key in recurring.RULES},
                "one_month": run(months=1), "six_months": run(months=6),
                "strength_40": run(strength=.4), "strength_60": run(strength=.6),
                "strength_65": run(strength=.65),
                "recurring": run()}
    if grid is not None:
        for age, rules in (("6", ("short_lookback",)), ("12", recurring.RULES),
                           ("unlimited", ("all_ages",))):
            for months in (1, 3, 6):
                for strength in (.4, .5, .6):
                    grid[age, months, strength] = run(rules=rules, months=months, strength=strength)
    fixed = ["member_record_ids", "typology_tags", "reason_codes"]
    for name, queue in variants.items():
        verify(queue, snap, cfg)
        q = queue.sort_values("original_rank").reset_index(drop=True)
        pd.testing.assert_frame_equal(q[fixed], base[fixed])
        activity[name + "_rank"] = q.case_rank
    return variants, activity


def differences(variants):
    baseline = variants["conditional"]
    rows = []
    for name, queue in variants.items():
        for k in study.rp.CUTOFFS:
            old = baseline.original_rank.head(k).tolist()
            new = queue.original_rank.head(k).tolist()
            rows.append(dict(variant=name, k=k, same_order=old == new,
                             same_members=len(set(new) & set(old)),
                             entered="|".join(str(i) for i in new if i not in old),
                             left="|".join(str(i) for i in old if i not in new)))
    return pd.DataFrame(rows)


def sensitivity(grid, baseline, truth):
    """Measure turnover everywhere and independently rescore each labelled run."""
    rows = []
    for (age, months, strength), sub in grid.items():
        moved = sub.original_rank.head(100)
        entrants = moved[~moved.isin(baseline.original_rank.head(100))]
        row = dict(prior_months=age, paid_months=months, strength=strength,
                   same_top50_order=sub.original_rank.head(50).equals(baseline.original_rank.head(50)),
                   new_top100=len(entrants), entered="|".join(map(str, entrants)))
        if truth is not None:
            _, matched, _ = study.rp.measure(sub, truth)
            for k in study.rp.CUTOFFS:
                row[f"hits@{k}"] = matched.matched_case.head(k).count()
        rows.append(row)
    return pd.DataFrame(rows)


def full_run(period, cfg, snap, prepared, root=OUT):
    from meridian.ranking import SUBMISSION_COLUMNS
    if period not in {"VALIDATION", "TEST"}:
        raise ValueError(period)
    grid = {}
    variants, activity = infer(cfg, snap, prepared, grid)
    previous = (ROOT / "results/graph/v2.2/submission_14_VALIDATION.csv" if period == "VALIDATION"
                else ROOT / "output/v2.2/submission_TEST.csv")
    pd.testing.assert_frame_equal(variants["v2.2"][SUBMISSION_COLUMNS],
                                  pd.read_csv(previous), check_exact=True)
    dest = root / period.lower()
    dest.mkdir(parents=True, exist_ok=True)
    changes = differences(variants)
    files = {"turnover.csv": changes, "activity.csv": activity}
    for name in ("conditional", "recurring"):
        files[name + ".csv"] = variants[name][["original_rank", *SUBMISSION_COLUMNS]]
    review = activity[["original_rank", "final_tag", "conditional_rank", "unlimited_age_rank",
                       "recurring_rank", "all_ages", *recurring.RULES, "contracts"]].copy()
    review["change"] = "outside"
    old = review.conditional_rank.le(100)
    new = review.recurring_rank.le(100)
    review.loc[~old & new, "change"] = "entered"
    review.loc[old & ~new, "change"] = "left"
    review.loc[old & new, "change"] = "retained"
    review = review[(old != new) | (new != review.unlimited_age_rank.le(100))].copy()
    files["cutoff_review.csv"] = review
    label_hash = truth = None
    if period == "VALIDATION":
        from meridian.scorer import load_labels
        key = ROOT / "Full Dataset/validation_student_safe.csv"
        truth = load_labels(key)
        if not (truth.split.str.upper().eq(period) & truth.emergence_date.between(*cfg["window"])).all():
            raise ValueError("Unexpected label period")
        label_hash = file_digest(key)
        metrics, ranks = study.compare(variants, truth, period, "full_dataset")
        review["matched_case"] = review.recurring_rank.map({rank: k for k, rank in ranks.recurring.items()})
        visible = set(snap.view.third_parties.record_id)
        groups = [set(m.split("|")) for m in variants["recurring"].member_record_ids]
        audit = truth.set_index("case_id")[["typology_tags", "members"]].copy()
        audit["total"] = audit.members.map(len)
        audit["visible"] = audit.members.map(lambda group: len(group & visible))
        audit["best_iou"] = audit.members.map(lambda t: max(len(g & t) / len(g | t) for g in groups))
        files["matched_ranks.csv"] = audit.drop(columns="members").join(ranks).reset_index()
        files["metrics.csv"] = metrics
        log(metrics[["variant", "hits@10", "hits@25", "hits@50", "hits@100", "found", "AP"]].to_string(index=False))
    files["sensitivity.csv"] = sensitivity(grid, variants["conditional"], truth)
    log(changes[changes.variant.eq("recurring")].to_string(index=False))
    for name, frame in files.items():
        save_csv(frame, dest / name)
    save_json(dict(period=period, snapshot=cfg["snapshot"], release_file=file_digest(previous),
                   evaluation_label_hash=label_hash, inputs=snap.view.input_hashes,
                   code={Path(p).name: file_digest(Path(p)) for p in
                         (__file__, recurring.__file__, study.__file__, study.er.__file__)},
                   outputs={name: file_digest(dest / name) for name in files}), dest / "manifest.json")


def starter(base, build=study.build, root=OUT):
    from meridian.data import load_bundle
    from meridian.scorer import PERIODS, case_periods, load_labels
    b = load_bundle(ROOT / "student_bundle")
    labels = load_labels(ROOT / "student_bundle/labelled_cases_TRAINING_SET.csv")
    splits = case_periods(labels, b.third_parties)
    rows = []
    for p in PERIODS:
        variants, _ = infer(*build(b, options(base, "starter", p), p))
        truth = labels[labels.case_id.isin(splits.loc[splits.period.eq(p), "case_id"])]
        rows.append(study.compare(variants, truth, p, "starter")[0])
    root.mkdir(parents=True, exist_ok=True)
    save_csv(pd.concat(rows, ignore_index=True), root / "starter.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("validate", "test", "all"), default="validate")
    stage = parser.parse_args().stage
    base, _ = load_method()
    from meridian.data import load_bundle
    if stage != "test":
        starter(base)
    bundle = load_bundle(ROOT / "Full Dataset")
    for p in {"validate": ["VALIDATION"], "test": ["TEST"], "all": ["VALIDATION", "TEST"]}[stage]:
        full_run(p, *study.build(bundle, options(base, "full_dataset", p), p))


if __name__ == "__main__":
    main()
