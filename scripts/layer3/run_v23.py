"""Export the selected v2.3 ranking and verify it against both recorded studies."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

import recurring_evidence as recurring
import run_period as rp
import run_rank_study as ranking
import run_top100 as activity
import run_v22 as previous
from run_feedback import ROOT, load_method, log
from run_v22 import read, require

VERSION = "v2.3"
BASE = "ec797a70b8c0f86579acf0899241c2d4db45af76"
OUTPUT = ROOT / "output" / VERSION
RESULTS = ROOT / "results/graph" / VERSION
SETTINGS = dict(open_ranking="open_120", conditional_prefix=10, variant="recurring",
                months=3, strength=.5, prior_months=12)


def rebuild(base):
    from meridian.data import load_bundle

    ranking.starter(base, ranking.build)
    activity.starter(base)
    bundle = load_bundle(ROOT / "Full Dataset")
    for period in ("VALIDATION", "TEST"):
        cfg = rp.options(base, "full_dataset", period)
        inputs = ranking.build(bundle, cfg, period)
        ranking.full_run(period, *inputs)
        activity.full_run(period, *inputs)
        del inputs


def check_files(folder, hashes):
    for name, expected in hashes.items():
        require(rp.file_digest(folder / name) == expected, f"Hash mismatch at {folder / name}")


def replay(period, source, run):
    """Recompute scores from the open ranking and the contract evidence."""
    from meridian.ranking import SUBMISSION_COLUMNS

    first = ranking.OUT / period.lower()
    second = activity.OUT / period.lower()
    m = read(first / "manifest.json")
    n = read(second / "manifest.json")
    require(m["graph"] == run["graph"] and n["inputs"] == run["input_hashes"], "Graph inputs changed")
    require(n["period"] == period and n["snapshot"] == run["configuration"]["snapshot"], "Wrong period")
    require(m["evaluation_label_hash"] == n["evaluation_label_hash"] == run["evaluation_label_hash"],
            "Unexpected label provenance")
    require(m["release_file"] == n["release_file"] == rp.file_digest(source), "Wrong v2.2 queue")
    check_files(first, m["outputs"])
    check_files(second, n["outputs"])
    check_files(Path(__file__).parent, n["code"])
    require(m["runner"] == n["code"]["run_rank_study.py"] and
            m["scorer"] == n["code"]["evidence_ranking.py"], "Study methods differ")
    base = pd.read_csv(source)
    base["original_rank"] = base.case_rank
    opened = pd.read_csv(first / (SETTINGS["open_ranking"] + ".csv"))
    evidence = pd.read_csv(second / "activity.csv", keep_default_na=False)
    prior = run["configuration"]["ranking"]["prior"]
    reranked = recurring.reorder(base, opened, evidence, prior, months=SETTINGS["months"],
                                 strength=SETTINGS["strength"])
    selected = pd.read_csv(second / (SETTINGS["variant"] + ".csv"))
    require(reranked.original_rank.tolist() == selected.original_rank.tolist(), "Ranking replay differs")
    pd.testing.assert_series_equal(reranked.score, selected.score, rtol=1e-9, atol=1e-12)
    fixed = ["member_record_ids", "typology_tags", "reason_codes"]
    restored = selected.sort_values("original_rank").reset_index(drop=True)
    pd.testing.assert_frame_equal(restored[fixed], base[fixed])
    require(selected.case_rank.tolist() == list(range(1, len(base) + 1)), "Rank gap")
    require(selected.score.between(0, 1).all() and selected.score.is_monotonic_decreasing,
            "Invalid review scores")
    return selected[SUBMISSION_COLUMNS], n["code"]


def package(base, digest, output, results):
    from meridian.scorer import load_labels

    runs = previous.verified_inputs(base, digest)
    parent = previous.OUTPUT / "run_manifest.json"
    prior = read(parent)
    check_files(previous.OUTPUT, {k: v["sha256"] for k, v in prior["files"].items()})
    submission = "submission_TEST.csv"
    policy = "policy_findings_TEST.csv"
    validation_file = "submission_14_VALIDATION.csv"
    old_val = previous.RESULTS / validation_file
    old_test = previous.OUTPUT / submission
    val, code = replay("VALIDATION", old_val, runs["VALIDATION"])
    test, test_code = replay("TEST", old_test, runs["TEST"])
    require(code == test_code, "Validation and TEST used different rankers")

    truth = load_labels(ROOT / "Full Dataset/validation_student_safe.csv")
    recorded = pd.read_csv(activity.OUT / "validation/metrics.csv").set_index("variant")
    scores = []
    for version, key, frame in ((previous.VERSION, previous.VERSION, pd.read_csv(old_val)),
                                (VERSION, SETTINGS["variant"], val)):
        values, matches, _ = rp.measure(frame, truth)
        row = {f"hits@{k}": int(matches.matched_case.head(k).count()) for k in rp.CUTOFFS}
        row.update({k: values[k] for k in ("found", "n_planted", "AP", "mean_iou",
                                           "member_recall", "exact_recovery", "tag_exact")})
        for metric, value in row.items():
            require(abs(value - recorded.at[key, metric]) < 1e-8, f"Validation mismatch on {metric}")
        scores.append(dict(version=version, **row))

    old = pd.read_csv(old_test)
    stability = []
    for k in rp.CUTOFFS:
        a, b = old.head(k), test.head(k)
        stability.append(dict(k=k, common_groups=len(set(a.member_record_ids) & set(b.member_record_ids)),
                              same_member_order=a.member_record_ids.equals(b.member_record_ids),
                              same_five_columns=a.equals(b)))
    output.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    (output / policy).write_bytes((previous.OUTPUT / policy).read_bytes())
    for frame, dest in ((test, output / submission), (val, results / validation_file)):
        frame.to_csv(dest, index=False, lineterminator="\n")
        pd.testing.assert_frame_equal(frame, pd.read_csv(dest), check_exact=True)
    rp.save_csv(pd.DataFrame(scores), results / "validation_compare.csv")
    rp.save_csv(pd.DataFrame(stability), results / "test_stability.csv")
    evidence = [parent, old_val, activity.OUT / "starter.csv", ranking.OUT / "starter.csv",
                ranking.OUT / "starter_ranks.csv"]
    evidence.extend(root / period / "manifest.json" for root in (ranking.OUT, activity.OUT)
                    for period in ("validation", "test"))
    rp.save_json(dict(version=VERSION, base_commit=BASE, base_release=previous.VERSION,
                      ranking=SETTINGS, v21_modules=digest,
                      code={**code, "run_v23.py": rp.file_digest(Path(__file__))},
                      input_hashes=runs["TEST"]["input_hashes"], test_graph=runs["TEST"]["graph"],
                      configuration=runs["TEST"]["configuration"],
                      validation_used_for_development=True, test_labels_used=False,
                      test_candidate_composition_inspected=True,
                      validation_labels_sha256=runs["VALIDATION"]["evaluation_label_hash"],
                      local_scorer=prior["local_scorer"],
                      evidence={p.relative_to(ROOT).as_posix(): rp.file_digest(p) for p in evidence},
                      files={name: dict(rows=len(pd.read_csv(output / name)), sha256=rp.file_digest(output / name))
                             for name in (submission, policy)}), output / "run_manifest.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rebuild", action="store_true", help="Recompute both studies from the graph before export")
    mode.add_argument("--check", action="store_true", help="Verify a temporary export against the checked-in release")
    args = parser.parse_args()
    base, digest = load_method()
    if args.rebuild:
        rebuild(base)
    if args.check:
        with TemporaryDirectory() as work:
            out, results = Path(work) / "output", Path(work) / "results"
            package(base, digest, out, results)
            for source, archive in ((out, OUTPUT), (results, RESULTS)):
                for path in source.iterdir():
                    require(path.read_bytes() == (archive / path.name).read_bytes(), f"Mismatch on {path.name}")
        log("Verified v2.3 deliverables and evaluation files")
    else:
        package(base, digest, OUTPUT, RESULTS)
        log(f"Exported {VERSION} to {OUTPUT}")


if __name__ == "__main__":
    main()
