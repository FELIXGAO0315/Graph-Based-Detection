"""Build or verify the v2.2 release from the two recorded graph passes."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

import run_period as rp
import run_refinement as rr
from run_feedback import ROOT, load_method, log

VERSION = "v2.2"
OUTPUT = ROOT / "output" / VERSION
RESULTS = ROOT / "results/graph" / VERSION
BASE = "596313bc25987c8afd5bf92c89d92babc1386c4c"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rebuild(base, digest):
    from meridian.data import load_bundle

    starter = load_bundle(ROOT / "student_bundle")
    rp.evaluate_starter(starter, base)
    rr.run_starter(starter, base)
    full = load_bundle(ROOT / "Full Dataset")
    for period in ("VALIDATION", "TEST"):
        cfg = rp.options(base, "full_dataset", period)
        graph = rp.snapshot(full, cfg)
        rp.evaluate_full(graph, cfg, period, digest)
        rr.run_full(graph, cfg, period, digest)
        del graph


def verified_inputs(base, digest):
    from meridian.data import _file_hash

    folder = ROOT / "Full Dataset"
    labels = rp.file_digest(folder / "validation_student_safe.csv")
    runs = {}
    for period in ("VALIDATION", "TEST"):
        for archive in (rp.OUT, rr.OUT):
            dest = archive / period.lower()
            m = read(dest / "manifest.json")
            require(m["period"] == period and m["v21_modules"] == digest, "Wrong period or graph modules")
            require(m["configuration"] == rp.options(base, "full_dataset", period), "Configuration drift")
            require(m["evaluation_label_hash"] == (labels if period == "VALIDATION" else None),
                    "Unexpected label provenance")
            for name, expected in m["outputs"].items():
                require(rp.file_digest(dest / name) == expected, f"Output mismatch in {dest / name}")
            if archive == rp.OUT:
                first = m
            else:
                for field in ("input_hashes", "graph"):
                    require(m[field] == first[field], f"Graph passes disagree on {field}")
                for name, expected in m["code"].items():
                    require(rp.file_digest(Path(__file__).parent / name) == expected, f"Changed {name}")
                require(first["runner"] == m["code"]["run_period.py"] and
                        first["model"] == m["code"]["period_model.py"], "First pass changed")
                runs[period] = m
    require(runs["VALIDATION"]["input_hashes"] == runs["TEST"]["input_hashes"], "Different bundles")
    for filename, expected in runs["TEST"]["input_hashes"].items():
        require(_file_hash(folder / filename) == expected, f"Input mismatch in {filename}")
    return runs


def package(base, digest, output, results):
    from meridian.ranking import SUBMISSION_COLUMNS
    from meridian.scorer import load_labels

    runs = verified_inputs(base, digest)
    queues = {}
    for period in runs:
        src = rr.OUT / period.lower() / "ranked_cases.csv"
        q = pd.read_csv(src)[SUBMISSION_COLUMNS]
        require(q.case_rank.tolist() == list(range(1, len(q) + 1)), "Rank gap")
        require(q.score.is_monotonic_decreasing and q.notna().all().all(), "Invalid scores or missing data")
        groups = q.member_record_ids.map(lambda ids: frozenset(ids.split("|")))
        require(groups.is_unique and q.reason_codes.str.len().between(1, 300).all(), "Group or reason error")
        require(not q.typology_tags.str.contains("POLICY_VIOLATION").any(), "Policy finding in main queue")
        queues[period] = q

    truth = load_labels(ROOT / "Full Dataset/validation_student_safe.csv")
    reference = pd.read_csv(ROOT / "results/graph/v2.1/full_dataset/validation_cases.csv")
    rows = []
    for version, frame in (("v2.1", reference), (VERSION, queues["VALIDATION"])):
        metrics, matches, _ = rp.measure(frame, truth)
        hits = matches.loc[matches.matched_case.notna(), "case_rank"]
        rows.append({"version": version, **{f"hits@{k}": int(hits.le(k).sum()) for k in rp.CUTOFFS},
                     **{k: metrics[k] for k in ("found", "n_planted", "AP", "mean_iou", "member_recall",
                                                 "exact_recovery", "tag_exact")}})
    selected = pd.read_csv(rr.OUT / "validation/metrics.csv").set_index("variant").loc["joint"]
    for key in rows[-1].keys() - {"version"}:
        require(abs(rows[-1][key] - selected[key]) < 1e-8, f"Validation mismatch on {key}")
    previous = ROOT / "output/v2.1"
    old = pd.read_csv(previous / "submission_TEST.csv")
    new = queues["TEST"]
    stability = []
    for k in rp.CUTOFFS:
        a, b = old.head(k), new.head(k)
        stability.append(dict(k=k, common_groups=len(set(a.member_record_ids) & set(b.member_record_ids)),
                              same_member_order=a.member_record_ids.equals(b.member_record_ids),
                              same_five_columns=a.equals(b)))
    # The first pass verifies the policy queue is unchanged. Retain its exact
    # archived CSV, with the original LF encoding even on Windows.
    policy = "policy_findings_TEST.csv"
    data = (previous / policy).read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(data).hexdigest() == read(previous / "run_manifest.json")["files"][policy]["sha256"],
            "Archived policy file changed")
    output.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    (output / policy).write_bytes(data)
    new.to_csv(output / "submission_TEST.csv", index=False, lineterminator="\n")
    pd.testing.assert_frame_equal(new, pd.read_csv(output / "submission_TEST.csv"), check_exact=True)
    rp.save_csv(pd.DataFrame(rows), results / "validation_compare.csv")
    rp.save_csv(pd.DataFrame(stability), results / "test_stability.csv")
    queues["VALIDATION"].to_csv(results / "submission_14_VALIDATION.csv", index=False, lineterminator="\n")
    manifests = [f / p / "manifest.json" for f in (rp.OUT, rr.OUT) for p in ("validation", "test")]
    rp.save_json(dict(version=VERSION, base_commit=BASE, v21_modules=digest,
                      code={**runs["TEST"]["code"], "run_v22.py": rp.file_digest(Path(__file__))},
                      validation_used_for_development=True, test_labels_used=False,
                      test_candidate_composition_inspected=True,
                      validation_labels_sha256=runs["VALIDATION"]["evaluation_label_hash"],
                      local_scorer=dict(matching="greedy one-to-one", measure="IoU", threshold=.5, membership="full"),
                      input_hashes=runs["TEST"]["input_hashes"], test_graph=runs["TEST"]["graph"],
                      configuration=runs["TEST"]["configuration"],
                      evidence={p.relative_to(ROOT).as_posix(): rp.file_digest(p) for p in manifests},
                      files={name: dict(rows=len(pd.read_csv(output / name)), sha256=rp.file_digest(output / name))
                             for name in ("submission_TEST.csv", policy)}), output / "run_manifest.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rebuild", action="store_true", help="Recompute graphs and both passes before export")
    mode.add_argument("--check", action="store_true", help="Compare with a clean temporary export")
    args = parser.parse_args()
    base, digest = load_method()
    if args.rebuild:
        rebuild(base, digest)
    if args.check:
        with TemporaryDirectory() as work:
            out, evidence = Path(work) / "output", Path(work) / "results"
            package(base, digest, out, evidence)
            for source, archive in ((out, OUTPUT), (evidence, RESULTS)):
                for path in source.iterdir():
                    require(path.read_bytes() == (archive / path.name).read_bytes(), f"Mismatch on {path.name}")
        log("Verified v2.2 deliverables and evaluation files")
    else:
        package(base, digest, OUTPUT, RESULTS)
        log(f"Exported {VERSION} to {OUTPUT}")


if __name__ == "__main__":
    main()
