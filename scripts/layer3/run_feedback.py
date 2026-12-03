"""Reproduce the v2.1 feedback revision using the method cells in the notebook.

No notebook outputs or historical result files are overwritten. Only v2.1 outputs
are written. Detection runs once per snapshot; label-free candidate caches support
same-environment ablations. Validation chooses the configuration before TEST runs.
Experiment metrics are always saved; per-experiment case exports are opt-in.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import pickle
import platform
import sys
import tempfile
import time
import types
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/graph/v2.1"
DELIVERABLE = ROOT / "output/v2.1"
SCENARIOS = {
    "baseline": (False, False, False),
    "legacy_role": ("legacy", False, False),
    "observed_role": ("observed_role", False, False),
    "weak_cleanup": ("observed_role", True, False),
    "redundant_cleanup": ("observed_role", True, True),
}


def log(message):
    print(f"[{datetime.now(timezone.utc).isoformat(timespec='seconds')}] {message}", flush=True)


def load_method():
    notebook = json.loads((ROOT / "layer3_graph_detection.ipynb").read_text(encoding="utf8"))
    sources = ["".join(c["source"]) for c in notebook["cells"]]
    for name in ["meridian", "meridian.detectors"]:
        mod = types.ModuleType(name)
        mod.__path__, mod.__package__ = [], name
        sys.modules[name] = mod
    sys.modules["meridian"].detectors = sys.modules["meridian.detectors"]
    for source in sources:
        if not source.startswith("%%module "):
            continue
        header, body = source.split("\n", 1)
        name, *flags = header.removeprefix("%%module ").split()
        parent, _, child = name.rpartition(".")
        mod = sys.modules.get(name) if "package" in flags else None
        mod = mod or types.ModuleType(name)
        mod.__package__ = name if "package" in flags else parent
        if "package" in flags:
            mod.__path__ = []
        sys.modules[name] = mod
        if parent:
            setattr(sys.modules[parent], child, mod)
        exec(compile(body, f"<notebook:{name}>", "exec"), mod.__dict__)
    settings = next(s for s in sources if s.startswith("CONFIG_YAML ="))
    config = yaml.safe_load(settings.split("r'''", 1)[1].split("'''", 1)[0])
    module_sources = "\n".join(s for s in sources if s.startswith("%%module "))
    digest = hashlib.sha256(module_sources.encode()).hexdigest()
    return config, digest


def config_for(base, scenario, period, dataset="full_dataset"):
    from meridian.scorer import PERIODS
    cfg = copy.deepcopy(base)
    cfg["bundle"] = "student_bundle" if dataset == "starter" else "Full Dataset"
    # Full-data labels are loaded only by the validation harness, never by pipeline.
    cfg["labels"] = base["labels"] if dataset == "starter" else None
    lo, hi = PERIODS[period]
    cfg["snapshot"], cfg["window"] = hi, [lo, hi] if lo else None
    mode, weak, subsets = SCENARIOS[scenario]
    cfg["params"]["approval"]["role_dates"] = mode
    cfg["ranking"]["weak_only_detectors"] = ["approver_hub", "portfolio_spikes"] if weak else []
    cfg["ranking"]["drop_redundant_subsets"] = subsets
    return cfg


def input_fingerprint(input_hashes):
    return hashlib.sha256(json.dumps(input_hashes, sort_keys=True).encode()).hexdigest()


def validate_selection(selection, base, digest, input_hashes, label_hash):
    """Do not generate TEST with settings or inputs that were not validated."""
    if selection.get("code_sha256") != digest:
        raise RuntimeError("Method changed after validation; rerun validate before TEST")
    chosen = selection.get("scenario")
    if chosen not in SCENARIOS or selection.get("config") != config_for(base, chosen, "VALIDATION"):
        raise RuntimeError("Configuration changed after validation; rerun validate before TEST")
    if selection.get("validation_inputs_sha256") != input_fingerprint(input_hashes):
        raise RuntimeError("Input data changed or validation provenance is missing; rerun validate before TEST")
    if selection.get("validation_labels_sha256") != label_hash:
        raise RuntimeError("Validation labels changed or provenance is missing; rerun validate before TEST")


def candidate_pack(bundle, dataset, period, base, digest, cache_dir):
    from meridian.context import Context
    from meridian.data import as_of
    from meridian.detectors import run_detectors
    from meridian.detectors.approval import detect
    from meridian.checks import run_checks
    cfg = config_for(base, "baseline", period, dataset)
    key = hashlib.sha256(json.dumps({"code": digest, "inputs": bundle.input_hashes,
                                    "snapshot": cfg["snapshot"], "cfg": cfg}, sort_keys=True).encode()).hexdigest()
    path = cache_dir / f"{dataset}_{period}_{key[:16]}.pickle"
    # Checks remain part of every run, including runs using a candidate cache.
    checks = run_checks(bundle)
    check_dir = OUT / "checks"
    check_dir.mkdir(parents=True, exist_ok=True)
    checks.to_csv(check_dir / f"{dataset}_{period}.csv", index=False)
    if path.exists():
        log(f"{dataset} {period}: reuse locally generated candidate cache {key[:16]}")
        # Caches are created by this script in the local task directory, never downloaded.
        with path.open("rb") as f:
            return pickle.load(f)
    log(f"{dataset} {period}: building graph as of {cfg['snapshot']}")
    started = time.time()
    view = as_of(bundle, cfg["snapshot"])
    graph_cfg = cfg.get("graph", {})
    ctx = Context.for_detection(view, cfg, graph_cfg.get("drop_relations", ()), graph_cfg.get("drop_activity", False))
    log(f"{dataset} {period}: graph ready; generating candidates")
    cands = run_detectors(ctx, cfg.get("detectors", "all"), cfg.get("exclude_detectors", ()))
    grouped = {"baseline": cands}
    others = [c for c in cands if c.detector != "sponsor_approver_pair"]
    for mode, name in [("legacy", "legacy_role"), ("observed_role", "observed_role")]:
        ctx.cfg["params"]["approval"]["role_dates"] = mode
        grouped[name] = others + (detect(ctx) if any(c.detector == "sponsor_approver_pair" for c in cands) else [])
    pack = {"candidates": grouped, "vendors": ctx.vendors, "entity_of": ctx.entity_of,
            "graph_summary": ctx.graph.summary(), "input_hashes": bundle.input_hashes,
            "cache_key": key, "seconds": time.time()-started}
    with path.open("wb") as f:
        pickle.dump(pack, f, protocol=pickle.HIGHEST_PROTOCOL)
    log(f"{dataset} {period}: {len(cands)} candidates, {pack['seconds']:.1f}s")
    return pack


def run_pack(pack, cfg, scenario):
    from meridian.run import assemble_and_rank
    source = scenario if scenario in ("baseline", "legacy_role") else "observed_role"
    cands = copy.deepcopy(pack["candidates"][source])
    ctx = types.SimpleNamespace(vendors=pack["vendors"], entity_of=pack["entity_of"])
    sub, cases = assemble_and_rank(cands, cfg, ctx)
    return sub, cases, cands, ctx


def measure(sub, truth):
    from meridian.scorer import prepare_submission, score
    res = score(prepare_submission(sub), truth)
    matched = res.pop("_matches")
    flat = {k: v for k, v in res.items() if not isinstance(v, dict)}
    flat["found"] = int(matched.matched_case.notna().sum())
    return flat, matched, res


def save_run(dataset, period, scenario, sub, ctx):
    dest = OUT / "experiments" / dataset / period / scenario
    dest.mkdir(parents=True, exist_ok=True)
    sub.to_csv(dest / "cases.csv", index=False)
    sub.dropped.to_csv(dest / "dropped.csv", index=False)
    if ctx.policy_sub is not None:
        ctx.policy_sub.to_csv(dest / "policy.csv", index=False)


def export_diagnostics(pack, cfg, scenario, truth, sub, cases, cands, ctx, dest):
    from meridian.scorer import overlap
    dest.mkdir(parents=True, exist_ok=True)
    metrics, matched, res = measure(sub, truth)
    by_id = matched.dropna(subset=["matched_case"]).set_index("matched_case")
    sets = {"candidate": [c.members for c in cands], "assembled": [c.members for c in ctx.all_cases],
            "in_window": [c.members for c in cases],
            "submitted": [frozenset(x.split("|")) for x in sub.member_record_ids]}
    observed = set(pack["vendors"].record_id)
    rows = []
    for t in truth.itertuples():
        best = {stage: max((overlap(t.members, members, "iou") for members in groups), default=0)
                for stage, groups in sets.items()}
        hit = t.case_id in by_id.index
        where = "matched" if hit else ("one_to_one_competition" if best["submitted"] >= .5 else
                "ranking_filter" if best["in_window"] >= .5 else
                "window_filter" if best["assembled"] >= .5 else
                "assembly_boundary" if best["candidate"] >= .5 else
                "partial_candidate" if best["candidate"] > 0 else "no_candidate")
        rows.append({"case_id": t.case_id, "tags": t.typology_tags,
                     "difficulty_tier": getattr(t, "difficulty_tier", ""),
                     "full_members": len(t.members), "observable_members": len(t.members & observed),
                     "unobservable_members": len(t.members-observed),
                     "observable_iou_ceiling": len(t.members & observed)/len(t.members),
                     "rank": by_id.at[t.case_id, "case_rank"] if hit else None, "stage": where,
                     **{f"best_iou_{stage}": value for stage, value in best.items()}})
    pd.DataFrame(rows).to_csv(dest / "validation_case_diagnostics.csv", index=False)
    pd.DataFrame([{"tag": tag, "cases": sum(tag in tags for tags in truth.tags), "recall": recall}
                  for tag, recall in res["recall_by_tag"].items()]).to_csv(dest / "validation_recall_by_tag.csv", index=False)
    pd.DataFrame([{"tier": tier, "recall": recall} for tier, recall in res.get("recall_by_difficulty", {}).items()]).to_csv(dest / "validation_recall_by_difficulty.csv", index=False)
    pair_rows = []
    for c in cands:
        if c.detector == "sponsor_approver_pair":
            e = c.evidence
            pair_rows.append({"sponsor": e["sponsor"], "approver": e["approver"],
                              "member_record_ids": "|".join(sorted(c.members)), **e.get("date_audit", {})})
    pd.DataFrame(pair_rows).to_csv(dest / "pair_date_audit.csv", index=False)
    sub.dropped.to_csv(dest / "dropped.csv", index=False)
    matched.to_csv(dest / "validation_matches.csv", index=False)


def json_default(obj):
    if isinstance(obj, (np.integer, np.floating, np.bool_)):
        return obj.item()
    return str(obj)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["all", "validate", "test"], default="all")
    parser.add_argument("--cache-dir", type=Path, default=Path(tempfile.gettempdir()) / "gsk-v21-feedback-cache")
    parser.add_argument("--export-experiments", action="store_true",
                        help="Also save per-scenario cases, exclusions and policy files for detailed debugging")
    args = parser.parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    base, digest = load_method()
    from meridian.data import load_bundle
    from meridian.scorer import load_labels, case_periods, evaluation_truth, PERIODS
    from meridian.ranking import SUBMISSION_COLUMNS
    warnings.filterwarnings("once", message="Parquet engine unavailable.*", category=RuntimeWarning)
    started = time.time()
    selection_path = OUT / "selection.json"
    if args.stage in ("all", "validate"):
        summaries = []
        match_ids = {}
        starter_submissions = {}
        for dataset, folder in [("starter", "student_bundle"), ("full_dataset", "Full Dataset")]:
            log(f"Loading {dataset}")
            bundle = load_bundle(ROOT / folder)
            label_path = ROOT / folder / ("labelled_cases_TRAINING_SET.csv" if dataset == "starter" else "validation_student_safe.csv")
            labels = load_labels(label_path)
            periods = case_periods(labels, bundle.third_parties).set_index("case_id")
            for period in (list(PERIODS) if dataset == "starter" else ["VALIDATION"]):
                truth = evaluation_truth(labels, list(periods.index[periods.period == period]))
                pack = candidate_pack(bundle, dataset, period, base, digest, args.cache_dir)
                for scenario in SCENARIOS:
                    cfg = config_for(base, scenario, period, dataset)
                    sub, cases, cands, ctx = run_pack(pack, cfg, scenario)
                    metrics, matches, _ = measure(sub, truth)
                    match_ids[dataset, period, scenario] = set(matches.matched_case.dropna())
                    summaries.append({"dataset": dataset, "period": period, "scenario": scenario, **metrics})
                    if dataset == "starter":
                        starter_submissions[period, scenario] = sub[SUBMISSION_COLUMNS].copy()
                    if args.export_experiments:
                        save_run(dataset, period, scenario, sub, ctx)
                    log(f"{dataset} {period} {scenario}: AP={metrics['AP']:.6f}, found={metrics['found']}, cases={len(sub)}")
                pd.DataFrame(summaries).to_csv(OUT / "ablation_metrics_full_membership.csv", index=False)
        metrics = pd.DataFrame(summaries)
        eligible = []
        decisions = []
        for scenario in ["observed_role", "weak_cleanup", "redundant_cleanup"]:
            failures = []
            for (dataset, period), group in metrics.groupby(["dataset", "period"]):
                ref = group[group.scenario == "baseline"].iloc[0]
                row = group[group.scenario == scenario].iloc[0]
                for key in ["AP", "P@10", "P@25", "P@50", "tag_exact"]:
                    if row[key] + 1e-10 < ref[key]:
                        failures.append(f"{dataset}/{period}: {key} regressed")
                if not match_ids[dataset, period, "baseline"] <= match_ids[dataset, period, scenario]:
                    failures.append(f"{dataset}/{period}: lost a baseline matched case")
            decisions.append({"scenario": scenario, "eligible": not failures, "failures": failures})
            if not failures:
                eligible.append(scenario)
        if not eligible:
            raise RuntimeError(f"No revision passes regression gates: {decisions}")
        val = metrics[(metrics.dataset == "full_dataset") & (metrics.period == "VALIDATION")].set_index("scenario")
        chosen = sorted(eligible, key=lambda s: (-val.at[s, "AP"], val.at[s, "n_submitted"]))[0]
        selection = {"scenario": chosen, "code_sha256": digest, "selected_before_test": True,
                     "validation_inputs_sha256": input_fingerprint(bundle.input_hashes),
                     "validation_labels_sha256": hashlib.sha256(label_path.read_bytes()).hexdigest(),
                     "criterion": "No baseline AP/P@10/P@25/P@50/tag_exact or matched-case regression on starter periods and full validation; highest full-validation AP, then fewer candidates.",
                     "decisions": decisions, "config": config_for(base, chosen, "VALIDATION")}
        selection_path.write_text(json.dumps(selection, indent=2), encoding="utf8")
        log(f"Selected {chosen} using full-membership validation and starter regression gates; TEST not used")
        # The last pack is full-data validation, retained for diagnostics.
        cfg = selection["config"]
        sub, cases, cands, ctx = run_pack(pack, cfg, chosen)
        export_diagnostics(pack, cfg, chosen, truth, sub, cases, cands, ctx, OUT / "full_dataset")
        destination = OUT / "cases/full_dataset/all_cases"
        destination.mkdir(parents=True, exist_ok=True)
        sub[SUBMISSION_COLUMNS].to_csv(destination / "submission_14_VALIDATION.csv", index=False)
        sub.to_csv(OUT / "full_dataset/validation_cases.csv", index=False)
        primary, _, _ = measure(sub, truth)
        asof = evaluation_truth(labels, membership="as_of", third_parties=bundle.third_parties, cutoff=PERIODS["VALIDATION"][1])
        diagnostic, _, _ = measure(sub, asof)
        pd.DataFrame([{"scope": "full_membership_primary", **primary}, {"scope": "asof_supplemental", **diagnostic}]).to_csv(OUT / "full_dataset/validation_metrics.csv", index=False)
        # Compare with immutable archived lists using the exact same scorer and truth.
        comparisons = []
        for version in ["v1.1", "v1.2", "v2.0"]:
            old = pd.read_csv(ROOT / f"results/graph/{version}/cases/full_dataset/all_cases/submission_14_VALIDATION.csv")
            result, _, _ = measure(old, truth)
            comparisons.append({"version": version, "source": "archived", **result})
        comparisons.append({"version": "v2.1", "source": "feedback_revision", **primary})
        pd.DataFrame(comparisons).to_csv(OUT / "full_dataset/validation_compare.csv", index=False)
        for period in PERIODS:
            dest = OUT / "cases/starter"
            dest.mkdir(parents=True, exist_ok=True)
            starter_submissions[period, chosen].to_csv(dest / f"submission_{period}.csv", index=False)
        metrics[(metrics.dataset == "starter") & (metrics.scenario == chosen)].to_csv(OUT / "metrics_by_period.csv", index=False)
    if args.stage in ("all", "test"):
        selection = json.loads(selection_path.read_text(encoding="utf8"))
        bundle = load_bundle(ROOT / "Full Dataset")
        validate_selection(selection, base, digest, bundle.input_hashes,
                           hashlib.sha256((ROOT / "Full Dataset/validation_student_safe.csv").read_bytes()).hexdigest())
        chosen = selection["scenario"]
        pack = candidate_pack(bundle, "full_dataset", "TEST", base, digest, args.cache_dir)
        # TEST has no labels. Baseline comparison measures output stability only.
        outputs = {}
        for scenario in ["baseline", "observed_role", chosen]:
            if scenario in outputs:
                continue
            cfg = config_for(base, scenario, "TEST")
            sub, cases, cands, ctx = run_pack(pack, cfg, scenario)
            outputs[scenario] = sub
            if args.export_experiments:
                save_run("full_dataset", "TEST", scenario, sub, ctx)
            log(f"full_dataset TEST {scenario}: {len(sub)} cases, {len(sub.dropped)} excluded; no labels used")
        cfg = config_for(base, chosen, "TEST")
        sub, cases, cands, ctx = run_pack(pack, cfg, chosen)
        DELIVERABLE.mkdir(parents=True, exist_ok=True)
        sub[SUBMISSION_COLUMNS].to_csv(DELIVERABLE / "submission_TEST.csv", index=False, lineterminator="\n")
        ctx.policy_sub[SUBMISSION_COLUMNS].to_csv(DELIVERABLE / "policy_findings_TEST.csv", index=False, lineterminator="\n")
        sub.to_csv(OUT / "full_dataset/test_cases.csv", index=False)
        sub.dropped.to_csv(OUT / "full_dataset/dropped_TEST.csv", index=False)
        pair_rows = [{"sponsor": c.evidence["sponsor"], "approver": c.evidence["approver"], **c.evidence["date_audit"]}
                     for c in cands if c.detector == "sponsor_approver_pair"]
        pd.DataFrame(pair_rows).to_csv(OUT / "full_dataset/pair_date_audit_TEST.csv", index=False)
        stable = []
        references = {"same_environment_baseline": outputs["baseline"], "archived_v2.0": pd.read_csv(ROOT / "output/v2.0/submission_TEST.csv")}
        key = lambda s: [frozenset(x.split("|")) for x in s.member_record_ids]
        for label, ref in references.items():
            for k in [10,25,50,100,len(sub)]:
                a,b=key(ref.head(k)),key(sub.head(k))
                stable.append({"reference": label, "k": k, "same_member_sets": len(set(a)&set(b)), "same_order": a==b,
                               "reference_cases":len(ref),"new_cases":len(sub)})
        pd.DataFrame(stable).to_csv(OUT / "full_dataset/test_stability.csv", index=False)
        manifest = {"version": "v2.1-feedback", "utc_run_completed": datetime.now(timezone.utc).isoformat(),
                    "base_commit": "c5f6bb6", "original_role_dates_commit": "5bfba78", "selected_scenario": chosen,
                    "code_sha256": digest, "notebook_sha256": hashlib.sha256((ROOT/'layer3_graph_detection.ipynb').read_bytes()).hexdigest(),
                    "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    "requirements_sha256": hashlib.sha256((ROOT/'requirements.txt').read_bytes()).hexdigest(),
                    "python": platform.python_version(), "platform": platform.platform(),
                    "packages": {name: importlib.metadata.version(name) for name in ['pandas','numpy','scipy','scikit-learn','networkx','PyYAML','Unidecode']},
                    "input_hashes": bundle.input_hashes, "test_graph": pack["graph_summary"], "configuration": cfg,
                    "selection_sha256": hashlib.sha256(selection_path.read_bytes()).hexdigest(),
                    "validation_labels_sha256": selection["validation_labels_sha256"],
                    "local_scorer": {"matching": "greedy one-to-one", "measure": "IoU", "threshold":0.5, "membership":"full"},
                    "validation_used_for_development": True, "test_labels_used": False,
                    "files": {p.name:{"sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"rows":len(pd.read_csv(p))}
                              for p in [DELIVERABLE/'submission_TEST.csv',DELIVERABLE/'policy_findings_TEST.csv']}}
        (DELIVERABLE / "run_manifest.json").write_text(json.dumps(manifest,indent=2,default=json_default),encoding="utf8")
        log(f"Deliverables written to {DELIVERABLE}")
    log(f"Completed stage {args.stage} in {time.time()-started:.1f}s")


if __name__ == "__main__":
    main()
