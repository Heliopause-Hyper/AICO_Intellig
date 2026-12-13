"""Read-only coverage audit for the structure study. Python 3.9+, standard library only."""

import argparse
import hashlib
import json
import math
import sqlite3
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PAIR = ("SciPy:Powell", "SciPy:Nelder-Mead")
POOL = PAIR + ("SciPy:DE", "Optuna:TPE", "Optuna:CMA-ES", "Hyperopt:TPE",
               "Hyperopt:Random", "Nevergrad:NGOpt", "Nevergrad:PSO")
THMF = ("k1", "k2", "k3", "k4", "k5", "Bi")
METRICS = ("meantemp", "maxtemp", "efficiency", "totalheatflux", "tempuniformity")
TABLES = ("problem_instance", "optimizer_run", "run_summary", "iteration_event")


def finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def tables(root, bundle):
    """Use the manifest's choice of merged vs sharded tables, never both."""
    manifest = root / "results/manifests" / ("__".join(bundle.parts) + ".json")
    if manifest.is_file():
        paths = read(manifest)["canonical_paths"]
        return {t: [root / p for p in paths.get(t + ".jsonl", [])] for t in TABLES}
    base = root / bundle
    dirs = sorted(p for p in base.glob("shard_*") if p.is_dir()) or [base]
    return {t: [d / (t + ".jsonl") for d in dirs] for t in TABLES}


def rows(files, issues):
    for path in files:
        try:
            with path.open("rb") as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                        id_key = "instance_id" if path.name == "problem_instance.jsonl" else "run_id"
                        if not isinstance(row, dict) or not isinstance(row.get(id_key), str) or not row[id_key]:
                            raise ValueError
                    except (ValueError, UnicodeError):
                        issues["bad_row:" + path.name] += 1
                        continue
                    yield path.parent, row
        except OSError:
            issues["unreadable:" + path.name] += 1


def trajectory_index(root, dirs, issues):
    """Legacy runs may have paths only in the local history DB. Never create a DB."""
    index = {}
    for folder in dirs:
        db = folder / "optimization_history.db"
        if not db.is_file():
            continue
        try:
            con = sqlite3.connect(db.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
            try:
                for rid, raw in con.execute("SELECT run_id, trajectory_path FROM optimization_records"):
                    if raw:
                        index[rid] = root / raw
            finally:
                con.close()
        except sqlite3.Error:
            issues["unreadable_history_index"] += 1
    return index


def trajectory_path(folder, meta, run, index):
    rid = run["run_id"]
    parts = (meta.get("problem_type"), run.get("backend_lib"), run.get("optimizer_name"), rid)
    if all(isinstance(p, str) and p not in ("", ".", "..") and "/" not in p for p in parts):
        problem, lib, method, _ = parts
        p = folder / "runs" / problem / (lib + "_" + method) / rid / "trajectory.json"
        if p.is_file():
            return p
    return index.get(rid)


def inspect_io(path, meta, n, stats, seen, full_points):
    """Count observed fields only. Never impute an unrecorded physical input."""
    if not path or not path.is_file():
        stats["missing_trajectory"] += 1
        return False
    try:
        steps = read(path)
    except (OSError, ValueError):
        steps = None
    if not isinstance(steps, list) or not all(isinstance(s, dict) for s in steps):
        stats["bad_trajectory"] += 1
        return False
    if len(steps) != n:
        stats["length_mismatch"] += 1
        return False
    stats["aligned_length_runs"] += 1
    names = meta.get("variable_name_json")
    typed = meta.get("typed_config_json")
    metric = typed.get("primary_metric") if isinstance(typed, dict) else None
    thmf = meta.get("template_name") == "thmf"
    good = 0
    fingerprint = hashlib.sha256()
    for s in steps:
        stats["steps"] += 1
        params, result = s.get("params"), s.get("result")
        params = params if isinstance(params, dict) else {}
        result = result if isinstance(result, dict) else {}
        has_x = (isinstance(names, list) and names and len(names) == meta.get("decision_dim")
                 and all(isinstance(k, str) and finite(params.get(k)) for k in names)
                 and len(set(names)) == len(names))
        if has_x:
            stats["named_inputs"] += 1
            key = tuple(sorted((k, float(v)) for k, v in params.items() if finite(v)))
            if key in seen:
                stats["repeated_inputs_within_instance"] += 1
            seen.add(key)
            fingerprint.update(repr(key).encode())
        if thmf:
            for k in THMF:
                if finite(params.get(k)):
                    stats["input_" + k] += 1
        if s.get("solver_status") != "ok" or result.get("success") is False:
            stats["unverified_or_failed_steps"] += 1
            continue
        if thmf:
            for k in METRICS:
                if finite(result.get(k)):
                    stats["output_" + k] += 1
            if finite(result.get("meantemp")) and all(finite(params.get(k)) for k in THMF):
                stats["six_inputs_and_meantemp"] += 1
                point = tuple(float(params[k]) for k in THMF)
                if point in full_points:
                    stats["duplicate_six_input_points"] += 1
                full_points.add(point)
        if not any(finite(v) for k, v in result.items() if k not in {"time", "cpu", "duration"}):
            stats["no_numeric_output"] += 1
            continue
        stats["numeric_output"] += 1
        if has_x:
            if thmf and finite(result.get("meantemp")):
                stats["named_inputs_and_meantemp"] += 1
            if isinstance(metric, str) and metric:
                if not finite(result.get(metric)):
                    stats["missing_primary_metric"] += 1
                    continue
                stats["named_inputs_and_primary_metric"] += 1
            else:
                stats["unknown_primary_metric"] += 1
            good += 1
    if good and good == n:
        stats["all_steps_io_runs"] += 1
        return fingerprint.digest()
    return False


def task_signature(meta):
    """Detect obvious ID collisions, without treating equal partial metadata as proof."""
    typed = meta.get("typed_config_json")
    typed = typed if isinstance(typed, dict) else {}
    keys = ("variable_name_json", "var_lower_bound_json", "var_upper_bound_json",
            "objective_type", "constraint_name_json", "constraint_type_json",
            "constraint_threshold_json", "primary_metric", "targets", "family_version")
    fields = [meta.get(k, typed.get(k)) for k in keys]
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).digest()


def audit_bundle(root, bundle, files, args, cohorts, signatures):
    issues = Counter()
    report = {"path": str(bundle), "issues": issues, "families": {}}
    for table, paths in files.items():
        if not paths:
            issues["not_indexed:" + table] += 1
    if not files["run_summary"]:
        report["status"] = "no_run_summary"
        return report

    instances = {}
    ambiguous = set()
    for _, m in rows(files["problem_instance"], issues):
        iid = m.get("instance_id")
        if not isinstance(iid, str) or not iid:
            issues["invalid_instance_id"] += 1
            continue
        if iid in instances:
            issues["duplicate_instance_id"] += 1
            if instances[iid] != m:
                ambiguous.add(iid)
        instances[iid] = m
    runs, summaries, duplicate = {}, {}, set()
    for table, dest in (("optimizer_run", runs), ("run_summary", summaries)):
        for folder, r in rows(files[table], issues):
            rid = r.get("run_id")
            if not isinstance(rid, str) or not rid:
                issues["invalid_run_id"] += 1
                continue
            if rid in dest:
                duplicate.add(rid)
                issues["duplicate:" + table] += 1
            dest[rid] = (folder, r)

    issues["unmatched_run_ids"] = len(runs.keys() ^ summaries.keys())
    by_instance = defaultdict(list)
    for rid, (_, r) in runs.items():
        iid = r.get("instance_id")
        if not isinstance(iid, str) or iid not in instances:
            issues["missing_instance_metadata"] += 1
        else:
            by_instance[iid].append(rid)
    issues["conflicting_instance_metadata"] = len(ambiguous)
    report.update(instances=len(instances), optimizer_runs=len(runs), summaries=len(summaries))
    if not runs:
        report["status"] = "no_runs"
        return report

    selected = {}
    for iid, m in instances.items():
        family = str(m.get("template_name") or m.get("problem_type") or "unknown")
        if args.family and family not in args.family:
            continue
        stats = report["families"].setdefault(family, {
            "counts": Counter(), "budgets": Counter(), "algorithms": Counter(),
            "seeds": Counter(), "solver_status": Counter(), "termination": Counter(),
            "walltime_caps": Counter(), "io": Counter(), "tasks": defaultdict(Counter)})
        stats["counts"]["instances"] += 1
        for rid in by_instance[iid]:
            selected[rid] = stats
    # One pass over the event table. Detect holes even if the line count is correct.
    n_events, masks, ok = Counter(), Counter(), Counter()
    invalid = set()
    if selected:
        for _, e in rows(files["iteration_event"], issues):
            rid = e.get("run_id")
            if rid not in runs:
                issues["orphan_events"] += 1
                continue
            if rid not in selected:
                continue
            stats = selected[rid]
            status = str(e.get("solver_status") or "unknown")
            stats["solver_status"][status] += 1
            n_events[rid] += 1
            if status == "ok" and finite(e.get("loss_value")):
                ok[rid] += 1
            else:
                stats["counts"]["invalid_evaluations"] += 1
            if e.get("feasible_flag") is False:
                stats["counts"]["infeasible_evaluations"] += 1
            if e.get("cache_hit"):
                stats["counts"]["cache_hits"] += 1
            t = e.get("eval_index")
            if type(t) is not int or not 1 <= t <= 100000:
                invalid.add(rid)
            else:
                masks[rid] |= 1 << (t - 1)

    folders = {p.parent for paths in files.values() for p in paths}
    index = trajectory_index(root, folders, issues) if selected else {}
    full_points = set()
    for iid, ids in by_instance.items():
        if not ids or ids[0] not in selected:
            continue
        m = instances[iid]
        family = str(m.get("template_name") or m.get("problem_type") or "unknown")
        stats = selected[ids[0]]
        c = stats["counts"]
        signatures[family, iid].add(task_signature(m))
        task = m.get("typed_config_json")
        label = task.get("task_name") if isinstance(task, dict) else None
        task_counts = stats["tasks"][str(label or m.get("objective_type") or "unknown")]
        task_counts["instances"] += 1
        seen = set()
        fingerprints = defaultdict(set)
        # A complete block must use one common wall-time cap inside this bundle.
        blocks = defaultdict(dict)
        for rid in ids:
            folder, run = runs[rid]
            s = summaries.get(rid, (None, {}))[1]
            algo = str(run.get("backend_lib")) + ":" + str(run.get("optimizer_name"))
            seed, cap = run.get("seed"), run.get("assigned_budget_eval")
            wall = run.get("assigned_budget_walltime")
            stats["budgets"][str(cap)] += 1
            stats["walltime_caps"][str(wall)] += 1
            stats["algorithms"][algo] += 1
            stats["seeds"][str(seed)] += 1
            stats["termination"][str(run.get("termination_reason", "unknown"))] += 1
            c["runs"] += 1
            n = n_events[rid]
            if not ok[rid]:
                c["runs_without_valid_evaluation"] += 1
            if not n:
                c["no_events"] += 1
            if finite(cap) and n > cap:
                c["over_budget"] += 1
            if finite(cap) and n < cap:
                c["short_runs"] += 1
            aligned = (rid not in invalid and n > 0 and n <= 100000
                       and masks[rid] == (1 << n) - 1 and s.get("num_evals") == n)
            if not aligned:
                c["broken_event_sequence_or_count"] += 1
            linked = (rid not in duplicate and s.get("instance_id") == iid
                      and s.get("seed") == seed and s.get("backend_lib") == run.get("backend_lib")
                      and (s.get("method") or s.get("optimizer_name")) == run.get("optimizer_name"))
            if not linked:
                c["bad_run_link"] += 1
            if cap != args.budget or algo not in POOL or type(seed) is not int or seed not in args.seeds:
                continue
            c["target_runs"] += 1
            has_io = inspect_io(trajectory_path(folder, m, run, index), m, n, stats["io"], seen, full_points)
            if iid in ambiguous or m.get("status") == "invalid_generation" or not finite(wall):
                c["ambiguous_or_missing_protocol"] += 1
                continue
            block = blocks[wall]
            key = (algo, seed)
            if key in block:
                c["duplicate_protocol_cells"] += 1
                block[key] = 0
                continue
            # Do not select on successful optimization or future feasibility.
            if has_io and n == cap and aligned and linked:
                fingerprints[wall, algo, has_io].add(seed)
            block[key] = (1 + int(n == cap) + int(n == cap and bool(has_io))
                          if aligned and linked and n <= cap else 0)
        for (_, algo, _), seeds in fingerprints.items():
            if len(seeds) > 1:
                stats["io"]["identical_input_sequences:" + algo] += 1
        for name, pool in (("pair", PAIR), ("pool9", POOL)):
            level = max((min(b.get((a, seed), 0) for a in pool for seed in args.seeds)
                         for b in blocks.values()), default=0)
            for j, suffix in enumerate(("linked", "exact", "exact_io"), 1):
                if level >= j:
                    field = name + "_" + suffix
                    c[field] += 1
                    task_counts[field] += 1
                    cohorts[family][field].add(iid)
        cohorts[family]["with_runs"].add(iid)
    if "thmf" in report["families"]:
        report["families"]["thmf"]["io"]["distinct_six_input_points"] = len(full_points)
    report["status"] = "checked"
    return report


def sources(root, args):
    directory = root / "results/curated_datasets/universes/training"
    path_list = directory / "experiment_paths.txt"
    paths = [Path(p.strip()) for p in path_list.read_text().splitlines() if p.strip()]
    excluded = read(root / "training/experiment_quality_exclusions.json")
    meta = read(directory / "summary.json")
    info = {"training_generated_at": meta.get("generated_at"),
            "training_paths_sha256": hashlib.sha256(path_list.read_bytes()).hexdigest(),
            "excluded": {}}
    groups = {"training": [] if args.extra_only else paths, "supplement": []}
    for raw in args.extra:
        p = (root / raw).resolve().relative_to(root.resolve())
        if len(p.parts) < 2 or p.parts[0] != "results":
            raise ValueError("--extra must name a specific experiment under results/")
        if p in paths or any(parent in paths for parent in p.parents):
            raise ValueError(f"{p} is already inside training")
        if p not in groups["supplement"]:
            groups["supplement"].append(p)
    sources_list = []
    for group, bundles in groups.items():
        used = set()
        for p in bundles:
            if p in used:
                continue
            used.add(p)
            reason = next((excluded[str(k)] for k in (p, *p.parents) if str(k) in excluded), None)
            if reason:
                info["excluded"][str(p)] = reason
                continue
            sources_list.append((group, p))
    return info, sources_list


def audit(root, args):
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root,
                                         stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    result = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "git_head": commit,
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "budget": args.budget, "seeds": args.seeds, "pool": POOL, "family_filter": args.family,
              "bundles": [], "distinct_instances": {}, "overlap": {}}
    sets = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))
    signatures = defaultdict(set)
    result["index"], source_list = sources(root, args)
    for group, bundle in source_list:
        print(f"[{group}] {bundle}", file=sys.stderr, flush=True)
        report = audit_bundle(root, bundle, tables(root, bundle), args, sets[group], signatures)
        report["group"] = group
        result["bundles"].append(report)
    for group, families in sets.items():
        result["distinct_instances"][group] = {
            f: {k: len(ids) for k, ids in counts.items()} for f, counts in families.items()}
    for family in sets["training"].keys() & sets["supplement"].keys():
        result["overlap"][family] = len(sets["training"][family]["with_runs"]
                                        & sets["supplement"][family]["with_runs"])
    result["conflicting_task_ids"] = Counter(f for (f, _), values in signatures.items()
                                             if len(values) > 1)
    return result


def markdown(result):
    lines = ["# 优化问题结构研究 · 数据审计", "",
             f"评价预算 {result['budget']}，种子 {result['seeds']}。训练清单生成于 "
             f"{result.get('index', {}).get('training_generated_at')}。",
             "补充批次单列。每个范围按家族和实例编号去重，不跨实验补齐算法或种子。",
             "配对指 Powell 和 Nelder–Mead。齐全允许提前停止，足额要求每次实际评价数等于预算。",
             "输入输出列要求足额、每步成功且有具名输入和数值输出。已知主指标时还要求该指标有效。",
             "", "|范围|家族|有运行|配对齐全|配对足额|配对输入输出|九算法齐全|九算法足额|九算法输入输出|",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for group, families in result["distinct_instances"].items():
        for f, c in sorted(families.items()):
            cols = ("with_runs", "pair_linked", "pair_exact", "pair_exact_io",
                    "pool9_linked", "pool9_exact", "pool9_exact_io")
            lines.append(f"|{group}|{f}|" + "|".join(str(c.get(k, 0)) for k in cols) + "|")
    lines.extend(["", "## THMF 物理输入输出", "",
                  "按批次统计目标预算、算法池及种子下能对齐长度的轨迹步数，含重复点。",
                  "", "|批次|总步数|具名决策变量和平均温度|显式六参数和平均温度|实例内重复输入|缺失轨迹数|",
                  "|---|---:|---:|---:|---:|---:|"])
    for b in result["bundles"]:
        if "thmf" in b.get("families", {}):
            io = b["families"]["thmf"]["io"]
            cols = ("steps", "named_inputs_and_meantemp", "six_inputs_and_meantemp",
                    "repeated_inputs_within_instance", "missing_trajectory")
            lines.append(f"|{b['path']}|" + "|".join(str(io[k]) for k in cols) + "|")
    lines.extend(["", "## 批次对照", "",
                  "下表统计每批次全部预算。算法、种子和墙钟上限的分布详见 audit.json。",
                  "", "|批次|家族|实例记录|运行|预算分布|超预算|事件异常|无有效评价|",
                  "|---|---|---:|---:|---|---:|---:|---:|"])
    for b in result["bundles"]:
        for f, stats in sorted(b.get("families", {}).items()):
            c = stats["counts"]
            lines.append(f"|{b['path']}|{f}|{c['instances']}|{c['runs']}|{dict(stats['budgets'])}|"
                         f"{c['over_budget']}|{c['broken_event_sequence_or_count']}|"
                         f"{c['runs_without_valid_evaluation']}|")
    lines.extend(["", "## 数据范围与异常", "",
                  f"- 训练与补充批次重叠的实例编号数（分家族） {result['overlap']}",
                  f"- 跨批次同编号但任务字段不同（分家族） {dict(result['conflicting_task_ids'])}"])
    if not any(result["distinct_instances"].values()):
        lines.append("**未找到可关联的运行。请检查服务器数据路径和家族过滤条件。**")
    for b in result["bundles"]:
        issues = {k: v for k, v in b["issues"].items() if v}
        if b["status"] != "checked" or issues:
            lines.append(f"- {b['path']} · {b['status']} · {issues}")
    for p, reason in result.get("index", {}).get("excluded", {}).items():
        lines.append(f"- 排除 {p} · {reason}")
    lines.extend(["", "详见 audit.json 的分批次任务、预算、算法、种子、失败和字段覆盖计数。"
                  "覆盖不代表种子独立，也不代表批次可以直接合并。"])
    return "\n".join(lines) + "\n"


def main(argv=None, root=ROOT):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", action="append", default=[], help="template_name, e.g. thmf (repeatable)")
    parser.add_argument("--budget", type=int, default=30)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--extra", action="append", default=[], help="additional bundle under results/ (repeatable)")
    parser.add_argument("--extra-only", action="store_true", help="skip materialized training sources")
    parser.add_argument("--out", type=Path, help="new directory for the two reports")
    args = parser.parse_args(argv)
    if args.extra_only and not args.extra:
        parser.error("--extra-only requires --extra")
    if args.budget <= 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("expected positive budget and distinct seeds")
    out = args.out or root / "results/structure_study" / datetime.now().strftime("audit_%Y%m%d_%H%M%S")
    if out.exists():
        parser.error(f"refusing to overwrite {out}")
    try:
        data = audit(root, args)
        summary = markdown(data)
        out.mkdir(parents=True)
        (out / "audit.json").write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True)
                                        + "\n", encoding="utf-8")
        (out / "summary.md").write_text(summary, encoding="utf-8")
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(summary)
    print(f"Reports: {out}")
    return 0 if any(data["distinct_instances"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
