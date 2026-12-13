"""E1/E2: offline analysis of the Budget-30 supplement named in an audit report."""
import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean

if __package__:
    from . import audit_data as audit
else:
    import audit_data as audit

SEEDS = (0, 1, 2)
BUDGET = 30
POOL = audit.POOL
EPS = 1e-10


def trace(events, meta, run):
    """Carry the last feasible incumbent forward after an early stop."""
    low, high = meta.get("var_lower_bound_json"), meta.get("var_upper_bound_json")
    dim = meta.get("decision_dim")
    valid_box = (isinstance(low, list) and isinstance(high, list)
                 and len(low) == len(high) == dim and dim > 0
                 and all(audit.finite(x) and audit.finite(y) and x < y for x, y in zip(low, high)))
    best, best_at, scores, points = math.inf, None, [], []
    for i, e in enumerate(events, 1):
        loss = e.get("loss_value")
        if (e.get("solver_status") == "ok" and e.get("feasible_flag") is True
                and audit.finite(loss) and loss < best):
            best, best_at = loss, i
        scores.append(0.5 + math.atan(best) / math.pi if best_at else 1.0)
        x = e.get("x_json")
        if valid_box and isinstance(x, list) and len(x) == dim and all(map(audit.finite, x)):
            points.append(tuple((v-l)/(h-l) for v, l, h in zip(x, low, high)))
    n = len(events)
    result = dict(evals=n, short=int(n < BUDGET), no_feasible=int(best_at is None),
                  best_at=best_at, termination=str(run.get("termination_reason") or "unknown"),
                  **{f"loss_{k}": scores[min(k, n)-1] for k in (5, 10, 20, 30)})
    if len(points) != n:
        return result
    result["repeat_fraction"] = 1 - len(set(points)) / n
    if n > 1:
        deltas = [tuple(abs(x-y) for x, y in zip(a, b)) for a, b in zip(points, points[1:])]
        result["axis_fraction"] = mean(sum(v > EPS for v in d) == 1 for d in deltas)
        result["step_length"] = mean(math.sqrt(sum(v*v for v in d)) for d in deltas)
    return result


def read_bundle(root, bundle, issues, details=False):
    """Rebuild complete blocks within one bundle. Never splice partial repeats."""
    tables = audit.tables(root, bundle)
    lookup = {}
    for table, key in (("problem_instance", "instance_id"), ("optimizer_run", "run_id"),
                       ("run_summary", "run_id")):
        records = lookup[table] = {}
        for _, row in audit.rows(tables[table], issues):
            k = row[key]
            if k in records and (key == "run_id" or records[k] != row):
                issues["ambiguous_" + table] += 1
                records[k] = None
            else:
                records[k] = row
    events = defaultdict(list)
    for _, e in audit.rows(tables["iteration_event"], issues):
        events[e["run_id"]].append(e)
    blocks = defaultdict(dict)
    for rid, run in lookup["optimizer_run"].items():
        if not run:
            continue
        iid, seed = run.get("instance_id"), run.get("seed")
        algo = str(run.get("backend_lib")) + ":" + str(run.get("optimizer_name"))
        m = lookup["problem_instance"].get(iid)
        wall = run.get("assigned_budget_walltime")
        if (not m or m.get("status") == "invalid_generation" or not audit.finite(wall)
                or run.get("assigned_budget_eval") != BUDGET or algo not in POOL
                or type(seed) is not int or seed not in SEEDS):
            issues["outside_protocol_or_missing_meta"] += 1
            continue
        block = blocks[iid, wall]
        cell = (algo, seed)
        if cell in block:
            block[cell] = None
            issues["duplicate_cell"] += 1
            continue
        block[cell] = None
        s = lookup["run_summary"].get(rid)
        seq = events.get(rid, [])
        if (not s or s.get("instance_id") != iid or s.get("seed") != seed
                or s.get("backend_lib") != run["backend_lib"]
                or (s.get("method") or s.get("optimizer_name")) != run["optimizer_name"]
                or not 0 < len(seq) <= BUDGET or s.get("num_evals") != len(seq)
                or any(type(e.get("eval_index")) is not int for e in seq)):
            issues["broken_link_or_count"] += 1
            continue
        seq.sort(key=lambda e: e["eval_index"])
        if any(e["eval_index"] != t for t, e in enumerate(seq, 1)):
            issues["broken_sequence"] += 1
            continue
        block[cell] = trace(seq, m, run)
        if details:
            points = [e.get("x_json") for e in seq]
            best_at = block[cell]["best_at"]
            block[cell].update(run_id=rid, raw_best=seq[best_at-1]["loss_value"] if best_at else None)
            if all(isinstance(x, list) and x and len(x) == m.get("decision_dim")
                   and all(audit.finite(v) for v in x) for x in points):
                points = [tuple(map(float, x)) for x in points]
                block[cell]["input_hash"] = hashlib.sha256(repr(points).encode()).hexdigest()
                if len(points) >= 20:
                    block[cell]["hash_20"] = hashlib.sha256(repr(points[:20]).encode()).hexdigest()
    for (iid, wall), block in blocks.items():
        m = lookup["problem_instance"][iid]
        family = m.get("template_name") or m.get("problem_type") or "unknown"
        task = m.get("typed_config_json")
        task = task if isinstance(task, dict) else {}
        # Keep derived targets on identical boxes together even if their instance IDs differ.
        names = m.get("variable_name_json")
        lo, hi = m.get("var_lower_bound_json"), m.get("var_upper_bound_json")
        box = None
        if all(isinstance(v, list) for v in (names, lo, hi)) and len(names) == len(lo) == len(hi):
            if names and all(isinstance(k, str) for k in names) and all(map(audit.finite, lo + hi)):
                box = sorted(zip(names, map(float, lo), map(float, hi)))
        group = json.dumps([family, box or iid], sort_keys=True)
        fold = int(hashlib.sha256(group.encode()).hexdigest(), 16) % 5
        extra = dict(meta=m, bundle=bundle, box_id=hashlib.sha256(group.encode()).hexdigest()) if details else {}
        yield dict(family=family, iid=iid, wall=wall, fold=fold, box_known=bool(box), **extra,
                   objective=m.get("objective_type") or "unknown",
                   constrained=str(bool(m.get("num_constraints"))) if "num_constraints" in m else "unknown",
                   task=task.get("task_name") or m.get("objective_type") or "unknown",
                   signature=audit.task_signature(m), block=block)


def cohort(candidates, pool, skipped):
    groups = defaultdict(list)
    for row in candidates:
        groups[row["family"], row["iid"]].append(row)
    chosen = []
    for options in groups.values():
        if len({r["signature"] for r in options}) > 1:
            skipped["conflicting_metadata"] += 1
            continue
        complete = [r for r in options if all(r["block"].get((a, z)) for a in pool for z in SEEDS)]
        if len(complete) != 1:
            skipped["ambiguous_block" if complete else "incomplete"] += 1
            continue
        row = complete[0]
        loss = {a: mean(row["block"][a, z]["loss_30"] for z in SEEDS) for a in pool}
        chosen.append(dict(row, loss=loss))
    return chosen


def grouped(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return groups


def describe(data, pool):
    for level in (("family",), ("family", "task")):
        for key, rows in sorted(grouped(data, level).items()):
            for algo in pool:
                traces = [r["block"][algo, z] for r in rows for z in SEEDS]
                fields = ("loss_5", "loss_10", "loss_20", "loss_30", "evals", "short",
                          "no_feasible", "best_at", "axis_fraction", "step_length", "repeat_fraction")
                stats = {}
                for field in fields:
                    values = [t[field] for t in traces if t.get(field) is not None]
                    stats[field] = mean(values) if values else None
                short = Counter(t["termination"] for t in traces if t["short"])
                yield dict(family=key[0], task=key[1] if len(key) > 1 else "*", algo=algo,
                           instances=len(rows), runs=len(traces), short_runs=sum(short.values()),
                           short_reasons=json.dumps(short, sort_keys=True),
                           movement_runs=sum("axis_fraction" in t for t in traces), **stats)


def paired(data):
    a, b = audit.PAIR
    for (family, task), rows in sorted(grouped(data, ("family", "task")).items()):
        signs = Counter()
        for row in rows:
            d = [row["block"][b, z]["loss_30"] - row["block"][a, z]["loss_30"] for z in SEEDS]
            if min(d) > EPS:
                signs["powell"] += 1
            elif max(d) < -EPS:
                signs["nm"] += 1
            elif min(d) < -EPS and max(d) > EPS:
                signs["mixed"] += 1
            else:
                signs["ties_or_partial"] += 1
        yield dict(family=family, task=task, instances=len(rows),
                   gain_powell=mean(r["loss"][b] - r["loss"][a] for r in rows),
                   **{k: signs[k] for k in ("powell", "nm", "mixed", "ties_or_partial")})


def fixed(train):
    families = list(grouped(train, ("family",)).values())
    return min(POOL, key=lambda a: mean(mean(r["loss"][a] for r in part) for part in families))


def evaluate(data):
    """Predefined metadata rule. All selection uses training rows only."""
    for mode, fields in (("box5", ("fold",)), ("lofo", ("family",))):
        predictions = defaultdict(list)
        for key, test in grouped(data, fields).items():
            train = [r for r in data if tuple(r[k] for k in fields) != key]
            if not train:
                continue
            baseline = fixed(train)
            buckets = grouped(train, ("objective", "constrained"))
            rules = {k: fixed(rows) for k, rows in buckets.items() if len(rows) >= 20}
            for r in test:
                a = rules.get((r["objective"], r["constrained"]), baseline)
                loss = r["loss"]
                predictions[r["family"]].append((loss[baseline], loss[a], a != baseline))
        for family, pred in sorted(predictions.items()):
            yield dict(protocol=mode, family=family, n=len(pred),
                       fixed=mean(b for b, _, _ in pred), rule=mean(y for _, y, _ in pred),
                       gain=mean(b-y for b, y, _ in pred), harm=mean(y>b+EPS for b, y, _ in pred),
                       changed=mean(c for _, _, c in pred))


def write_csv(path, rows):
    if rows:
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def load_cohort(report, root, details=False):
    config = audit.read(report)
    if (config["budget"] != BUDGET or config["seeds"] != list(SEEDS)
            or tuple(config["pool"]) != POOL or config.get("family_filter")):
        raise ValueError("Expected unfiltered budget 30, seeds 0/1/2 and the audited nine algorithms")
    excluded = audit.read(root / "training/experiment_quality_exclusions.json")
    base = Path("results/expansion_20261110_budget30")
    bundles = sorted({Path(b["path"]) for b in config["bundles"] if b["group"] == "supplement"})
    if not bundles or any(p.parent != base or str(p) in excluded for p in bundles):
        raise ValueError("Expected eligible expansion_20261110_budget30 supplement bundles")
    issues, candidates = {}, []
    for p in bundles:
        print(p, file=sys.stderr, flush=True)
        issues[str(p)] = Counter()
        candidates.extend(read_bundle(root, p, issues[str(p)], details))
    skipped = {"pool9": Counter(), "pair": Counter()}
    data = cohort(candidates, POOL, skipped["pool9"])
    pairs = cohort(candidates, audit.PAIR, skipped["pair"])
    if not data:
        raise ValueError("No complete nine-algorithm blocks")
    actual = Counter(r["family"] for r in data)
    ref = config["distinct_instances"]["supplement"]
    expected = {f: c["pool9_linked"] for f, c in ref.items() if c.get("pool9_linked")}
    return data, pairs, issues, skipped, actual, expected


def study(report, out, root=audit.ROOT):
    data, pairs, issues, skipped, actual, expected = load_cohort(report, root)
    comparison = list(evaluate(data))
    stats = list(describe(data, POOL))
    lines = [f"九算法 {len(data)} 例，Powell/Nelder-Mead {len(pairs)} 例。"]
    if actual != expected:
        lines.append(f"样本与审计有差异，检查 diagnostics.json。原计数 {expected}，现计数 {dict(actual)}")
    lines += ["", "各家族的短运行数 / 总运行数（含正常提前停止）"]
    for r in stats:
        if r["task"] == "*" and r["short_runs"]:
            lines.append(f"{r['family']} {r['algo']} {r['short_runs']}/{r['runs']} {r['short_reasons']}")
    lines += ["", "探索性留出结果。收益为训练折固定算法损失减规则损失，正值更好。"]
    for (mode,), parts in sorted(grouped(comparison, ("protocol",)).items()):
        for r in parts:
            lines.append(f"{mode} {r['family']} n={r['n']} gain={r['gain']:+.6f} harm={r['harm']:.1%}")
        lines.append(f"{mode} 家族等权平均收益 {mean(r['gain'] for r in parts):+.6f}")
    diagnostics = dict(source=str(report), source_sha256=hashlib.sha256(report.read_bytes()).hexdigest(),
                       script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                       issues=issues, exclusions=skipped, expected=expected, included=actual,
                       wall_seconds=Counter(str(r["wall"]) for r in data),
                       missing_box=sum(not r["box_known"] for r in data))
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "performance_and_search.csv", stats)
    write_csv(out / "powell_vs_nm.csv", list(paired(pairs)))
    write_csv(out / "holdout.csv", comparison)
    (out / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    summary = "\n".join(lines)
    (out / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary, "\nReports:", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit_json", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    output = args.out or audit.ROOT / "results/structure_study" / datetime.now().strftime("e12_%Y%m%d_%H%M%S")
    study(args.audit_json, output)
