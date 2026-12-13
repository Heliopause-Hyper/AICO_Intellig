"""E3/E4: offline portfolio and physical-response diagnostics on the audited supplement."""
import argparse
import hashlib
import json
import math
import tarfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, median, pstdev

from . import audit_data as audit
from . import study

NG, TPE, RANDOM = "Nevergrad:NGOpt", "Hyperopt:TPE", "Hyperopt:Random"
METRICS = {"ex_vi_obstacle": ("active_frac", "u_mean"),
           "ex_optimcontrol_inverse": ("J", "u_l2")}
MARGIN = 0.005  # exploratory sensitivity threshold in bounded score units


def instance_stats(row):
    block, losses = row["block"], row["loss"]
    order = sorted(study.POOL, key=losses.get)
    margin = losses[order[1]] - losses[order[0]]
    held, winners = [], []
    for z in study.SEEDS:
        def train_loss(a):
            return mean(block[a, j]["loss_30"] for j in study.SEEDS if j != z)
        best = min(map(train_loss, study.POOL))
        tied = [a for a in study.POOL if train_loss(a) <= best + study.EPS]
        # Break numerical ties by averaging, without looking at the held-out seed.
        held.append(block[NG, z]["loss_30"] - mean(block[a, z]["loss_30"] for a in tied))
        scores = {a: block[a, z]["loss_30"] for a in study.POOL}
        first, second = sorted(scores, key=scores.get)[:2]
        winners.append(first if scores[second] - scores[first] > study.EPS else None)
    diffs = [block[NG, z]["loss_30"] - block[TPE, z]["loss_30"] for z in study.SEEDS]
    prefix = [(block[TPE, z].get("hash_20"), block[RANDOM, z].get("hash_20"))
              for z in study.SEEDS]
    copies = {}
    for a in study.POOL:
        hashes = [block[a, z].get("input_hash") for z in study.SEEDS]
        copies[a] = len(set(hashes)) if all(hashes) else None
    return dict(family=row["family"], iid=row["iid"], task=row["task"], bundle=str(row["bundle"]),
                box=row["box_id"], box_known=row["box_known"], fold=row["fold"],
                winner=order[0] if margin > study.EPS else "tie", margin=margin,
                all_infeasible=all(block[a, z]["no_feasible"] for a in study.POOL for z in study.SEEDS),
                stable_winner=winners[0] if winners[0] and len(set(winners)) == 1 else "",
                oracle_gain=losses[NG] - losses[order[0]], held_seed_gain=mean(held),
                gain_tpe=losses[NG] - losses[TPE], gain_random=losses[NG] - losses[RANDOM],
                tpe_wins=sum(v > study.EPS for v in diffs), tpe_losses=sum(v < -study.EPS for v in diffs),
                prefix_eligible=sum(bool(x and y) for x, y in prefix),
                prefix_equal=sum(bool(x and x == y) for x, y in prefix),
                **{"distinct_" + a: copies[a] for a in study.POOL})


def summarize(stats):
    groups = [("all", "*", "*", stats)]
    for keys in (("family",), ("family", "task")):
        for key, rows in sorted(study.grouped(stats, keys).items()):
            groups.append((keys[-1], key[0], key[-1] if len(key) == 2 else "*", rows))
    for level, family, task, rows in groups:
        parts = list(study.grouped(rows, ("family",)).values())

        def avg(k):
            return mean(mean(x[k] for x in part) for part in parts)

        boxes = study.grouped(rows, ("box",))
        total = sum(x["gain_tpe"] for x in rows)
        deleted = [(total - sum(x["gain_tpe"] for x in part)) / (len(rows) - len(part))
                   for part in boxes.values() if len(part) < len(rows) and level != "all"]
        yield dict(level=level, family=family, task=task, n=len(rows), boxes=len(boxes),
                   no_feasible=sum(x["all_infeasible"] for x in rows),
                   winners=json.dumps(Counter(x["winner"] for x in rows), sort_keys=True),
                   stable_winners=json.dumps(Counter(x["stable_winner"] for x in rows if x["stable_winner"])),
                   clear_winners=json.dumps(Counter(x["winner"] for x in rows if x["margin"] > MARGIN)),
                   oracle_gain=avg("oracle_gain"), held_seed_gain=avg("held_seed_gain"),
                   gain_tpe=avg("gain_tpe"), gain_random=avg("gain_random"),
                   tpe_all_wins=sum(x["tpe_wins"] == 3 for x in rows),
                   tpe_all_losses=sum(x["tpe_losses"] == 3 for x in rows),
                   tpe_mixed=sum(bool(x["tpe_wins"] and x["tpe_losses"]) for x in rows),
                   min_delete_box_gain=min(deleted, default=None), max_delete_box_gain=max(deleted, default=None),
                   prefix_equal=sum(x["prefix_equal"] for x in rows),
                   prefix_eligible=sum(x["prefix_eligible"] for x in rows))


def side_tables(root, bundle, rows, issues):
    """Optional metadata only. A missing side table never changes the E3 cohort."""
    tables = audit.tables(root, bundle)
    folders = {p.parent for p in tables["optimizer_run"]}
    manifest = root / "results/manifests" / ("__".join(bundle.parts) + ".json")
    paths = audit.read(manifest)["canonical_paths"] if manifest.is_file() else {}
    for name, key, field in (("runs.jsonl", "run_id", "execution_time"),
                             ("dataset.jsonl", "instance_id", "objective_expression")):
        sources = [root / p for p in paths[name]] if name in paths else [p / name for p in sorted(folders)]
        values = {}
        for path in sources:
            try:
                with path.open("rb") as stream:
                    for line in stream:
                        if not line.strip():
                            continue
                        try:
                            obj = json.loads(line)
                            uid = obj[key]
                            if not isinstance(uid, str):
                                raise ValueError
                        except (ValueError, TypeError, KeyError):
                            issues["bad_" + name] += 1
                            continue
                        value = obj.get(field)
                        if uid in values and values[uid] != value:
                            issues["conflict_" + name] += 1
                            value = None
                        values[uid] = value
            except OSError:
                issues["missing_" + name] += 1
        for row in rows:
            if key == "instance_id":
                row[field] = values.get(row["iid"])
            else:
                for cell in row["block"].values():
                    value = values.get(cell["run_id"])
                    cell[field] = value if audit.finite(value) and value >= 0 else None


def run_records(data):
    for r in data:
        for a in study.POOL:
            for z in study.SEEDS:
                cell = r["block"][a, z]
                yield dict(family=r["family"], iid=r["iid"], algo=a, seed=z, wall=r["wall"],
                           **{k: cell.get(k) for k in ("run_id", "loss_5", "loss_10", "loss_20", "loss_30",
                              "no_feasible", "raw_best", "evals", "termination", "execution_time", "repeat_fraction",
                              "step_length", "input_hash", "hash_20")})


def domain(row):
    m = row["meta"]
    cfg = m.get("typed_config_json") or {}
    names = m.get("variable_name_json")
    if not (row["family"] in METRICS and row["box_known"] and m.get("problem_type")
            and isinstance(cfg, dict) and cfg.get("family_version") and len(set(names)) == len(names)
            and len(names) == m.get("decision_dim")
            and all(lo < hi for lo, hi in zip(m["var_lower_bound_json"], m["var_upper_bound_json"]))):
        return None
    return row["family"], m["problem_type"], cfg["family_version"], tuple(sorted(names))


def physical_points(path, row, cell, issues):
    """Accept only complete random trajectories whose named inputs match the event table."""
    try:
        steps = audit.read(path) if path else None
    except (OSError, ValueError):
        steps = None
    if not isinstance(steps, list) or len(steps) != cell["evals"]:
        issues["missing_or_wrong_length"] += 1
        return []
    names = row["meta"]["variable_name_json"]
    points, outputs = [], []
    for step in steps:
        params = step.get("params") if isinstance(step, dict) else None
        if (not isinstance(params, dict) or set(params) != set(names)
                or not all(audit.finite(params[k]) for k in names)):
            issues["input_schema"] += 1
            return []
        points.append(tuple(float(params[k]) for k in names))
        res = step.get("result")
        if step.get("solver_status") == "ok" and isinstance(res, dict) and res.get("success") is True:
            x = tuple(float(params[k]) for k in sorted(names))
            outputs.extend((x, metric, res[metric]) for metric in METRICS[row["family"]]
                           if audit.finite(res.get(metric)))
    if hashlib.sha256(repr(points).encode()).hexdigest() != cell.get("input_hash"):
        issues["input_mismatch"] += 1
        return []
    return outputs


def collect_sources(root, bundle, rows, issues):
    selected = [r for r in rows if domain(r)]
    if not selected:
        return
    paths = audit.tables(root, bundle)["optimizer_run"]
    locations = {run["run_id"]: (folder, run) for folder, run in audit.rows(paths, issues)}
    index = audit.trajectory_index(root, {p.parent for p in paths}, issues)
    for r in selected:
        r["points"] = []
        for z in study.SEEDS:
            cell = r["block"][RANDOM, z]
            folder, run = locations[cell["run_id"]]
            path = audit.trajectory_path(folder, r["meta"], run, index)
            r["points"].extend(physical_points(path, r, cell, issues))


def expected_best(errors, size=5):
    """Expected minimum of a uniform subset without replacement."""
    n = len(errors)
    return sum(v * math.comb(n-i-1, size-1) / math.comb(n, size)
               for i, v in enumerate(sorted(errors)[:n-size+1]))


def response_features(row, sources):
    m = row["meta"]
    cfg = m["typed_config_json"]
    metric = cfg.get("primary_metric")
    targets = cfg.get("targets")
    target = targets.get(str(metric) + "_target") if isinstance(targets, dict) else None
    if (metric not in METRICS[row["family"]] or not audit.finite(target)
            or row["objective"] != "target_matching" or m.get("num_constraints") != 0):
        return None
    box = sorted(zip(m["variable_name_json"], m["var_lower_bound_json"], m["var_upper_bound_json"]))
    distances, values, donors = {}, defaultdict(list), set()
    for src in sources:
        if (src["fold"] == row["fold"] or src["box_id"] == row["box_id"]
                or domain(src) != domain(row)):
            continue
        for x, name, y in src["points"]:
            if name != metric:
                continue
            dist = max(abs((v-lo)/(hi-lo) - 0.5) for v, (_, lo, hi) in zip(x, box))
            if dist <= 0.5:
                distances[x] = dist
                values[x].append(y)
                donors.add(src["box_id"])
    near, far = [], []
    for x, ys in values.items():
        (near if distances[x] <= 0.2 else far).append(median(ys))
    result = dict(family=row["family"], task=row["task"], iid=row["iid"], fold=row["fold"],
                  metric=metric, target=target, donor_boxes=len(donors), near=len(near), far=len(far),
                  supported=False, local_sd=None, overall_sd=None, reach=None, switch=False)
    if min(len(near), len(far)) >= 5 and len(donors) >= 2:
        def error(group):
            return expected_best([abs(y-target) for y in group])
        reach = error(near) - error(far)
        local, overall = pstdev(near), pstdev(near + far)
        result.update(supported=True, local_sd=local, overall_sd=overall, reach=reach,
                      switch=local < 0.5 * overall and reach > 0)
    return result


def evaluate_response(data):
    sources = defaultdict(list)
    baselines = {}
    for (fold,) in study.grouped(data, ("fold",)):
        train = [r for r in data if r["fold"] != fold]
        if train:
            fixed = study.fixed(train)
            by_task = {k: study.fixed(rows) for k, rows in study.grouped(train, ("family", "task")).items()}
            baselines[fold] = fixed, by_task
    for r in data:
        if domain(r):
            sources[domain(r)].append(r)
    for group in sources.values():
        for r in group:
            result = response_features(r, group)
            if result is not None:
                for a in (TPE, RANDOM, "Optuna:TPE"):
                    gain = r["loss"][NG] - r["loss"][a]
                    result["gain_" + a] = gain
                    result["policy_" + a] = gain if result["switch"] else 0.0
                fixed, by_task = baselines.get(r["fold"], (None, {}))
                task_algo = by_task.get((r["family"], r["task"]), fixed)
                policy = TPE if result["switch"] else NG
                for key, algo in (("fixed", fixed), ("task", task_algo)):
                    result[key] = algo
                    result["vs_" + key] = r["loss"][algo] - r["loss"][policy] if algo else None
                yield result


def main(report, out, root=audit.ROOT):
    data, _, issues, skipped, actual, expected = study.load_cohort(report, root, details=True)
    if actual != expected:
        raise ValueError(f"E3 cohort differs from audit: {actual} vs {expected}")
    extra = Counter()
    for (bundle,), rows in study.grouped(data, ("bundle",)).items():
        side_tables(root, bundle, rows, extra)
        collect_sources(root, bundle, rows, extra)
    stats = [instance_stats(r) for r in data]
    groups = list(summarize(stats))
    features = list(evaluate_response(data))
    out.mkdir(parents=True, exist_ok=False)
    study.write_csv(out / "instances.csv", stats)
    study.write_csv(out / "portfolio.csv", groups)
    study.write_csv(out / "runs.csv", list(run_records(data)))
    study.write_csv(out / "reach.csv", features)
    with (out / "tasks.jsonl").open("w", encoding="utf-8") as stream:
        for r in data:
            m = r["meta"]
            cfg = m["typed_config_json"] if isinstance(m.get("typed_config_json"), dict) else {}
            meta = {k: m.get(k) for k in ("variable_name_json", "var_lower_bound_json",
                    "var_upper_bound_json", "constraint_name_json", "constraint_type_json",
                    "constraint_threshold_json", "problem_type", "objective_type")}
            rec = dict(meta, family=r["family"], iid=r["iid"], expression=r.get("objective_expression"),
                       metric=cfg.get("primary_metric"), targets=cfg.get("targets"))
            stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
    diag = dict(issues=issues, exclusions=skipped, extra=extra, included=actual,
                audit_sha256=hashlib.sha256(report.read_bytes()).hexdigest(),
                scripts={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in map(Path, (__file__, study.__file__, audit.__file__))})
    (out / "diagnostics.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
    lines = ["E3 supplement · NGOpt 减候选的有界损失，正值更好。all 家族等权。"]
    for g in groups:
        if g["level"] != "task" or g["task"] == "calib_active_frac_2d":
            lines.append("{family} {task} n={n} boxes={boxes} 事后逐例={oracle_gain:+.6f} "
                         "留种子={held_seed_gain:+.6f} TPE={gain_tpe:+.6f} "
                         "与随机前20点相同={prefix_equal}/{prefix_eligible}".format(**g))
    lines.extend(["三种子均独占第一 " + groups[0]["stable_winners"],
                  "三种子均值独占第一 " + groups[0]["winners"],
                  "均值领先第二名超过 0.005 " + groups[0]["clear_winners"]])
    lines.append("E4 同模板跨输入区间探索，缺少支持时保留 NGOpt。")
    for (family, task), rows in study.grouped(features, ("family", "task")).items():
        lines.append(f"{family} {task} n={len(rows)} 覆盖={sum(x['supported'] for x in rows)} "
                     f"切换={sum(x['switch'] for x in rows)} "
                     f"策略收益={mean(x['policy_' + TPE] for x in rows):+.6f}")
    if features:
        parts = list(study.grouped(features, ("family",)).values())
        for key in ("policy_" + TPE, "policy_" + RANDOM, "policy_Optuna:TPE", "vs_fixed", "vs_task"):
            if all(x[key] is not None for x in features):
                gain = mean(mean(x[key] for x in part) for part in parts)
                lines.append(f"E4 目标匹配子集家族等权 {key}={gain:+.6f}")
    if not features:
        lines.append("未找到满足条件的具名目标匹配任务。")
    lines.append(f"附加数据异常 {dict(extra)}")
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    archive = out.parent / (out.name + ".tar.gz")
    with tarfile.open(archive, "x:gz") as tar:
        for p in sorted(out.iterdir()):
            tar.add(p, arcname=out.name + "/" + p.name)
    print(*lines, sep="\n")
    print("Reports:", archive)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("audit_json", type=Path)
    args = cli.parse_args()
    main(args.audit_json, audit.ROOT / "results/structure_study" / datetime.now().strftime("e34_%Y%m%d_%H%M%S"))
