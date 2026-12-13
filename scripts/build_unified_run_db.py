"""Snapshot raw run tables and build an independently queryable SQLite database."""

import argparse
import hashlib
import json
import math
import shutil
import sqlite3
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
ROOT = REPO.parent
BACKUP = ROOT / "AICO_Intellig_原始表备份_20261112"
OUTPUT = ROOT / "AICO_Intellig_统一运行库"
TABLES = ("problem_instance.jsonl", "run_summary.jsonl", "optimizer_run.jsonl")
ADDITIONAL = (
    "results/expansion_20260918/corca_evol_v1_pool9_r3",
    "results/expansion_20260918/corca_state_v1_pool9_r3",
    "results/expansion_20260918/corca_xenon_v1_pool9_r3",
    "results/expansion_20260918/ex_optimcontrol_inverse_v1_pool9_r3",
    "results/expansion_20260918/ex_optimcontrol_inverse_v2_balance",
    "results/expansion_20260918/ex_vi_obstacle_v1_pool9_r3",
    "results/expansion_20260918/ex_vi_obstacle_v2_balance",
    "results/freefem_expansion_smoke_20261106",
    "results/freefem_expansion_smoke_v2_20261106",
    "results/expansion_20261110/ex_optimcontrol_inverse_v2_balance",
    "results/expansion_20261110/ex_vi_obstacle_v2_balance",
    "results/expansion_20261110_budget30/ex_optimcontrol_inverse_v2_balance",
    "results/expansion_20261110_budget30/ex_vi_obstacle_v2_balance",
    "results/heat_time_budget30_smoke_20261112",
    "results/blackscholes_budget30_smoke_20261112",
)
AUDITED = {
    "results/expansion_20261110_budget30/ex_optimcontrol_inverse_v2_balance",
    "results/expansion_20261110_budget30/ex_vi_obstacle_v2_balance",
}
SMOKE = {
    "results/heat_time_budget30_smoke_20261112",
    "results/blackscholes_budget30_smoke_20261112",
}
EXCLUDED_PILOTS = {
    "results/expansion_20261110/ex_optimcontrol_inverse_v2_balance",
    "results/expansion_20261110/ex_vi_obstacle_v2_balance",
}


def collect():
    catalog = {}
    manifests = sorted((REPO / "results/manifests").glob("results__*.json"))
    for manifest in manifests:
        data = json.loads(manifest.read_text(encoding="utf-8"))
        experiment = data["path"]
        sources = {
            name: list(dict.fromkeys(data.get("canonical_paths", {}).get(name, [])))
            for name in TABLES
        }
        catalog[experiment] = {"class": data["classification"], "files": sources}
    for experiment in ADDITIONAL:
        base = REPO / experiment
        if not base.is_dir():
            raise FileNotFoundError(base)
        sources = {}
        for name in TABLES:
            files = sorted(base.glob(f"shard_*/{name}"))
            sources[name] = [str(path.relative_to(REPO)) for path in files or [base / name] if path.is_file()]
        catalog[experiment] = {"class": "later_experiment", "files": sources}
    return catalog


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot():
    if BACKUP.exists():
        raise FileExistsError(f"Backup exists, refusing overwrite: {BACKUP}")
    catalog = collect()
    paths = {
        path
        for entry in catalog.values()
        for files in entry["files"].values()
        for path in files
    }
    paths.update(
        (
            "results/manifests/manifest_summary.json",
            "results/curated_datasets/index.csv",
            "results/curated_datasets/instances.jsonl",
            "training/experiment_quality_exclusions.json",
        )
    )
    paths.update(str(p.relative_to(REPO)) for p in (REPO / "results/manifests").glob("results__*.json"))
    BACKUP.mkdir()
    hashes = {}
    for relative in sorted(paths):
        source, target = REPO / relative, BACKUP / relative
        if not source.is_file():
            raise FileNotFoundError(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        source_hash, target_hash = file_hash(source), file_hash(target)
        if source_hash != target_hash:
            raise IOError(f"Source changed during backup or copy failed: {relative}")
        hashes[relative] = {"sha256": target_hash, "bytes": target.stat().st_size}
    payload = {
        "source_repository": str(REPO),
        "scope": "Raw instance, optimizer run and summary tables; active sweeps excluded.",
        "excluded_active": [
            "results/heat_time_budget30_full_20261112",
            "results/blackscholes_budget30_large_20261112",
        ],
        "catalog": catalog,
        "files": hashes,
    }
    (BACKUP / "backup_complete.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Verified backup: {len(hashes)} files, {sum(x['bytes'] for x in hashes.values()):,} bytes")


SCHEMA = """
PRAGMA foreign_keys=ON;
CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE experiments (
  experiment TEXT PRIMARY KEY, archive_class TEXT NOT NULL, quality_tier TEXT NOT NULL
);
CREATE TABLE source_files (
  source_path TEXT PRIMARY KEY, backup_path TEXT NOT NULL, sha256 TEXT NOT NULL,
  bytes INTEGER NOT NULL, table_kind TEXT NOT NULL
);
CREATE TABLE instances (
  id INTEGER PRIMARY KEY, experiment TEXT NOT NULL, instance_id TEXT,
  problem_family TEXT, task_type TEXT, objective_type TEXT, decision_dim INTEGER,
  source_path TEXT NOT NULL, source_line INTEGER NOT NULL, raw_json TEXT NOT NULL,
  UNIQUE(source_path, source_line)
);
CREATE TABLE summaries (
  id INTEGER PRIMARY KEY, experiment TEXT NOT NULL, run_id TEXT,
  instance_id TEXT, num_evals INTEGER, best_objective REAL,
  failure_count INTEGER, timeout_count INTEGER, nan_count INTEGER,
  source_path TEXT NOT NULL, source_line INTEGER NOT NULL, raw_json TEXT NOT NULL,
  UNIQUE(source_path, source_line)
);
CREATE TABLE runs (
  id INTEGER PRIMARY KEY, experiment TEXT NOT NULL, run_id TEXT,
  instance_id TEXT, problem_family TEXT, backend TEXT, optimizer TEXT, method TEXT,
  seed INTEGER, run_status TEXT, termination_reason TEXT, assigned_budget_eval INTEGER,
  summary_id INTEGER REFERENCES summaries(id), num_evals INTEGER,
  best_objective REAL, quality_tier TEXT NOT NULL, issue_flags TEXT NOT NULL,
  source_path TEXT NOT NULL, source_line INTEGER NOT NULL, raw_json TEXT NOT NULL,
  UNIQUE(source_path, source_line)
);
CREATE TABLE import_errors (
  id INTEGER PRIMARY KEY, source_path TEXT NOT NULL, source_line INTEGER NOT NULL,
  table_kind TEXT NOT NULL, error TEXT NOT NULL
);
CREATE INDEX ix_runs_family ON runs(problem_family);
CREATE INDEX ix_runs_algorithm ON runs(backend, method);
CREATE INDEX ix_runs_status ON runs(run_status, quality_tier);
CREATE INDEX ix_runs_instance ON runs(instance_id);
CREATE INDEX ix_runs_experiment ON runs(experiment);
CREATE INDEX ix_summaries_run ON summaries(experiment, run_id);
CREATE INDEX ix_instances_instance ON instances(experiment, instance_id);
CREATE VIEW v_all_runs AS
  SELECT id, experiment, problem_family, instance_id, backend, optimizer, method,
         seed, run_status, termination_reason, assigned_budget_eval, num_evals,
         best_objective, quality_tier, issue_flags, source_path, source_line
  FROM runs;
CREATE VIEW v_audited_budget30 AS
  SELECT * FROM v_all_runs WHERE quality_tier = 'audited_budget30';
CREATE VIEW v_runs_with_issues AS
  SELECT * FROM v_all_runs
  WHERE issue_flags <> '[]' OR quality_tier = 'excluded';
CREATE VIEW v_family_counts AS
  SELECT problem_family, quality_tier, COUNT(*) AS optimization_runs,
         COUNT(DISTINCT experiment || ':' || instance_id) AS experiment_instances
  FROM runs GROUP BY problem_family, quality_tier;
"""


def rows(path, source_path, kind, conn):
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                yield line_no, json.loads(line)
            except (ValueError, UnicodeError) as exc:
                conn.execute(
                    "INSERT INTO import_errors(source_path,source_line,table_kind,error) VALUES(?,?,?,?)",
                    (source_path, line_no, kind, str(exc)),
                )


def tier(experiment, excluded):
    if experiment in AUDITED:
        return "audited_budget30"
    if experiment in SMOKE:
        return "smoke_only"
    if experiment in excluded or experiment in EXCLUDED_PILOTS:
        return "excluded"
    return "historical_unreviewed"


def finite_number(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def build():
    manifest_path = BACKUP / "backup_complete.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("Verified backup must exist before database creation.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for relative, record in manifest["files"].items():
        copy = BACKUP / relative
        if not copy.is_file() or copy.stat().st_size != record["bytes"] or file_hash(copy) != record["sha256"]:
            raise IOError(f"Backup verification failed: {relative}")
    OUTPUT.mkdir(exist_ok=True)
    database = OUTPUT / "aico_runs.sqlite"
    staging = OUTPUT / "aico_runs.sqlite.building"
    if database.exists() or staging.exists():
        raise FileExistsError("Refusing to overwrite existing database or partial build.")
    excluded = json.loads(
        (BACKUP / "training/experiment_quality_exclusions.json").read_text(encoding="utf-8")
    )
    conn = sqlite3.connect(staging)
    try:
        conn.executescript(SCHEMA)
        conn.execute("INSERT INTO metadata VALUES(?,?)", ("backup_path", str(BACKUP)))
        conn.execute("INSERT INTO metadata VALUES(?,?)", ("source_scope", manifest["scope"]))
        for relative, record in manifest["files"].items():
            name = Path(relative).name
            conn.execute(
                "INSERT INTO source_files VALUES(?,?,?,?,?)",
                (relative, str(BACKUP / relative), record["sha256"], record["bytes"], name),
            )
        for experiment, entry in sorted(manifest["catalog"].items()):
            quality = tier(experiment, excluded)
            conn.execute(
                "INSERT INTO experiments VALUES(?,?,?)",
                (experiment, entry["class"], quality),
            )
            known_instances = {}
            summaries = {}
            for source in entry["files"]["problem_instance.jsonl"]:
                for line_no, row in rows(BACKUP / source, source, "instance", conn):
                    instance_id = row.get("instance_id")
                    family = row.get("problem_type") or row.get("template_name")
                    conn.execute(
                        "INSERT INTO instances(experiment,instance_id,problem_family,task_type,"
                        "objective_type,decision_dim,source_path,source_line,raw_json)"
                        " VALUES(?,?,?,?,?,?,?,?,?)",
                        (
                            experiment, instance_id, family, row.get("task_type"),
                            row.get("objective_type"), row.get("decision_dim"), source,
                            line_no, json.dumps(row, ensure_ascii=False),
                        ),
                    )
                    if instance_id:
                        known_instances.setdefault(str(instance_id), family)
            for source in entry["files"]["run_summary.jsonl"]:
                for line_no, row in rows(BACKUP / source, source, "summary", conn):
                    cursor = conn.execute(
                        "INSERT INTO summaries(experiment,run_id,instance_id,num_evals,"
                        "best_objective,failure_count,timeout_count,nan_count,source_path,"
                        "source_line,raw_json) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                        (
                            experiment, row.get("run_id"), row.get("instance_id"),
                            row.get("num_evals"), finite_number(row.get("best_objective")),
                            row.get("failure_count"), row.get("timeout_count"),
                            row.get("nan_count"), source, line_no,
                            json.dumps(row, ensure_ascii=False),
                        ),
                    )
                    if row.get("run_id"):
                        summaries.setdefault(str(row["run_id"]), (cursor.lastrowid, row))
            for source in entry["files"]["optimizer_run.jsonl"]:
                for line_no, row in rows(BACKUP / source, source, "run", conn):
                    run_id = row.get("run_id")
                    linked = summaries.get(str(run_id))
                    summary = linked[1] if linked else {}
                    evaluations = summary.get("num_evals")
                    budget = row.get("assigned_budget_eval")
                    best = finite_number(summary.get("best_objective"))
                    flags = []
                    if not linked:
                        flags.append("missing_summary")
                    if row.get("instance_id") not in known_instances:
                        flags.append("missing_instance")
                    if best is not None and best >= 1e10:
                        flags.append("penalty_objective")
                    if budget is not None and evaluations is not None and int(evaluations) > int(budget):
                        flags.append("over_budget")
                    method = row.get("algorithm_config_json") or {}
                    method = method.get("method") if isinstance(method, dict) else None
                    conn.execute(
                        "INSERT INTO runs(experiment,run_id,instance_id,problem_family,backend,"
                        "optimizer,method,seed,run_status,termination_reason,assigned_budget_eval,"
                        "summary_id,num_evals,best_objective,quality_tier,issue_flags,source_path,"
                        "source_line,raw_json) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (
                            experiment, run_id, row.get("instance_id"),
                            known_instances.get(str(row.get("instance_id"))),
                            row.get("backend_lib"), row.get("optimizer_name"),
                            method or row.get("method") or row.get("optimizer_name"),
                            row.get("seed"), row.get("run_status"),
                            row.get("termination_reason"), budget,
                            linked[0] if linked else None, evaluations, best, quality,
                            json.dumps(flags), source, line_no,
                            json.dumps(row, ensure_ascii=False),
                        ),
                    )
            conn.commit()
            print(experiment, quality, flush=True)
        conn.execute("INSERT INTO metadata VALUES(?,?)", ("run_count", str(conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0])))
        conn.commit()
        result = conn.execute("PRAGMA integrity_check").fetchone()[0]
        if result != "ok":
            raise IOError(f"SQLite integrity check failed: {result}")
        counts = {
            table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("experiments", "instances", "summaries", "runs", "import_errors")
        }
        print("Build counts:", counts, flush=True)
    finally:
        conn.close()
    staging.rename(database)
    print(f"Database: {database}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("backup", "build"))
    action = parser.parse_args().action
    snapshot() if action == "backup" else build()
