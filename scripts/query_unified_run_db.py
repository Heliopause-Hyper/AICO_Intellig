"""Read-only overview and filtered run lookup for the unified SQLite snapshot."""

import argparse
import sqlite3
from pathlib import Path


DEFAULT_DB = Path("/home/ycl/AICO_Intellig_统一运行库/aico_runs.sqlite")


def print_rows(cursor):
    names = [column[0] for column in cursor.description]
    print("\t".join(names))
    for row in cursor:
        print("\t".join("" if value is None else str(value) for value in row))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("summary", "families", "runs", "errors"))
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--family", help="Exact problem-family name")
    parser.add_argument("--quality", choices=("audited_budget30", "smoke_only", "excluded", "historical_unreviewed"))
    parser.add_argument("--experiment", help="Exact experiment path")
    parser.add_argument("--status", help="Raw optimizer status, e.g. success or fail")
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    if not 1 <= args.limit <= 1000:
        parser.error("--limit must be between 1 and 1000")
    database = args.db.resolve()
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as conn:
        if args.command == "summary":
            print_rows(conn.execute(
                "SELECT quality_tier,COUNT(*) AS runs,COUNT(DISTINCT experiment) AS batches "
                "FROM runs GROUP BY quality_tier ORDER BY quality_tier"
            ))
            print_rows(conn.execute("SELECT COUNT(*) AS malformed_rows FROM import_errors"))
        elif args.command == "families":
            print_rows(conn.execute(
                "SELECT COALESCE(problem_family,'(unknown)') AS family, quality_tier, "
                "COUNT(*) AS optimization_runs FROM runs GROUP BY problem_family,quality_tier "
                "ORDER BY optimization_runs DESC LIMIT ?", (args.limit,)
            ))
        elif args.command == "errors":
            print_rows(conn.execute(
                "SELECT table_kind,source_path,source_line,error FROM import_errors "
                "ORDER BY source_path,source_line LIMIT ?", (args.limit,)
            ))
        else:
            clauses = []
            params = []
            for field, value in (
                ("problem_family", args.family),
                ("quality_tier", args.quality),
                ("experiment", args.experiment),
                ("run_status", args.status),
            ):
                if value is not None:
                    clauses.append(f"{field} = ?")
                    params.append(value)
            where = " WHERE " + " AND ".join(clauses) if clauses else ""
            print_rows(conn.execute(
                "SELECT id,problem_family,backend,method,seed,run_status,num_evals,"
                "best_objective,quality_tier,issue_flags,experiment FROM v_all_runs"
                + where + " ORDER BY id LIMIT ?",
                (*params, args.limit),
            ))


if __name__ == "__main__":
    main()
