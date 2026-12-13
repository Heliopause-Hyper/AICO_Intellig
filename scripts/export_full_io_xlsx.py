"""Export complete per-run trajectories, including solver outputs, to Excel."""

import argparse
import json
import math
import os
import sqlite3
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import xlsxwriter


REPO = Path(__file__).resolve().parents[1]
ROOT = REPO.parent
DATABASE = ROOT / "AICO_Intellig_统一运行库/aico_runs.sqlite"
OUTPUT = ROOT / "AICO_Intellig_完整输入输出_20261112"
TIERS = {
    "audited_budget30": "同协议已审计",
    "historical_unreviewed": "历史归档",
    "excluded": "单列旧批次",
    "smoke_only": "流程预检",
}
HEADERS = [
    "记录号", "数据层级", "问题族", "批次", "任务ID", "运行ID", "算法", "种子",
    "评价序号", "参数名与数值(JSON)", "输入向量(JSON)", "求解器输出result(JSON)",
    "原始目标值", "损失值", "得分", "约束违反量", "可行", "求解状态",
    "单次用时(秒)", "累计用时(秒)", "原始轨迹文件", "完整评价JSON",
]


def write(sheet, row, col, value):
    if value is None:
        return
    if isinstance(value, bool):
        sheet.write_boolean(row, col, value)
    elif isinstance(value, (int, float)) and math.isfinite(value):
        sheet.write_number(row, col, value)
    else:
        text = str(value)
        if len(text) > 32767:
            raise ValueError(f"Excel cell too long: {row}, {col}")
        sheet.write_string(row, col, text)


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")) if value is not None else None


def artifacts(experiments):
    locations = {}
    for experiment in experiments:
        base = REPO / experiment
        databases = sorted(base.glob("shard_*/optimization_history.db"))
        if not databases:
            databases = [base / "optimization_history.db"]
        for database in databases:
            conn = sqlite3.connect(f"file:{database.resolve()}?mode=ro", uri=True)
            for run_id, raw in conn.execute(
                "SELECT run_id,trajectory_path FROM optimization_records"
            ):
                if not raw:
                    continue
                path = Path(raw)
                path = path if path.is_absolute() else REPO / path
                key = (experiment, run_id)
                if key in locations and locations[key] != path:
                    raise ValueError(f"Conflicting trajectory: {key}")
                locations[key] = path
            conn.close()
    return locations


def begin_volume(folder, tier, number):
    final = folder / f"{TIERS[tier]}_完整输入输出_{number:02d}.xlsx"
    temporary = folder / f".{final.name}.building"
    if final.exists() or temporary.exists():
        raise FileExistsError(final)
    book = xlsxwriter.Workbook(
        str(temporary), {"constant_memory": True, "strings_to_urls": False}
    )
    sheet = book.add_worksheet("每步输入输出")
    heading = book.add_format({"bold": True, "bg_color": "#17324D", "font_color": "white"})
    sheet.write_row(0, 0, HEADERS, heading)
    sheet.freeze_panes(1, 0)
    for col, width in enumerate(
        [13, 19, 30, 75, 48, 43, 19, 9, 12, 48, 48, 70,
         19, 19, 19, 19, 9, 15, 18, 18, 94, 110]
    ):
        sheet.set_column(col, col, width)
    overflow = book.add_worksheet("长字段")
    overflow.write_row(
        0, 0, ["记录号", "运行ID", "评价序号", "原列名", "分段序号", "分段总数", "字段内容"],
        heading,
    )
    overflow.freeze_panes(1, 0)
    overflow.set_column(0, 0, 14)
    overflow.set_column(1, 1, 44)
    overflow.set_column(2, 5, 15)
    overflow.set_column(6, 6, 110)
    return book, sheet, overflow, temporary, final


def finish_volume(book, sheet, temporary, final, rows):
    sheet.autofilter(0, 0, rows, len(HEADERS) - 1)
    book.close()
    with zipfile.ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise IOError(f"Damaged workbook: {temporary}")
    os.rename(temporary, final)


def write_step(sheet, overflow, overflow_state, row, record, step, eval_index, source):
    record_id, family, experiment, task, run_id, algo, seed, tier, _ = record
    values = (
        record_id, TIERS[tier], family, experiment, task, run_id, algo, seed,
        eval_index, encode(step.get("params")), encode(step.get("x_list")),
        encode(step.get("result")), step.get("objective_raw"), step.get("loss_value"),
        step.get("score_value"), step.get("constraint_violation_total"),
        step.get("feasible_flag"), step.get("solver_status"), step.get("eval_time_sec"),
        step.get("walltime_from_start_sec"), str(source.relative_to(REPO)), encode(step),
    )
    for col, value in enumerate(values):
        if isinstance(value, str) and len(value) > 32767:
            parts = [value[i:i + 30000] for i in range(0, len(value), 30000)]
            for number, part in enumerate(parts, 1):
                overflow_state["rows"] += 1
                if overflow_state["rows"] > 1_048_575:
                    raise ValueError("Excel long-field sheet row limit exceeded")
                overflow.write_row(
                    overflow_state["rows"], 0,
                    [record_id, run_id, eval_index, HEADERS[col], number, len(parts), part],
                )
            overflow_state["fields"] += 1
            write(sheet, row, col, f"见本卷“长字段”工作表：{HEADERS[col]}，共{len(parts)}段")
        else:
            write(sheet, row, col, value)


def make_index(folder, runs, locations, counts, volumes):
    final = folder / "先看这里_完整输入输出索引.xlsx"
    temporary = folder / ".先看这里_完整输入输出索引.xlsx.building"
    book = xlsxwriter.Workbook(
        str(temporary), {"constant_memory": True, "strings_to_urls": False}
    )
    heading = book.add_format({"bold": True, "bg_color": "#17324D", "font_color": "white"})
    info = book.add_worksheet("说明")
    info.set_column("A:A", 27)
    info.set_column("B:B", 105)
    for row, pair in enumerate([
        ("查找方法", "先在“运行定位”筛选运行ID，按“输入输出卷”列打开相应文件，再筛选同一运行ID并按评价序号查看。"),
        ("每行含义", "一次真实评价；保留参数名和值、输入向量、求解器result、目标值及完整原始评价JSON。"),
        ("超长字段", "超过Excel单元格长度上限时，在对应分卷的“长字段”工作表按记录号、运行ID、评价序号及原列名筛选，按分段序号拼接。"),
        ("任务与算法设置", "另见上一文件夹“任务与运行配置.xlsx”；按任务ID或运行ID与这里关联。"),
        ("原始来源", "每次运行独立的 trajectory.json；原始结果、数据库及原事件卷均未改动。"),
        ("范围", "统一数据库的静态已结束批次，不含正在写入的正式实验。"),
        ("数据层级", "同协议已审计、历史归档、单列旧批次和流程预检分别存放，不混作同预算对照。"),
    ]):
        info.write_row(row, 0, pair)
    directory = book.add_worksheet("分卷目录")
    directory.write_row(0, 0, ["数据层级", "输入输出卷", "评价行数"], heading)
    for col, width in enumerate([22, 55, 18]):
        directory.set_column(col, col, width)
    for row, (tier, name, count) in enumerate(volumes, 1):
        directory.write_row(row, 0, [TIERS[tier], name, count])
    directory.autofilter(0, 0, len(volumes), 2)
    sheet = book.add_worksheet("运行定位")
    columns = ["记录号", "数据层级", "问题族", "批次", "任务ID", "运行ID",
               "算法", "种子", "完整评价数", "原汇总评价数", "输入输出卷"]
    sheet.write_row(0, 0, columns, heading)
    sheet.freeze_panes(1, 0)
    for col, width in enumerate([14, 19, 31, 77, 52, 44, 20, 9, 17, 18, 70]):
        sheet.set_column(col, col, width)
    for row, record in enumerate(runs, 1):
        record_id, family, experiment, task, run_id, algo, seed, tier, expected = record
        key = (experiment, run_id)
        values = (record_id, TIERS[tier], family, experiment, task, run_id, algo,
                  seed, counts[key], expected, ", ".join(sorted(locations[key])))
        for col, value in enumerate(values):
            write(sheet, row, col, value)
    sheet.autofilter(0, 0, len(runs), len(columns) - 1)
    book.close()
    with zipfile.ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise IOError("Damaged input/output index")
    os.rename(temporary, final)


def export(database, output, limit=500_000):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    if not 1 <= limit <= 1_048_574:
        raise ValueError("Invalid Excel rows per volume")
    conn = sqlite3.connect(f"file:{database.resolve()}?mode=ro", uri=True)
    runs = list(conn.execute(
        "SELECT id,problem_family,experiment,instance_id,run_id,optimizer,"
        "seed,quality_tier,num_evals FROM runs ORDER BY id"
    ))
    conn.close()
    sources = artifacts({r[2] for r in runs})
    absent = [(r[2], r[4]) for r in runs if (r[2], r[4]) not in sources
              or not sources[(r[2], r[4])].is_file()]
    if absent:
        raise FileNotFoundError(f"Missing full trajectories: {absent[:5]}")
    output.mkdir()
    groups = defaultdict(list)
    for record in runs:
        groups[record[7]].append(record)
    counts = Counter()
    locations = defaultdict(set)
    volumes = []
    overflow_totals = Counter()
    for tier in TIERS:
        book = sheet = overflow = temporary = final = None
        row_count = volume_number = 0
        overflow_state = {"rows": 0, "fields": 0}
        for record in groups[tier]:
            key = (record[2], record[4])
            path = sources[key]
            before = path.stat()
            steps = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(steps, list):
                raise ValueError(f"Unexpected trajectory data: {path}")
            for index, step in enumerate(steps, 1):
                if book is None or row_count >= limit:
                    if book is not None:
                        finish_volume(book, sheet, temporary, final, row_count)
                        volumes.append((tier, final.name, row_count))
                        overflow_totals["fields"] += overflow_state["fields"]
                        overflow_totals["parts"] += overflow_state["rows"]
                        print(f"{final.name}: {row_count:,} evaluations", flush=True)
                    volume_number += 1
                    book, sheet, overflow, temporary, final = begin_volume(output, tier, volume_number)
                    row_count = 0
                    overflow_state = {"rows": 0, "fields": 0}
                write_step(sheet, overflow, overflow_state, row_count + 1, record, step, index, path)
                row_count += 1
                counts[key] += 1
                locations[key].add(final.name)
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise IOError(f"Trajectory changed while exporting: {path}")
        if book is not None:
            finish_volume(book, sheet, temporary, final, row_count)
            volumes.append((tier, final.name, row_count))
            overflow_totals["fields"] += overflow_state["fields"]
            overflow_totals["parts"] += overflow_state["rows"]
            print(f"{final.name}: {row_count:,} evaluations", flush=True)
    make_index(output, runs, locations, counts, volumes)
    report = {
        "run_count": len(runs),
        "runs_with_artifacts": len(runs) - len(absent),
        "runs_with_zero_evaluations": sum(counts[(r[2], r[4])] == 0 for r in runs),
        "evaluation_rows": sum(v[2] for v in volumes),
        "long_fields": overflow_totals["fields"],
        "long_field_parts": overflow_totals["parts"],
        "summary_count_discrepancies": sum(
            r[8] is not None and r[8] != counts[(r[2], r[4])] for r in runs
        ),
        "volumes": [{"tier": tier, "file": name, "evaluations": n} for tier, name, n in volumes],
    }
    (output / "导出核对.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DATABASE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--limit", type=int, default=500_000)
    args = parser.parse_args()
    export(args.database, args.output, args.limit)
