"""Export every recorded evaluation for the unified run snapshot to Excel volumes."""

import argparse
import json
import os
import sqlite3
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import xlsxwriter


REPO = Path(__file__).resolve().parents[1]
ROOT = REPO.parent
DATABASE = ROOT / "AICO_Intellig_统一运行库/aico_runs.sqlite"
OUTPUT = ROOT / "AICO_Intellig_完整轨迹_20261112"
LIMIT = 500_000
TIERS = {
    "audited_budget30": "同协议已审计",
    "historical_unreviewed": "历史归档",
    "excluded": "单列旧批次",
    "smoke_only": "流程预检",
}
HEADERS = [
    "运行记录号", "问题族", "批次", "任务ID", "运行ID", "后端", "优化算法", "种子",
    "评价序号", "输入参数x(JSON)", "原始目标值", "损失值", "得分", "约束违反量",
    "可行", "求解状态", "单次用时(秒)", "累计用时(秒)", "刷新最优", "刷新可行最优",
    "事件ID", "原始事件文件", "原始行号", "原始事件JSON",
]


def add_text(sheet, row, col, value):
    if value is not None:
        sheet.write_string(row, col, str(value))


def add_value(sheet, row, col, value):
    if value is None:
        return
    if isinstance(value, bool):
        sheet.write_boolean(row, col, value)
    elif isinstance(value, (int, float)):
        sheet.write_number(row, col, value)
    else:
        add_text(sheet, row, col, value)


def event_files(experiment):
    base = REPO / experiment
    paths = sorted(base.glob("shard_*/iteration_event.jsonl"))
    if not paths and (base / "iteration_event.jsonl").is_file():
        paths = [base / "iteration_event.jsonl"]
    if not paths:
        raise FileNotFoundError(f"No trajectory for {experiment}")
    return paths


def new_volume(output, tier, index):
    name = f"{TIERS[tier]}_轨迹_{index:02d}.xlsx"
    final = output / name
    temporary = output / f".{name}.building"
    if final.exists() or temporary.exists():
        raise FileExistsError(final)
    book = xlsxwriter.Workbook(
        str(temporary), {"constant_memory": True, "strings_to_urls": False}
    )
    sheet = book.add_worksheet("逐次输入输出")
    heading = book.add_format({"bold": True, "bg_color": "#17324D", "font_color": "white"})
    sheet.write_row(0, 0, HEADERS, heading)
    sheet.freeze_panes(1, 0)
    for col, width in enumerate(
        [14, 30, 65, 48, 40, 15, 20, 9, 12, 45, 19, 19, 19, 19,
         10, 15, 18, 18, 12, 15, 48, 84, 12, 100]
    ):
        sheet.set_column(col, col, width)
    return book, sheet, temporary, final


def finish_volume(book, sheet, temporary, final, rows):
    sheet.autofilter(0, 0, rows, len(HEADERS) - 1)
    book.close()
    with zipfile.ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise IOError(f"Corrupt workbook: {temporary}")
    if final.exists():
        raise FileExistsError(final)
    os.rename(temporary, final)


def write_event(sheet, row, event, meta, source, line_no, original):
    run_id = event.get("run_id")
    fixed = (
        (meta[0], meta[1], meta[2], meta[3], run_id, meta[4], meta[5], meta[6])
        if meta else (None, None, None, None, run_id, None, None, None)
    )
    for col, value in enumerate(fixed):
        add_value(sheet, row, col, value)
    vector = event.get("x_json")
    values = (
        event.get("eval_index"),
        json.dumps(vector, ensure_ascii=False) if vector is not None else None,
        event.get("objective_raw"),
        event.get("loss_value"),
        event.get("score_value"),
        event.get("constraint_violation_total"),
        event.get("feasible_flag"),
        event.get("solver_status"),
        event.get("eval_time_sec"),
        event.get("walltime_from_start_sec"),
        event.get("is_new_best"),
        event.get("is_new_best_feasible"),
        event.get("eval_id"),
        str(source.relative_to(REPO)),
        line_no,
        original.rstrip("\n"),
    )
    for col, value in enumerate(values, 8):
        add_value(sheet, row, col, value)


def make_index(output, volumes, runs, counts, locations, errors):
    final = output / "先看这里_运行定位索引.xlsx"
    temporary = output / ".先看这里_运行定位索引.xlsx.building"
    book = xlsxwriter.Workbook(str(temporary), {"constant_memory": True, "strings_to_urls": False})
    heading = book.add_format({"bold": True, "bg_color": "#17324D", "font_color": "white"})
    intro = book.add_worksheet("说明")
    intro.set_column("A:A", 32)
    intro.set_column("B:B", 105)
    notes = [
        ("使用方法", "先在“运行定位”按运行ID筛选，再打开“轨迹文件”列对应的 Excel，按同一运行ID筛选；评价序号给出每步顺序。"),
        ("数据口径", "一次优化运行由多次评价构成。轨迹行逐条保留输入参数、目标值、求解状态及原始事件JSON。"),
        ("来源", "与原统一 SQLite 快照相同的已结束批次；只读取原始 iteration_event.jsonl，不改动原文件。"),
        ("范围", "运行中的新正式批次没有进入静态快照。未匹配到运行记录的事件也保留于轨迹文件并单列数量。"),
        ("输出含义", "目标值和得分是本项目记录的标量输出；完整仿真场、二进制产物不在逐次事件表中。"),
        ("定位", "运行ID+批次唯一；运行记录号对应之前的“全部运行”工作表。"),
    ]
    for row, pair in enumerate(notes):
        intro.write_row(row, 0, pair)
    summary = book.add_worksheet("分卷目录")
    summary.write_row(0, 0, ["数据层级", "轨迹文件", "事件行数"], heading)
    summary.set_column("A:A", 22)
    summary.set_column("B:B", 48)
    summary.set_column("C:C", 18)
    for row, (tier, filename, number) in enumerate(volumes, 1):
        summary.write_row(row, 0, [TIERS[tier], filename, number])
    summary.autofilter(0, 0, len(volumes), 2)
    index = book.add_worksheet("运行定位")
    columns = ["记录号", "数据层级", "问题族", "批次", "任务ID", "运行ID",
               "算法", "种子", "记录评价数", "原汇总评价数", "轨迹文件"]
    index.write_row(0, 0, columns, heading)
    index.freeze_panes(1, 0)
    for col, width in enumerate([14, 19, 31, 76, 48, 42, 21, 9, 17, 18, 69]):
        index.set_column(col, col, width)
    for row, (key, meta) in enumerate(runs.items(), 1):
        tier = meta[7]
        fields = (
            meta[0], TIERS[tier], meta[1], meta[2], meta[3], key[1], meta[5],
            meta[6], counts[key], meta[8], ", ".join(sorted(locations[key])),
        )
        for col, value in enumerate(fields):
            add_value(index, row, col, value)
    index.autofilter(0, 0, len(runs), len(columns) - 1)
    issues = book.add_worksheet("来源提示")
    issues.write_row(0, 0, ["原始文件", "行号", "提示"], heading)
    issues.set_column("A:A", 95)
    issues.set_column("B:B", 14)
    issues.set_column("C:C", 85)
    for row, error in enumerate(errors, 1):
        for col, value in enumerate(error):
            add_value(issues, row, col, value)
    book.close()
    with zipfile.ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise IOError("Corrupt trajectory index")
    os.rename(temporary, final)


def export(database, output, limit=LIMIT):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing folder: {output}")
    if not 1 <= limit <= 1_048_574:
        raise ValueError("Volume size exceeds Excel worksheet limits")
    conn = sqlite3.connect(f"file:{database.resolve()}?mode=ro", uri=True)
    runs = {}
    groups = defaultdict(list)
    for record in conn.execute(
        "SELECT id,problem_family,experiment,instance_id,run_id,backend,optimizer,"
        "seed,quality_tier,num_evals FROM runs ORDER BY id"
    ):
        record_id, family, experiment, instance, run_id, backend, optimizer, seed, tier, evals = record
        key = (experiment, run_id)
        if key in runs:
            raise ValueError(f"Duplicate run key: {key}")
        runs[key] = (record_id, family, experiment, instance, backend, optimizer, seed, tier, evals)
        groups[tier].append(experiment)
    conn.close()
    output.mkdir()
    counts = Counter()
    locations = defaultdict(set)
    volumes = []
    errors = []
    unmatched = 0
    for tier in TIERS:
        book = sheet = temporary = final = None
        rows = 0
        index = 0
        for experiment in sorted(set(groups[tier])):
            for source in event_files(experiment):
                before = source.stat()
                relative = str(source.relative_to(REPO))
                with source.open(encoding="utf-8") as stream:
                    for line_no, raw in enumerate(stream, 1):
                        if not raw.strip():
                            continue
                        try:
                            event = json.loads(raw)
                        except (ValueError, UnicodeError) as exc:
                            errors.append((relative, line_no, str(exc)))
                            continue
                        key = (experiment, event.get("run_id"))
                        meta = runs.get(key)
                        if book is None or rows >= limit:
                            if book is not None:
                                finish_volume(book, sheet, temporary, final, rows)
                                volumes.append((tier, final.name, rows))
                                print(f"{final.name}: {rows:,} evaluations", flush=True)
                            index += 1
                            book, sheet, temporary, final = new_volume(output, tier, index)
                            rows = 0
                        write_event(sheet, rows + 1, event, meta, source, line_no, raw)
                        rows += 1
                        if meta:
                            counts[key] += 1
                            locations[key].add(final.name)
                        else:
                            unmatched += 1
                after = source.stat()
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise IOError(f"Trajectory changed while exporting: {relative}")
        if book is not None:
            finish_volume(book, sheet, temporary, final, rows)
            volumes.append((tier, final.name, rows))
            print(f"{final.name}: {rows:,} evaluations", flush=True)
    make_index(output, volumes, runs, counts, locations, errors)
    coverage = Counter(runs[key][7] for key in counts)
    mismatched = sum(
        1 for key, meta in runs.items()
        if meta[8] is not None and counts[key] != meta[8]
    )
    report = {
        "database": str(database),
        "event_rows": sum(volume[2] for volume in volumes),
        "runs_in_database": len(runs),
        "runs_with_events": len(counts),
        "runs_with_events_by_tier": dict(coverage),
        "runs_without_events": len(runs) - len(counts),
        "runs_with_count_difference_from_summary": mismatched,
        "unmatched_events": unmatched,
        "unreadable_events": len(errors),
        "volumes": [{"tier": tier, "file": name, "events": n} for tier, name, n in volumes],
    }
    (output / "导出核对.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DATABASE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--limit", type=int, default=LIMIT)
    options = parser.parse_args()
    export(options.database, options.output, options.limit)
