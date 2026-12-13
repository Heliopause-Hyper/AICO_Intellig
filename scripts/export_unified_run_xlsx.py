"""Export the unified run snapshot into a filterable, read-only Excel workbook."""

import argparse
import json
import os
import sqlite3
import uuid
import zipfile
from pathlib import Path

import xlsxwriter


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = ROOT / "AICO_Intellig_统一运行库/aico_runs.sqlite"
DEFAULT_OUTPUT = ROOT / "AICO_Intellig_统一运行库/AICO_Intellig_运行数据_可筛选.xlsx"
QUALITY = {
    "audited_budget30": "同协议已审计",
    "historical_unreviewed": "历史归档",
    "excluded": "已隔离旧批次",
    "smoke_only": "流程预检",
}
ISSUES = {
    "over_budget": "评价次数超分配预算，待按旧协议核对",
    "missing_instance": "未匹配到本批次实例信息",
    "missing_summary": "缺少运行汇总",
    "penalty_objective": "目标值为惩罚哨兵值",
}


def header(sheet, labels, fmt, widths):
    sheet.write_row(0, 0, labels, fmt)
    sheet.freeze_panes(1, 0)
    for col, width in enumerate(widths):
        sheet.set_column(col, col, width)


def write_rows(sheet, cursor, start=1):
    count = 0
    for count, row in enumerate(cursor, start):
        for col, value in enumerate(row):
            if value is None:
                continue
            if isinstance(value, (int, float)):
                sheet.write_number(count, col, value)
            else:
                sheet.write_string(count, col, str(value))
    return count


def export(database, output):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing export: {output}")
    staging = output.with_name(f".{output.stem}.{uuid.uuid4().hex}.building.xlsx")
    conn = sqlite3.connect(f"file:{database.resolve()}?mode=ro", uri=True)
    workbook = xlsxwriter.Workbook(str(staging), {"constant_memory": True, "strings_to_urls": False})
    try:
        title = workbook.add_format({"bold": True, "font_size": 15, "font_color": "#17324D"})
        band = workbook.add_format({"bold": True, "bg_color": "#17324D", "font_color": "#FFFFFF"})
        label = workbook.add_format({"bold": True, "text_wrap": True})
        wrap = workbook.add_format({"text_wrap": True, "valign": "top"})
        number = workbook.add_format({"num_format": "#,##0"})
        overview = workbook.add_worksheet("先看这里")
        overview.set_column("A:A", 30)
        overview.set_column("B:B", 19)
        overview.set_column("C:C", 78)
        overview.write("A1", "AICO-Intellig 数据总览", title)
        overview.write_row("A3", ["指标", "数量", "说明"], band)
        totals = dict(conn.execute("SELECT quality_tier,COUNT(*) FROM runs GROUP BY quality_tier"))
        overall = sum(totals.values())
        task_count = conn.execute(
            "SELECT COUNT(DISTINCT instance_id) FROM runs WHERE quality_tier='audited_budget30'"
        ).fetchone()[0]
        main = [
            ("全部可筛选优化运行", overall, "各历史及已结束批次；一行是一种算法在一任务上的一次运行"),
            ("严格同协议运行", totals.get("audited_budget30", 0), "逆控制和障碍问题；9 算法 × 3 种子 × 540 任务"),
            ("严格同协议任务", task_count, "逆控制 180 道，障碍问题 360 道"),
            ("已通过流程预检", totals.get("smoke_only", 0), "热传导和 Black–Scholes 各 2 道任务，仅验证流程"),
            ("历史实验归档", totals.get("historical_unreviewed", 0), "不同实验协议，按来源批次筛选后使用"),
            ("旧批次单列", totals.get("excluded", 0), "已知不适合与本轮 30 次预算直接混合"),
            ("另存的格式异常行", conn.execute(
                "SELECT COUNT(*) FROM import_errors WHERE table_kind='run'"
            ).fetchone()[0], "源文件位置在“来源提示”，原始文本保留于导入前备份"),
        ]
        for rownum, (name, count, note) in enumerate(main, 3):
            overview.write(rownum, 0, name, label)
            overview.write_number(rownum, 1, count, number)
            overview.write(rownum, 2, note, wrap)
            overview.set_row(rownum, 28)
        overview.write("A13", "使用提示", title)
        notes = [
            "从“问题族汇总”看各族规模；在“批次汇总”区分不同预算和实验来源。",
            "“全部运行”支持筛选问题族、算法、种子、数据层级与优化器状态。157,137 行低于 Excel 单表上限。",
            "优化器状态“fail”不等于求解器失败：预算终止的运行也可能有有效最优值。",
            "正在生成的热传导、Black–Scholes 和二维对流正式批次未进入本静态快照。",
            "这是便于查看的导出文件；原始 JSONL、SQLite 数据库和校验备份均保持不变。",
        ]
        for rownum, note in enumerate(notes, 14):
            overview.merge_range(rownum, 0, rownum, 2, note, wrap)
            overview.set_row(rownum, 32)

        families = workbook.add_worksheet("问题族汇总")
        header(
            families,
            ["问题族", "数据层级", "优化运行数", "来源批次数", "本层任务ID数"],
            band, [39, 19, 18, 16, 19],
        )
        families_cursor = conn.execute(
            "SELECT COALESCE(problem_family,'(来源待核)'),quality_tier,COUNT(*),"
            "COUNT(DISTINCT experiment),COUNT(DISTINCT instance_id) FROM runs "
            "GROUP BY problem_family,quality_tier ORDER BY COUNT(*) DESC"
        )
        family_rows = 0
        for family_rows, (family, tier, runs, batches, tasks) in enumerate(families_cursor, 1):
            families.write_row(family_rows, 0, [family, QUALITY.get(tier, tier), runs, batches, tasks])
        families.autofilter(0, 0, family_rows, 4)

        batches = workbook.add_worksheet("批次汇总")
        header(
            batches,
            ["原始实验批次", "数据层级", "运行数", "任务ID数", "候选算法数", "随机种子数", "需留意的运行数"],
            band, [95, 19, 15, 15, 18, 17, 21],
        )
        batch_rows = 0
        cursor = conn.execute(
            "SELECT experiment,quality_tier,COUNT(*),COUNT(DISTINCT instance_id),"
            "COUNT(DISTINCT backend||':'||method),COUNT(DISTINCT seed),"
            "SUM(issue_flags <> '[]') FROM runs GROUP BY experiment,quality_tier ORDER BY COUNT(*) DESC"
        )
        for batch_rows, (path, tier, runs, tasks, methods, seeds, flagged) in enumerate(cursor, 1):
            batches.write_row(
                batch_rows, 0, [path, QUALITY.get(tier, tier), runs, tasks, methods, seeds, flagged]
            )
        batches.autofilter(0, 0, batch_rows, 6)

        details = workbook.add_worksheet("全部运行")
        headers = [
            "记录号", "问题族", "原始批次", "任务ID", "运行ID", "算法后端",
            "算法", "具体方法", "种子", "优化器状态", "终止原因", "分配评价上限",
            "实际评价次数", "最优目标值", "数据层级", "数据提示", "原始文件", "原始行号",
        ]
        header(
            details, headers, band,
            [12, 34, 86, 55, 40, 17, 18, 20, 10, 17, 24, 19, 19, 21, 19, 38, 90, 15],
        )
        cursor = conn.execute(
            "SELECT id,problem_family,experiment,instance_id,run_id,backend,optimizer,"
            "method,seed,run_status,termination_reason,assigned_budget_eval,num_evals,"
            "best_objective,quality_tier,issue_flags,source_path,source_line "
            "FROM runs ORDER BY id"
        )
        detail_rows = 0
        for detail_rows, row in enumerate(cursor, 1):
            values = list(row)
            values[1] = values[1] or "(来源待核)"
            values[14] = QUALITY.get(values[14], values[14])
            flags = json.loads(values[15])
            values[15] = "；".join(ISSUES.get(flag, flag) for flag in flags)
            for col, value in enumerate(values):
                if value is None:
                    continue
                if isinstance(value, (int, float)):
                    details.write_number(detail_rows, col, value)
                else:
                    details.write_string(detail_rows, col, str(value))
        if detail_rows != overall or detail_rows >= 1_048_576:
            raise ValueError(f"Unexpected Excel detail row count: {detail_rows}")
        details.autofilter(0, 0, detail_rows, len(headers) - 1)

        errors = workbook.add_worksheet("来源提示")
        header(errors, ["原始表", "原始文件", "原始行号", "导入提示"], band, [20, 96, 16, 74])
        error_rows = write_rows(
            errors,
            conn.execute(
                "SELECT table_kind,source_path,source_line,error FROM import_errors "
                "ORDER BY source_path,source_line"
            ),
        )
        errors.autofilter(0, 0, error_rows, 3)
    finally:
        workbook.close()
        conn.close()
    with zipfile.ZipFile(staging) as archive:
        damaged_member = archive.testzip()
        if damaged_member:
            raise IOError(f"Corrupted workbook member: {damaged_member}")
    os.replace(staging, output)
    print(f"Exported {detail_rows:,} runs to {output}; {family_rows} family rows, {batch_rows} batches")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DEFAULT_DB)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    export(args.database, args.output)
