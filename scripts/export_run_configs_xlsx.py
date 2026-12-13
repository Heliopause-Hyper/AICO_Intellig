"""Export task and optimizer configuration records alongside trajectory volumes."""

import argparse
import os
import sqlite3
import zipfile
from pathlib import Path

import xlsxwriter


ROOT = Path(__file__).resolve().parents[2]
DATABASE = ROOT / "AICO_Intellig_统一运行库/aico_runs.sqlite"
OUTPUT = ROOT / "AICO_Intellig_完整轨迹_20261112/任务与运行配置.xlsx"


def write_table(book, name, headers, cursor, widths):
    sheet = book.add_worksheet(name)
    title = book.add_format({"bold": True, "bg_color": "#17324D", "font_color": "white"})
    sheet.write_row(0, 0, headers, title)
    sheet.freeze_panes(1, 0)
    for col, width in enumerate(widths):
        sheet.set_column(col, col, width)
    count = 0
    for count, values in enumerate(cursor, 1):
        for col, value in enumerate(values):
            if value is None:
                continue
            if isinstance(value, (int, float)):
                sheet.write_number(count, col, value)
            else:
                sheet.write_string(count, col, str(value))
    sheet.autofilter(0, 0, count, len(headers) - 1)
    return count


def export(database, output):
    temporary = output.with_name(f".{output.name}.building")
    if output.exists() or temporary.exists():
        raise FileExistsError(output)
    conn = sqlite3.connect(f"file:{database.resolve()}?mode=ro", uri=True)
    book = xlsxwriter.Workbook(
        str(temporary), {"constant_memory": True, "strings_to_urls": False}
    )
    try:
        run_rows = write_table(
            book, "运行配置",
            ["记录号", "批次", "任务ID", "运行ID", "算法", "种子", "评价预算",
             "运行状态", "原始运行配置JSON", "原始文件", "原始行号"],
            conn.execute(
                "SELECT id,experiment,instance_id,run_id,optimizer,seed,"
                "assigned_budget_eval,run_status,raw_json,source_path,source_line "
                "FROM runs ORDER BY id"
            ),
            [13, 80, 55, 43, 20, 9, 16, 16, 95, 91, 14],
        )
        task_rows = write_table(
            book, "任务输入",
            ["实例记录号", "批次", "任务ID", "问题族", "任务类型", "目标类型",
             "变量维数", "原始任务配置JSON", "原始文件", "原始行号"],
            conn.execute(
                "SELECT id,experiment,instance_id,problem_family,task_type,"
                "objective_type,decision_dim,raw_json,source_path,source_line "
                "FROM instances ORDER BY id"
            ),
            [16, 80, 55, 30, 24, 30, 14, 105, 91, 14],
        )
    finally:
        book.close()
        conn.close()
    with zipfile.ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise IOError("Corrupt task and run configurations workbook")
    os.rename(temporary, output)
    print(f"Exported {run_rows:,} run configurations and {task_rows:,} task records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DATABASE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    options = parser.parse_args()
    export(options.database, options.output)
