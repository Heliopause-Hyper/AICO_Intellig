import json
import sqlite3
import zipfile
from pathlib import Path
from xml.etree import ElementTree

from scripts import export_run_trajectories_xlsx as exporter


def test_export_keeps_steps_and_locates_runs_across_volumes(tmp_path, monkeypatch):
    monkeypatch.setattr(exporter, "REPO", tmp_path)
    experiment = "results/example"
    source = tmp_path / experiment / "iteration_event.jsonl"
    source.parent.mkdir(parents=True)
    events = [
        {"run_id": "run-a", "eval_id": "a1", "eval_index": 1,
         "x_json": [1.2, 3.4], "objective_raw": 8.5, "solver_status": "ok"},
        {"run_id": "run-a", "eval_id": "a2", "eval_index": 2,
         "x_json": [2.2, 4.4], "objective_raw": 5.5, "solver_status": "ok"},
        {"run_id": "run-b", "eval_id": "b1", "eval_index": 1,
         "x_json": [0.5], "objective_raw": 9.5, "solver_status": "fail"},
    ]
    source.write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )
    database = tmp_path / "runs.sqlite"
    connection = sqlite3.connect(database)
    connection.execute(
        "CREATE TABLE runs (id INTEGER,problem_family TEXT,experiment TEXT,"
        "instance_id TEXT,run_id TEXT,backend TEXT,optimizer TEXT,seed INTEGER,"
        "quality_tier TEXT,num_evals INTEGER)"
    )
    connection.executemany(
        "INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?)",
        [
            (1, "demo", experiment, "task-1", "run-a", "SciPy", "DE", 0,
             "audited_budget30", 2),
            (2, "demo", experiment, "task-1", "run-b", "SciPy", "DE", 1,
             "audited_budget30", 1),
        ],
    )
    connection.commit()
    connection.close()
    output = tmp_path / "export"
    exporter.export(database, output, limit=2)
    report = json.loads((output / "导出核对.json").read_text())
    assert report["event_rows"] == 3
    assert report["runs_with_events"] == 2
    assert [volume["events"] for volume in report["volumes"]] == [2, 1]
    for volume in report["volumes"]:
        with zipfile.ZipFile(output / volume["file"]) as archive:
            assert archive.testzip() is None
            sheet = ElementTree.fromstring(archive.read("xl/worksheets/sheet1.xml"))
            rows = sheet.findall(".//{*}sheetData/{*}row")
            assert len(rows) == volume["events"] + 1
    with zipfile.ZipFile(output / "先看这里_运行定位索引.xlsx") as archive:
        assert archive.testzip() is None
        sheet = ElementTree.fromstring(archive.read("xl/worksheets/sheet3.xml"))
        assert len(sheet.findall(".//{*}sheetData/{*}row")) == 3
