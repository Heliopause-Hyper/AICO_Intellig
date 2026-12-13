import json
import sqlite3
import zipfile
from xml.etree import ElementTree

from scripts import export_full_io_xlsx as exporter


def test_complete_io_recovers_steps_from_independent_run_artifact(tmp_path, monkeypatch):
    monkeypatch.setattr(exporter, "REPO", tmp_path)
    experiment = "results/demo"
    base = tmp_path / experiment
    base.mkdir(parents=True)
    trajectory = base / "run_a" / "trajectory.json"
    trajectory.parent.mkdir()
    trajectory.write_text(json.dumps([
        {"params": {"u": 1.5}, "x_list": [1.5], "objective_raw": 4.2,
         "loss_value": 4.2, "result": {"pressure": 8.3, "success": True},
         "solver_status": "ok"},
        {"params": {"u": 2.0}, "x_list": [2.0], "objective_raw": 3.1,
         "loss_value": 3.1, "result": {"pressure": 5.7, "success": True},
         "solver_status": "ok"},
    ]))
    history = sqlite3.connect(base / "optimization_history.db")
    history.execute("CREATE TABLE optimization_records(run_id TEXT,trajectory_path TEXT)")
    history.execute("INSERT INTO optimization_records VALUES (?,?)", ("run-a", str(trajectory)))
    history.commit()
    history.close()
    database = tmp_path / "unified.sqlite"
    connection = sqlite3.connect(database)
    connection.execute(
        "CREATE TABLE runs(id INTEGER,problem_family TEXT,experiment TEXT,"
        "instance_id TEXT,run_id TEXT,optimizer TEXT,seed INTEGER,"
        "quality_tier TEXT,num_evals INTEGER)"
    )
    connection.execute(
        "INSERT INTO runs VALUES (1,'demo',?,'task-a','run-a','DE',0,'audited_budget30',2)",
        (experiment,),
    )
    connection.commit()
    connection.close()
    output = tmp_path / "export"
    exporter.export(database, output, limit=1)
    report = json.loads((output / "导出核对.json").read_text())
    assert report["runs_with_artifacts"] == 1
    assert report["evaluation_rows"] == 2
    assert [volume["evaluations"] for volume in report["volumes"]] == [1, 1]
    for volume in report["volumes"]:
        with zipfile.ZipFile(output / volume["file"]) as archive:
            assert archive.testzip() is None
            sheet = ElementTree.fromstring(archive.read("xl/worksheets/sheet1.xml"))
            assert len(sheet.findall(".//{*}sheetData/{*}row")) == 2
            assert "pressure" in archive.read("xl/worksheets/sheet1.xml").decode()
    with zipfile.ZipFile(output / "先看这里_完整输入输出索引.xlsx") as archive:
        assert archive.testzip() is None


def test_long_solver_result_is_preserved_in_extra_sheet(tmp_path, monkeypatch):
    monkeypatch.setattr(exporter, "REPO", tmp_path)
    base = tmp_path / "results/demo"
    base.mkdir(parents=True)
    source = base / "trajectory.json"
    payload = "a" * 40000
    source.write_text(json.dumps([{
        "params": {"u": 1}, "result": {"field": payload}, "objective_raw": 2,
    }]))
    history = sqlite3.connect(base / "optimization_history.db")
    history.execute("CREATE TABLE optimization_records(run_id TEXT,trajectory_path TEXT)")
    history.execute("INSERT INTO optimization_records VALUES (?,?)", ("run-a", str(source)))
    history.commit()
    history.close()
    database = tmp_path / "unified.sqlite"
    connection = sqlite3.connect(database)
    connection.execute(
        "CREATE TABLE runs(id INTEGER,problem_family TEXT,experiment TEXT,"
        "instance_id TEXT,run_id TEXT,optimizer TEXT,seed INTEGER,"
        "quality_tier TEXT,num_evals INTEGER)"
    )
    connection.execute(
        "INSERT INTO runs VALUES (1,'demo','results/demo','task-a','run-a','DE',"
        "0,'audited_budget30',1)"
    )
    connection.commit()
    connection.close()
    output = tmp_path / "export"
    exporter.export(database, output)
    report = json.loads((output / "导出核对.json").read_text())
    assert report["long_fields"] == 2  # result and complete evaluation JSON
    with zipfile.ZipFile(output / report["volumes"][0]["file"]) as archive:
        rows = ElementTree.fromstring(archive.read("xl/worksheets/sheet2.xml"))
        parts = [
            "".join(cell.itertext())
            for cell in rows.findall(".//{*}sheetData/{*}row/{*}c")
            if cell.attrib["r"].startswith("G") and cell.attrib["r"] != "G1"
        ]
        assert payload in "".join(parts)
