import csv
import json
import sqlite3
from pathlib import Path

from orchestrate_agent import DB_TABLES, OUTPUT_HEADER

ROOT = Path(__file__).resolve().parent.parent


def test_all_eight_databases_open_read_only_and_have_expected_table():
    for filename, table in DB_TABLES.items():
        path = ROOT / "dataset" / filename
        assert path.is_file(), filename
        with sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True) as conn:
            conn.execute("PRAGMA query_only=ON")
            assert conn.execute("SELECT count(*) FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()[0] == 1
            assert conn.execute("PRAGMA foreign_key_check").fetchall() == []


def test_case_scope_and_delivery_relationships_cover_all_requests():
    with (ROOT / "dataset" / "marketing_requests.csv").open(encoding="utf-8-sig", newline="") as f:
        requests = list(csv.DictReader(f))
    assert len(requests) == 500
    request_ids = {r["case_id"] for r in requests}
    with sqlite3.connect(f"file:{(ROOT/'dataset'/'case_scopes.sqlite').resolve().as_posix()}?mode=ro", uri=True) as scopes_db:
        scope_rows = scopes_db.execute("SELECT scope_id,case_id FROM case_scopes").fetchall()
    assert request_ids <= {case_id for _, case_id in scope_rows}
    scope_ids = {scope_id for scope_id, case_id in scope_rows if case_id in request_ids}
    with sqlite3.connect(f"file:{(ROOT/'dataset'/'delivery_report.sqlite').resolve().as_posix()}?mode=ro", uri=True) as delivery_db:
        delivery_scopes = {r[0] for r in delivery_db.execute("SELECT DISTINCT scope_id FROM delivery_report")}
    assert delivery_scopes <= {r[0] for r in scope_rows}
    assert scope_ids


def test_output_contract_case_coverage_budget_reconciliation_and_json():
    output = ROOT / "output.csv"
    assert output.is_file()
    with (ROOT / "dataset" / "marketing_requests.csv").open(encoding="utf-8-sig", newline="") as f:
        request_rows = list(csv.DictReader(f))
    request_ids = {r["case_id"] for r in request_rows}
    request_budgets = {r["case_id"]: float(r["budget_usd"]) for r in request_rows}
    with output.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == OUTPUT_HEADER
        rows = list(reader)
    assert len(rows) == 500
    assert len({r["case_id"] for r in rows}) == 500
    assert {r["case_id"] for r in rows} == request_ids
    for row in rows:
        allocations = json.loads(row["allocations_json"])
        assert isinstance(allocations, list)
        for col in OUTPUT_HEADER[3:7]:
            assert isinstance(json.loads(row[col]), list)
        allocated = sum(float(a["allocation_usd"]) for a in allocations)
        request_budget = request_budgets[row["case_id"]]
        assert abs(allocated + float(row["unallocated_budget_usd"]) - request_budget) < 0.011


def test_blank_template_remains_blank_with_official_header():
    template = ROOT / "dataset" / "output.csv"
    with template.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    assert rows == [OUTPUT_HEADER]
