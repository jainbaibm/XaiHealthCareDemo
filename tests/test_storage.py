# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\tests\test_storage.py
"""Excel repository: creation, keys stored as text, atomic writes, Excel lock, backups, schema upgrade."""

from __future__ import annotations

import pytest
from openpyxl import load_workbook

from app.storage.base import StorageError, UnknownSheetError, WorkbookLockedError
from app.storage.excel_repository import ExcelRepository
from app.storage.workbook_schema import SHEETS


@pytest.fixture()
def repo(tmp_path) -> ExcelRepository:
    r = ExcelRepository(tmp_path / "xai_store.xlsx", keep_backups=3, disclaimer="Research demonstration only.")
    r.initialise()
    return r


def test_workbook_created_with_every_sheet_and_header(repo):
    wb = load_workbook(repo.path)
    assert wb.sheetnames == ["README", *SHEETS]
    for name, spec in SHEETS.items():
        assert [c.value for c in wb[name][1]] == spec.columns
    assert "Research demonstration only." in wb["README"]["A3"].value


def test_add_get_list_update_and_ids_stay_text(repo):
    key = repo.add("users", {"user_id": "0012", "username": "demo", "role": "demo"})
    generated = repo.add("users", {"username": "researcher", "role": "researcher"})
    assert key == "0012" and len(generated) == 36
    assert repo.get("users", "0012")["user_id"] == "0012", "leading zeros must survive"
    repo.update("users", "0012", {"role": "researcher"})
    assert [u["username"] for u in repo.list("users", {"role": "researcher"})] == ["demo", "researcher"]
    assert repo.list("users", newest_first=True, limit=1)[0]["username"] == "researcher"
    assert repo.get("users", "missing") is None


def test_failed_write_changes_nothing(repo):
    before = repo.path.read_bytes()
    with pytest.raises(StorageError):
        repo.write(
            add={"users": [{"user_id": "1", "username": "ok"}], "predictions": [{"prediction_id": "p", "bogus": 1}]}
        )
    assert repo.path.read_bytes() == before
    assert repo.list("users") == []
    with pytest.raises(StorageError):
        repo.update("users", "does-not-exist", {"role": "x"})
    with pytest.raises(UnknownSheetError):
        repo.list("patients")


def test_open_in_excel_is_detected_and_nothing_written(repo):
    owner = repo.owner_file
    owner.write_text("lock")
    with pytest.raises(WorkbookLockedError, match="Close xai_store.xlsx in Excel"):
        repo.add("users", {"username": "x"})
    owner.unlink()
    repo.add("users", {"username": "x"})
    assert len(repo.list("users")) == 1


def test_backups_are_rotated(repo):
    for i in range(5):
        repo.add("users", {"username": f"u{i}"})
    assert len(list((repo.path.parent / "backups").glob("*.xlsx"))) == 3


def test_missing_sheet_and_column_are_added_on_start(repo):
    wb = load_workbook(repo.path)
    del wb["experiments"]
    wb["users"].delete_cols(5)
    wb.save(repo.path)
    repo.initialise()
    wb = load_workbook(repo.path)
    assert "experiments" in wb.sheetnames
    assert "created_at" in [c.value for c in wb["users"][1]]
