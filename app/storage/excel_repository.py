# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\storage\excel_repository.py
"""Excel workbook implementation of the repository (openpyxl).

Design for a single user on one laptop:

* **Atomic writes.** Each ``write`` loads the workbook, applies all inserts/updates, saves to
  a temporary file in the same folder and swaps it in with ``os.replace``. A crash or error
  part-way leaves the original file untouched.
* **Backups.** Before every write the current file is copied to ``data/backups/``; the newest
  ``keep_backups`` copies are kept.
* **Excel lock detection.** While Excel has the workbook open it creates an owner file
  ``~$xai_store.xlsx`` and Windows refuses to replace the file. Both are detected and raised as
  ``WorkbookLockedError`` ("Close xai_store.xlsx in Excel and retry"); nothing is written.
* **Concurrency.** A process-level lock serialises writes. This assumes one server process
  (one Uvicorn worker) is the only writer. More users or processes -> use SQLite.
* **Types.** ID columns are written as text (number format "@") so Excel never turns
  "0012" into 12 or a UUID into a date; timestamps are ISO-8601 text.
* **Size.** Every write rewrites the whole file, so write time grows with the row count.
  Beyond roughly 10,000 rows in ``explanation_values`` (about 1,250 predictions), switch to a
  SQLite repository.
"""

from __future__ import annotations

import logging
import os
import shutil
import threading
import uuid
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils.exceptions import InvalidFileException

from app.storage.base import (
    BaseRepository,
    Row,
    StorageError,
    UnknownSheetError,
    WorkbookCorruptError,
    WorkbookLockedError,
)
from app.storage.workbook_schema import SHEETS, SheetSpec

logger = logging.getLogger(__name__)

README_SHEET = "README"
HEADER_FONT = Font(bold=True, color="FFFFFF")
HEADER_FILL = PatternFill("solid", fgColor="1F3B63")


class ExcelRepository(BaseRepository):
    def __init__(self, path: Path, backup_dir: Path | None = None, keep_backups: int = 10, disclaimer: str = ""):
        self.path = Path(path)
        self.backup_dir = Path(backup_dir) if backup_dir else self.path.parent / "backups"
        self.keep_backups = keep_backups
        self.disclaimer = disclaimer
        self._lock = threading.RLock()
        self._cache: tuple[tuple[float, int], dict[str, list[Row]]] | None = None

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    @property
    def owner_file(self) -> Path:
        return self.path.with_name("~$" + self.path.name)

    def _locked_error(self) -> WorkbookLockedError:
        return WorkbookLockedError(f"Close {self.path.name} in Excel and retry.")

    def _check_not_open(self) -> None:
        if self.owner_file.exists():
            raise self._locked_error()

    @staticmethod
    def _spec(sheet: str) -> SheetSpec:
        if sheet not in SHEETS:
            raise UnknownSheetError(f"Unknown sheet '{sheet}'")
        return SHEETS[sheet]

    @staticmethod
    def _cell_value(spec: SheetSpec, column: str, value: Any) -> Any:
        if value is None:
            return None
        if column in spec.text_columns:
            return str(value)
        if hasattr(value, "item"):  # numpy scalar
            value = value.item()
        if isinstance(value, float) and value != value:  # NaN -> empty cell
            return None
        return value

    def _load(self):
        try:
            return load_workbook(self.path)
        except PermissionError as exc:
            raise self._locked_error() from exc
        except (zipfile.BadZipFile, InvalidFileException, KeyError, OSError) as exc:
            raise WorkbookCorruptError(
                f"{self.path.name} cannot be read ({type(exc).__name__}). Restore the newest copy from "
                f"{self.backup_dir} or delete the file to start empty."
            ) from exc

    def _style_header(self, ws, spec: SheetSpec) -> None:
        for idx, column in enumerate(spec.columns, start=1):
            cell = ws.cell(row=1, column=idx, value=column)
            cell.font, cell.fill = HEADER_FONT, HEADER_FILL
            ws.column_dimensions[cell.column_letter].width = max(12, min(40, len(column) + 4))
        ws.freeze_panes = "A2"

    def _save_atomically(self, wb) -> None:
        tmp = self.path.with_name(f".{self.path.stem}.{uuid.uuid4().hex}.tmp.xlsx")
        try:
            wb.save(tmp)
            if self.path.exists():
                self._backup()
            try:
                os.replace(tmp, self.path)
            except PermissionError as exc:
                raise self._locked_error() from exc
        finally:
            if tmp.exists():
                tmp.unlink()
        self._cache = None

    def _backup(self) -> None:
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        shutil.copy2(self.path, self.backup_dir / f"{self.path.stem}_{stamp}{self.path.suffix}")
        backups = sorted(self.backup_dir.glob(f"{self.path.stem}_*{self.path.suffix}"))
        for old in backups[: -self.keep_backups]:
            old.unlink(missing_ok=True)

    # ------------------------------------------------------------------ #
    # BaseRepository
    # ------------------------------------------------------------------ #
    def initialise(self) -> None:
        """Create the workbook, or add any sheets/columns missing from an older version."""
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if not self.path.exists():
                wb = Workbook()
                wb.remove(wb.active)
                readme = wb.create_sheet(README_SHEET)
                readme["A1"] = "Explainable AI for Diabetes Risk Prediction - data store"
                readme["A1"].font = Font(bold=True, size=13)
                readme["A3"] = self.disclaimer
                readme["A4"] = "Each sheet is a table: row 1 is the header, the first column is the primary key."
                readme["A5"] = "Close this file in Excel while the application is running, or saving will fail."
                readme["A6"] = "Synthetic patient identifiers only. This file is unencrypted: keep it on this laptop."
                readme.column_dimensions["A"].width = 110
                for spec in SHEETS.values():
                    self._style_header(wb.create_sheet(spec.name), spec)
                self._save_atomically(wb)
                logger.info("Created workbook %s", self.path)
                return
            self._check_not_open()
            wb = self._load()
            changed = False
            for spec in SHEETS.values():
                if spec.name not in wb.sheetnames:
                    self._style_header(wb.create_sheet(spec.name), spec)
                    changed = True
                    continue
                ws = wb[spec.name]
                header = [c.value for c in ws[1]]
                for column in spec.columns:
                    if column not in header:
                        cell = ws.cell(row=1, column=len(header) + 1, value=column)
                        cell.font, cell.fill = HEADER_FONT, HEADER_FILL
                        header.append(column)
                        changed = True
            if changed:
                self._save_atomically(wb)
                logger.info("Upgraded workbook schema in %s", self.path)

    def write(self, add: dict[str, list[Row]] | None = None, update: dict[str, dict[str, Row]] | None = None) -> None:
        add, update = add or {}, update or {}
        if not add and not update:
            return
        with self._lock:
            self._check_not_open()
            if not self.path.exists():
                self.initialise()
            wb = self._load()
            for sheet, rows in add.items():
                spec, ws = self._spec(sheet), wb[sheet]
                header = [c.value for c in ws[1]]
                for row in rows:
                    unknown = set(row) - set(header)
                    if unknown:
                        raise StorageError(f"Unknown columns for sheet '{sheet}': {sorted(unknown)}")
                    if not row.get(spec.key):
                        raise StorageError(f"Row for '{sheet}' has no primary key '{spec.key}'")
                    ws.append([self._cell_value(spec, col, row.get(col)) for col in header])
                    for idx, col in enumerate(header, start=1):
                        if col in spec.text_columns:
                            ws.cell(row=ws.max_row, column=idx).number_format = "@"
            for sheet, changes_by_key in update.items():
                spec, ws = self._spec(sheet), wb[sheet]
                header = [c.value for c in ws[1]]
                key_col = header.index(spec.key) + 1
                positions = {
                    str(ws.cell(row=r, column=key_col).value): r
                    for r in range(2, ws.max_row + 1)
                    if ws.cell(row=r, column=key_col).value is not None
                }
                for key, changes in changes_by_key.items():
                    if key not in positions:
                        raise StorageError(f"No row with {spec.key} = {key} in '{sheet}'")
                    for col, value in changes.items():
                        if col not in header:
                            raise StorageError(f"Unknown column '{col}' for sheet '{sheet}'")
                        ws.cell(
                            row=positions[key], column=header.index(col) + 1, value=self._cell_value(spec, col, value)
                        )
            self._save_atomically(wb)

    def _read_all(self) -> dict[str, list[Row]]:
        if not self.path.exists():
            return {name: [] for name in SHEETS}
        stat = self.path.stat()
        signature = (stat.st_mtime, stat.st_size)
        if self._cache and self._cache[0] == signature:
            return self._cache[1]
        try:
            wb = load_workbook(self.path, read_only=True, data_only=True)
        except PermissionError as exc:
            raise self._locked_error() from exc
        except (zipfile.BadZipFile, InvalidFileException, KeyError) as exc:
            raise WorkbookCorruptError(f"{self.path.name} cannot be read ({type(exc).__name__}).") from exc
        data: dict[str, list[Row]] = {}
        try:
            for name, spec in SHEETS.items():
                if name not in wb.sheetnames:
                    data[name] = []
                    continue
                rows = wb[name].iter_rows(values_only=True)
                header = list(next(rows, []))
                data[name] = [
                    {
                        col: (str(v) if v is not None and col in spec.text_columns else v)
                        for col, v in zip(header, values, strict=False)
                    }
                    for values in rows
                    if values and any(v is not None for v in values)
                ]
        finally:
            wb.close()
        self._cache = (signature, data)
        return data

    def list(
        self, sheet: str, filters: Row | None = None, limit: int | None = None, newest_first: bool = False
    ) -> list[Row]:
        self._spec(sheet)
        with self._lock:
            rows = self._read_all()[sheet]
        if filters:
            rows = [r for r in rows if all(r.get(k) == v for k, v in filters.items())]
        if newest_first:
            rows = rows[::-1]
        rows = [dict(r) for r in rows]
        return rows[:limit] if limit is not None else rows

    def counts(self) -> dict[str, int]:
        with self._lock:
            return {name: len(rows) for name, rows in self._read_all().items()}
