# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\storage\base.py
"""Repository interface. Services depend only on this, so the Excel backend can be swapped
for SQLite (or anything else) without changing service code."""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from typing import Any

Row = dict[str, Any]


class StorageError(Exception):
    """Base class for storage problems."""


class WorkbookLockedError(StorageError):
    """The workbook is open in another program (usually Excel) and cannot be written."""


class WorkbookCorruptError(StorageError):
    """The workbook exists but cannot be read."""


class UnknownSheetError(StorageError):
    """A sheet name that is not part of the schema."""


def new_id() -> str:
    return str(uuid.uuid4())


class BaseRepository(ABC):
    """Table-like access to entities. Every ``write`` is atomic: all changes or none."""

    @abstractmethod
    def initialise(self) -> None:
        """Create the store (all sheets/tables with headers) if it does not exist."""

    @abstractmethod
    def write(self, add: dict[str, list[Row]] | None = None, update: dict[str, dict[str, Row]] | None = None) -> None:
        """Apply several inserts and updates in one atomic operation.

        ``add``:    {sheet: [row, ...]}
        ``update``: {sheet: {primary_key_value: {column: new_value}}}
        """

    @abstractmethod
    def list(
        self, sheet: str, filters: Row | None = None, limit: int | None = None, newest_first: bool = False
    ) -> list[Row]:
        """Rows whose columns equal every value in ``filters``."""

    def get(self, sheet: str, key: str) -> Row | None:
        from app.storage.workbook_schema import SHEETS

        rows = self.list(sheet, {SHEETS[sheet].key: key}, limit=1)
        return rows[0] if rows else None

    def add(self, sheet: str, row: Row) -> str:
        from app.storage.workbook_schema import SHEETS

        key = SHEETS[sheet].key
        row = {key: new_id(), **row} if not row.get(key) else row
        self.write(add={sheet: [row]})
        return row[key]

    def update(self, sheet: str, key: str, changes: Row) -> None:
        self.write(update={sheet: {key: changes}})
