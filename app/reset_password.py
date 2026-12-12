# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\reset_password.py
"""Set a new password for an account. Run:  .venv\\Scripts\\python.exe -m app.reset_password researcher

The password is typed without echo and stored only as a PBKDF2 hash in the users sheet.
Close the workbook in Excel first. Signed-in sessions stay valid until they expire (8 h).
"""

from __future__ import annotations

import argparse
import getpass

from app.api.deps import get_repository
from app.services.auth_service import ROLES, set_password
from app.storage.base import StorageError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Set a new password for a sign-in account.")
    parser.add_argument("username", choices=ROLES)
    args = parser.parse_args(argv)
    first = getpass.getpass(f"New password for {args.username}: ")
    if first != getpass.getpass("Repeat it: "):
        print("The two entries differ; nothing changed.")
        return 1
    try:
        set_password(get_repository(), args.username, first)
    except (ValueError, KeyError, StorageError) as exc:
        print(f"Not changed: {exc}")
        return 1
    print(f"Password for {args.username} updated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
