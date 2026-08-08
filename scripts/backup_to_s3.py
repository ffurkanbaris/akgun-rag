"""Create a verified stack backup and upload it through Restic to S3-compatible storage.

Required environment variables are RESTIC_REPOSITORY and RESTIC_PASSWORD. Supply
S3 credentials/endpoint using Restic's standard AWS_* variables in backup.env.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    required = ("RESTIC_REPOSITORY", "RESTIC_PASSWORD")
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        raise SystemExit(f"Missing backup configuration: {', '.join(missing)}")
    subprocess.run([sys.executable, "scripts/backup_stack.py"], cwd=ROOT, check=True)
    subprocess.run(["restic", "backup", "backups"], cwd=ROOT, check=True)
    subprocess.run(
        ["restic", "forget", "--keep-daily", "30", "--keep-monthly", "12", "--prune"],
        cwd=ROOT,
        check=True,
    )


if __name__ == "__main__":
    main()
