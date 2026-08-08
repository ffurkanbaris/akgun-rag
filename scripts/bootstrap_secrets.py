"""Generate local deployment secrets and rotate the existing PostgreSQL role.

Secrets are written to the git-ignored .env file and are never printed.
"""

from __future__ import annotations

import os
import secrets
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT / ".env"
MIN_SECRET_LENGTH = 32


def _read_env(path: Path) -> tuple[list[str], dict[str, str]]:
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    values: dict[str, str] = {}
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        # dotenv-style inline comments are not part of the value.  Without
        # this, the documented development placeholder
        # ``POSTGRES_PASSWORD=postgres  # ...`` looks like a strong password.
        normalized = value.strip()
        if " #" in normalized:
            normalized = normalized.split(" #", 1)[0].rstrip()
        values[key.strip()] = normalized
    return lines, values


def _strong_or_new(value: str | None) -> str:
    insecure = {
        None,
        "",
        "postgres",
        "change-this-in-production-super-secret-key-123456789",
        "replace-with-at-least-32-random-characters",
    }
    if value not in insecure and len(value or "") >= MIN_SECRET_LENGTH:
        return str(value)
    return secrets.token_urlsafe(48)


def _replace_values(lines: list[str], replacements: dict[str, str]) -> str:
    output: list[str] = []
    remaining = dict(replacements)
    for line in lines:
        if "=" in line and not line.lstrip().startswith("#"):
            key = line.split("=", 1)[0].strip()
            if key in remaining:
                output.append(f"{key}={remaining.pop(key)}")
                continue
        output.append(line)
    if output and output[-1]:
        output.append("")
    output.extend(f"{key}={value}" for key, value in remaining.items())
    return "\n".join(output) + "\n"


def _rotate_postgres(password: str) -> None:
    escaped = password.replace("'", "''")
    command = [
        "docker",
        "exec",
        "-i",
        "doc_rag_postgres",
        "psql",
        "-v",
        "ON_ERROR_STOP=1",
        "-U",
        "postgres",
        "-d",
        "postgres",
    ]
    running = subprocess.run(
        ["docker", "inspect", "-f", "{{.State.Running}}", "doc_rag_postgres"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if running.returncode != 0 or running.stdout.strip().lower() != "true":
        return
    subprocess.run(
        command,
        cwd=ROOT,
        input=f"ALTER ROLE postgres WITH PASSWORD '{escaped}';\n",
        text=True,
        check=True,
        stdout=subprocess.DEVNULL,
    )


def main() -> None:
    lines, values = _read_env(ENV_PATH)
    postgres_password = _strong_or_new(values.get("POSTGRES_PASSWORD"))
    replacements = {
        "JWT_SECRET_KEY": _strong_or_new(values.get("JWT_SECRET_KEY")),
        "POSTGRES_PASSWORD": postgres_password,
        "POSTGRES_URL": (
            "postgresql+asyncpg://postgres:"
            f"{postgres_password}@localhost:5432/doc_rag"
        ),
        "REDIS_PASSWORD": _strong_or_new(values.get("REDIS_PASSWORD")),
        "QDRANT_API_KEY": _strong_or_new(values.get("QDRANT_API_KEY")),
    }
    replacements["REDIS_URL"] = f"redis://:{replacements['REDIS_PASSWORD']}@localhost:6379"
    _rotate_postgres(postgres_password)
    temporary = ENV_PATH.with_suffix(".env.tmp")
    temporary.write_text(_replace_values(lines, replacements), encoding="utf-8")
    os.replace(temporary, ENV_PATH)
    print("Deployment secrets generated and PostgreSQL credentials rotated.")


if __name__ == "__main__":
    main()
