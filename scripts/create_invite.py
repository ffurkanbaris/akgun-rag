"""Create one private-beta invite. Send the displayed URL only to its recipient."""

from __future__ import annotations

import argparse
import asyncio
import secrets
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.auth.security import token_digest  # noqa: E402
from src.config import get_settings  # noqa: E402
from src.db.models import Invite  # noqa: E402
from src.db.session import AsyncSessionLocal  # noqa: E402


async def create(email: str, base_url: str) -> str:
    settings = get_settings()
    token = secrets.token_urlsafe(48)
    async with AsyncSessionLocal() as session:
        session.add(
            Invite(
                email=email.strip().lower(),
                token_hash=token_digest(token),
                expires_at=datetime.now(timezone.utc) + timedelta(hours=settings.invite_expire_hours),
            )
        )
        await session.commit()
    return f"{base_url.rstrip('/')}/?invite={token}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--email", required=True)
    parser.add_argument("--base-url", required=True, help="Public HTTPS application URL")
    args = parser.parse_args()
    print(asyncio.run(create(args.email, args.base_url)))


if __name__ == "__main__":
    main()
