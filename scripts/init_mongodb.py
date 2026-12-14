"""MongoDB index initialization and migration script entrypoint."""

import asyncio
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import get_settings  # noqa: E402
from app.db.mongodb import MongoDBManager  # noqa: E402


async def ensure_indexes() -> None:
    """Connect to MongoDB and ensure all Phase 2 indexes exist."""
    settings = get_settings()
    manager = MongoDBManager(
        url=settings.MONGODB_URL or "",
        database_name=settings.MONGODB_DATABASE or "adigo",
        timeout_seconds=settings.HEALTH_CHECK_TIMEOUT_SECONDS,
    )
    await manager.connect()
    try:
        if not await manager.ping():
            raise RuntimeError("Unable to reach MongoDB to initialize indexes.")
        await manager.ensure_indexes()
        print(f"MongoDB indexes ensured on database '{settings.MONGODB_DATABASE}'.")
    finally:
        await manager.close()


if __name__ == "__main__":
    asyncio.run(ensure_indexes())
