"""Apply the database schema: `python -m app.db.migrate` (uses DATABASE_URL)."""

import asyncio
import sys

from app.config import get_settings
from app.db.pool import apply_schema


def main() -> None:
    url = get_settings().database_url
    if not url:
        sys.exit("DATABASE_URL is not set. Add it to backend/.env first.")
    asyncio.run(apply_schema(url))
    print("Schema applied.")


if __name__ == "__main__":
    main()
