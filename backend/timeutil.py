"""UTC time helpers compatible with existing naive-UTC database columns."""
from datetime import datetime, timezone


def utcnow_naive() -> datetime:
    """Return current UTC time as a naive datetime without deprecated utcnow()."""
    return datetime.now(timezone.utc).replace(tzinfo=None)
