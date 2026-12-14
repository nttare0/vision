"""vision-edge: offline-first edge runtime with durable outbox and sync."""

__version__ = "0.1.0"

from .agent import EdgeAgent
from .client import HttpPlatformClient, PlatformClient
from .outbox import OutboxRecord, OutboxStatus, SqliteOutbox
from .sync import SyncEngine, SyncReport

__all__ = [
    "EdgeAgent",
    "HttpPlatformClient",
    "OutboxRecord",
    "OutboxStatus",
    "PlatformClient",
    "SqliteOutbox",
    "SyncEngine",
    "SyncReport",
    "__version__",
]
