"""Re-export: tracker interface moved to Vision Core (shared infrastructure).

Kept as a module so existing ``vision_traffic`` imports (internal and test)
stay stable while the implementation lives in ``vision_core.tracking``.
"""

from vision_core.tracking import CentroidTracker, ObjectTracker, TrackedObject

__all__ = ["CentroidTracker", "ObjectTracker", "TrackedObject"]
