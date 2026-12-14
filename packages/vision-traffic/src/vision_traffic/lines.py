"""Re-export: counting lines moved to Vision Core (shared infrastructure).

Kept as a module so existing ``vision_traffic`` imports (internal and test)
stay stable while the implementation lives in ``vision_core.lines``.
"""

from vision_core.lines import CountingLine, crossing_direction

__all__ = ["CountingLine", "crossing_direction"]
