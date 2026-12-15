"""vision-industrial: industrial domain capabilities (blueprint §6.5).

Alerts and decision support only — this module never operates
safety-critical machinery and never bypasses safety interlocks.
"""

__version__ = "0.1.0"

from .audit import EquipmentAuditor, EquipmentAudit
from .equipment import AreaState, EquipmentState, EquipmentStateMonitor
from .inspection import (
    CheckItem,
    ChecklistRun,
    InspectionChecklist,
    ItemResult,
)
from .ppe import PPAudit, PPChecker, PPViolation
from .zones import RestrictedZone, ZoneEntry, ZoneMonitor, ZoneSnapshot

__all__ = [
    "AreaState",
    "CheckItem",
    "ChecklistRun",
    "EquipmentAudit",
    "EquipmentAuditor",
    "EquipmentState",
    "EquipmentStateMonitor",
    "InspectionChecklist",
    "ItemResult",
    "PPAudit",
    "PPChecker",
    "PPViolation",
    "RestrictedZone",
    "ZoneEntry",
    "ZoneMonitor",
    "ZoneSnapshot",
    "__version__",
]
