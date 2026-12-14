"""Virtual counting lines and direction classification (shared infrastructure).

Lines are configured in normalized frame coordinates (0..1), so one config
works for any resolution. Direction comes from geometry — which side of the
line the object came from and went to — never from an LLM. Used by the
traffic (§6.3) and retail (§6.4) modules alike.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

__all__ = ["CountingLine", "crossing_direction"]


class CountingLine(BaseModel):
    """A virtual line segment with named directions for each crossing side."""

    name: str
    x1: float = Field(ge=0.0, le=1.0)
    y1: float = Field(ge=0.0, le=1.0)
    x2: float = Field(ge=0.0, le=1.0)
    y2: float = Field(ge=0.0, le=1.0)
    forward: str = "forward"
    backward: str = "backward"

    model_config = {"frozen": True}

    @model_validator(mode="after")
    def _distinct_endpoints(self) -> "CountingLine":
        if (self.x1, self.y1) == (self.x2, self.y2):
            raise ValueError("counting line endpoints must be distinct")
        if not self.forward or not self.backward:
            raise ValueError("direction names must be non-empty")
        if self.forward == self.backward:
            raise ValueError("forward and backward names must differ")
        return self

    def side(self, point: tuple[float, float]) -> float:
        """Signed side of the line (>0 left of p1→p2, <0 right, 0 on line)."""
        px, py = point
        return (self.x2 - self.x1) * (py - self.y1) - (self.y2 - self.y1) * (
            px - self.x1
        )


def _orientation(a, b, c) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _properly_intersect(a, b, c, d) -> bool:
    """True when segments (a,b) and (c,d) properly cross (colinear = no)."""
    o1 = _orientation(a, b, c)
    o2 = _orientation(a, b, d)
    o3 = _orientation(c, d, a)
    o4 = _orientation(c, d, b)
    return o1 * o2 < 0 and o3 * o4 < 0


def crossing_direction(
    line: CountingLine,
    previous: tuple[float, float],
    current: tuple[float, float],
) -> str | None:
    """Direction name when the move crosses the line, else None.

    Jitter exactly on the line (zero side) never counts, and colinear
    overlaps are ignored — deterministic, no double counting.
    """
    if previous == current:
        return None
    if not _properly_intersect(previous, current, (line.x1, line.y1), (line.x2, line.y2)):
        return None
    side_before = line.side(previous)
    side_after = line.side(current)
    if side_before == 0 or side_after == 0:
        return None
    if side_before < 0 <= side_after:
        return line.forward
    if side_before > 0 >= side_after:
        return line.backward
    return None
