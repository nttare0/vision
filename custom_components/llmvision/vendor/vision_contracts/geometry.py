"""Shared geometry contracts for domain modules (normalized coordinates)."""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

__all__ = ["Region"]


class Region(BaseModel):
    """Normalized rectangle (0..1) within a frame.

    Shared by queue/shelf regions (retail) and zones/areas (industrial)
    so every domain validates frame bounds the same way.
    """

    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    width: float = Field(gt=0.0, le=1.0)
    height: float = Field(gt=0.0, le=1.0)

    model_config = {"frozen": True}

    @model_validator(mode="after")
    def _fits_frame(self) -> "Region":
        if self.x + self.width > 1.0 or self.y + self.height > 1.0:
            raise ValueError("region must fit inside the frame")
        return self

    def contains(self, point: tuple[float, float]) -> bool:
        px, py = point
        return (
            self.x <= px <= self.x + self.width
            and self.y <= py <= self.y + self.height
        )
