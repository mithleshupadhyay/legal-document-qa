from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

HealthState = Literal["healthy", "degraded", "unhealthy"]


class APIModel(BaseModel):
    """Base schema for strict API and internal contracts."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class DependencyStatus(APIModel):
    name: str = Field(..., min_length=1)
    status: HealthState
    detail: str | None = None
    latency_ms: int | None = Field(default=None, ge=0)


class HealthResponse(APIModel):
    service: str = Field(..., min_length=1)
    status: HealthState
    version: str = Field(..., min_length=1)
    dependencies: dict[str, DependencyStatus] = Field(default_factory=dict)
