"""Base models for pipeline inputs and outputs."""

from pydantic import BaseModel, ConfigDict


class PipelineInput(BaseModel):
    """Base for the application inputs accepted by a pipeline."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True, extra="forbid")


class PipelineOutput(BaseModel):
    """Base for task-specific results. Each task defines its fields and operations."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True, extra="forbid")
