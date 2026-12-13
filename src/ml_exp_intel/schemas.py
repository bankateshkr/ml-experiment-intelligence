"""Pydantic data contracts shared across M2 (Analytics), M3 (RAG), M4 (Tools), and M7 (LangGraph)."""
from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator

# Explicit optimization direction for every supported metric
METRIC_DIRECTIONS: dict[str, Literal["higher", "lower"]] = {
    "dice": "higher",
    "mean_iou": "higher",
    "accuracy": "higher",
    "macro_f1": "higher",
    "val_loss": "lower",
    "latency_ms": "lower",
    "peak_memory_mb": "lower",
    "params_m": "lower",
}


class RunRecord(BaseModel):
    schema_version: str = "1.0"
    run_id: str = Field(..., min_length=2, description="Unique identifier for the experiment run")
    task: str
    dataset: str
    model_arch: str
    seed: int
    config: dict[str, Any]
    metrics: dict[str, float | None]
    environment: dict[str, Any]

    @field_validator("metrics")
    @classmethod
    def validate_metric_bounds(cls, v: dict[str, float | None]) -> dict[str, float | None]:
        for name, val in v.items():
            if val is None:
                continue
            if name in {"dice", "mean_iou", "accuracy", "macro_f1"} and not (0.0 <= val <= 1.0):
                raise ValueError(f"Metric '{name}' must be in [0, 1], got {val}")
            if name in {"latency_ms", "peak_memory_mb", "params_m"} and val < 0:
                raise ValueError(f"Metric '{name}' cannot be negative, got {val}")
        return v


class RetrievedChunk(BaseModel):
    """Used in M3 (FAISS RAG) and M4/M7 (Citation Validation)."""
    doc_id: str
    chunk_id: str
    title: str
    section: str
    text: str
    score: float


class GroundedAnswer(BaseModel):
    """Strict final output schema enforced on OpenAI in M4 and LangGraph in M7."""
    summary: str = Field(..., description="Concise direct answer to the user's question.")
    measured_facts: list[str] = Field(
        default_factory=list,
        description="Exact numbers and config diffs directly from Python analytics tools.",
    )
    hypotheses: list[str] = Field(
        default_factory=list,
        description="Plausible explanations grounded in notes; never stated as proven causality.",
    )
    unknowns: list[str] = Field(
        default_factory=list,
        description="Missing evidence, caveats, or comparability warnings.",
    )
    cited_chunk_ids: list[str] = Field(
        default_factory=list,
        description="ONLY exact chunk_id strings returned by the retrieval tool in this turn.",
    )
    abstained: bool = Field(
        default=False,
        description="Set True if the data/notes do not contain enough evidence to answer.",
    )