"""Quality scoring and inspection metrics."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Defect:
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2
    source: str = "unknown"


@dataclass
class InspectionResult:
    passed: bool
    quality_score: float
    defects: list[Defect] = field(default_factory=list)
    processing_ms: float = 0.0
    mode_used: str = "unknown"
    notes: str = ""

    @property
    def defect_count(self) -> int:
        return len(self.defects)

    @property
    def primary_defect(self) -> str | None:
        if not self.defects:
            return None
        return max(self.defects, key=lambda d: d.confidence).label

    def to_dict(self) -> dict:
        return {
            "passed": bool(self.passed),
            "quality_score": float(round(self.quality_score, 4)),
            "defect_count": int(self.defect_count),
            "primary_defect": self.primary_defect,
            "defects": [
                {
                    "label": d.label,
                    "confidence": float(round(d.confidence, 4)),
                    "bbox": tuple(int(v) for v in d.bbox),
                    "source": d.source,
                }
                for d in self.defects
            ],
            "processing_ms": float(round(self.processing_ms, 2)),
            "mode_used": self.mode_used,
            "notes": self.notes,
        }


def compute_quality_score(
    defects: list[Defect],
    pass_threshold: float,
    max_penalty_per_defect: float = 0.25,
) -> tuple[float, bool]:
    """Score from 0-1; penalize each defect by confidence-weighted amount."""
    if not defects:
        return 1.0, True

    penalty = sum(d.confidence * max_penalty_per_defect for d in defects)
    score = max(0.0, 1.0 - penalty)
    passed = bool(score >= pass_threshold and not any(d.confidence > 0.85 for d in defects))
    return float(score), passed
