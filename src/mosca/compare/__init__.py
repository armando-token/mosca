"""Stage 04 comparative evaluation, scorecard, and decision reporting (`04_compare`)."""

from mosca.compare.report import run_stage
from mosca.compare.scorecard import (
    RUBRIC_AXES,
    build_scorecard,
    compute_weight_sensitivity,
    score_project_rubric,
)

__all__ = [
    "RUBRIC_AXES",
    "build_scorecard",
    "compute_weight_sensitivity",
    "run_stage",
    "score_project_rubric",
]
