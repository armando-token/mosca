"""Shared vision generators, local optical flow adapter, fixtures, and sanity checks."""

from mosca.vision.feature import (
    CHANNEL_NAMES,
    DivergenceThresholdBaseline,
    FlowQuantileNormalizer,
    LogRegFlowBaseline,
    apply_spatial_projection,
    build_spatial_input_projection,
    extract_flow_from_frames,
    permute_spatial_cells,
    pool_flow_field,
    spatial_shuffle_projection,
)
from mosca.vision.fixtures import (
    VisualFixtureGraph,
    build_visual_fixture_arrays,
    make_fixture_clip,
    make_fixture_flow_field,
)
from mosca.vision.parity import run_vision_sanity_suite
from mosca.vision.render import (
    LEVEL_A_FAMILIES,
    LEVEL_A_NEGATIVE_FAMILIES,
    LEVEL_A_POSITIVE_FAMILIES,
    LEVEL_B_FAMILIES,
    LEVEL_B_NEGATIVE_FAMILIES,
    LEVEL_B_POSITIVE_FAMILIES,
    build_level_a_manifest,
    build_level_b_manifest,
    generate_analytical_flow,
    iter_clip_frames,
    render_clip_frames,
)

__all__ = [
    "CHANNEL_NAMES",
    "DivergenceThresholdBaseline",
    "FlowQuantileNormalizer",
    "LEVEL_A_FAMILIES",
    "LEVEL_A_NEGATIVE_FAMILIES",
    "LEVEL_A_POSITIVE_FAMILIES",
    "LEVEL_B_FAMILIES",
    "LEVEL_B_NEGATIVE_FAMILIES",
    "LEVEL_B_POSITIVE_FAMILIES",
    "LogRegFlowBaseline",
    "VisualFixtureGraph",
    "apply_spatial_projection",
    "build_level_a_manifest",
    "build_level_b_manifest",
    "build_spatial_input_projection",
    "build_visual_fixture_arrays",
    "extract_flow_from_frames",
    "generate_analytical_flow",
    "iter_clip_frames",
    "make_fixture_clip",
    "make_fixture_flow_field",
    "permute_spatial_cells",
    "pool_flow_field",
    "render_clip_frames",
    "run_vision_sanity_suite",
    "spatial_shuffle_projection",
]
