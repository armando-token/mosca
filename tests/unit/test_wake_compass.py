"""Unit tests for WAKE CX orientation benchmark (W06)."""

from __future__ import annotations

import math

import numpy as np

import mosca.data.extract  # noqa: F401
from mosca.graphs.schema import build_cx_fixture_graph
from mosca.wake.compass import (
    circular_abs_error_deg,
    run_compass_benchmark,
    wrap_angle_rad,
)


def test_circular_wrap_math() -> None:
    a = np.asarray([math.radians(179.0), math.radians(-179.0)], dtype=np.float64)
    b = np.asarray([math.radians(-179.0), math.radians(179.0)], dtype=np.float64)
    err = circular_abs_error_deg(a, b)
    assert np.allclose(err, 2.0, atol=1e-6)
    wrapped = wrap_angle_rad(math.radians(190.0))
    assert abs(math.degrees(wrapped) - (-170.0)) < 1e-6


def test_compass_benchmark_relocalization_and_provenance() -> None:
    cx_fixture = build_cx_fixture_graph(seed=20261203, n_wedges=8)
    res_fixture = run_compass_benchmark(
        cx_bundle=cx_fixture,
        n_trajectories=6,
        master_seed=20261203,
        dt_s=0.02,
        duration_s=30.0,
    )
    assert res_fixture["n_trajectories"] == 6
    # Constructed ring is synthetic_surrogate -> connectomic_claims_valid must be False
    assert res_fixture["connectomic_claims_valid"] is False
    ring = res_fixture["policies"]["ring_attractor_constructed"]
    gyro = res_fixture["policies"]["raw_gyro"]
    comp = res_fixture["policies"]["circular_complementary_filter"]

    assert ring["circular_mae_deg"] <= 10.0
    assert ring["relocalization_time_s"] <= 2.0
    assert ring["circular_mae_deg"] < gyro["circular_mae_deg"]
    assert comp["circular_mae_deg"] < gyro["circular_mae_deg"]
    assert res_fixture["w06_verdict"] == "passes"


def test_flywire_cx_approximate_wedge_unmarks_connectomic_claims() -> None:
    # A mixed FlyWire bundle without explicit _w wedge labels must explicitly set connectomic_claims_valid=False
    cx_approx = build_cx_fixture_graph(seed=20261203, n_wedges=8)
    cx_approx.name = "flywire_cx"
    cx_approx.metadata = {"subgraph_label": "flywire_cx", "explicit_wedge_mapping": False}
    res = run_compass_benchmark(
        cx_bundle=cx_approx,
        n_trajectories=4,
        master_seed=20261203,
        duration_s=15.0,
    )
    assert res["connectomic_claims_valid"] is False
    assert "ring_attractor_flywire" in res["policies"]
    assert "approximate" in res["wedge_mapping_note"].lower()
