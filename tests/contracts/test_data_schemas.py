"""Contract tests for canonical data schemas, subgraph extraction caps, hemisphere isolation, and provenance."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mosca.artifacts import CorruptArtifactError, read_json
from mosca.data.extract import (
    extract_cx_subgraph,
    extract_mb_subgraph,
    extract_visual_fafb_core,
    extract_visual_fafb_retino,
)
from mosca.data.normalize import EDGES_ARROW_SCHEMA, NEURONS_ARROW_SCHEMA
from mosca.graphs.csr import build_csr_from_bundle, count_paths_to_output
from mosca.graphs.schema import GraphBundle, validate_provenance


def _write_rich_mock_derived_tables(derived_dir: Path) -> tuple[Path, Path]:
    """Build small realistic normalized neurons.parquet and edges.parquet covering visual, MB, and CX."""
    derived_dir.mkdir(parents=True, exist_ok=True)
    neurons: list[dict] = []
    edges: list[dict] = []
    rid_counter = 720575940600000000

    def _add_n(
        cell_type: str,
        cell_class: str,
        side: str,
        top_nt: str,
        *,
        pos_y: float = 100.0,
        pos_z: float = 100.0,
        sub_class: str = "",
    ) -> int:
        nonlocal rid_counter
        rid_counter += 1
        neurons.append(
            {
                "root_id": rid_counter,
                "node_idx": -1,
                "cell_type": cell_type,
                "raw_cell_type": cell_type,
                "hemibrain_type": cell_type,
                "super_class": "optic" if cell_class in {"LC", "LPi", "T4_T5"} else "central",
                "cell_class": cell_class,
                "cell_sub_class": sub_class or cell_type,
                "flow": "intrinsic",
                "side": side,
                "top_nt": top_nt,
                "top_nt_conf": 0.92,
                "known_nt": top_nt,
                "pos_x": 100.0,
                "pos_y": pos_y,
                "pos_z": pos_z,
                "soma_x": None,
                "soma_y": None,
                "soma_z": None,
                "completed": True,
                "provenance_tag": "flywire_real",
            }
        )
        return rid_counter

    def _add_e(u: int, v: int, w: float, sign: int, nt: str, src: str = "known_nt") -> None:
        edges.append(
            {
                "pre_root_id": u,
                "post_root_id": v,
                "syn_count": int(round(abs(w))),
                "weight_observed": float(w * sign),
                "neuropil": "ALL",
                "nt_label": nt,
                "nt_conf": 0.92,
                "sign_effective": sign,
                "sign_source": src,
            }
        )

    # Right hemisphere visual circuit
    dnp01_r = _add_n("DNp01", "DN", "right", "acetylcholine")
    lplc2_r = [_add_n("LPLC2", "LC", "right", "acetylcholine") for _ in range(3)]
    lc4_r = [_add_n("LC4", "LC", "right", "acetylcholine") for _ in range(2)]
    lpi_r = [_add_n("LPi3-4", "LPi", "right", "glutamate", pos_y=150.0, pos_z=150.0) for _ in range(2)]
    # Left hemisphere visual neurons (must NOT leak into right unilateral core/retino!)
    dnp01_l = _add_n("DNp01", "DN", "left", "acetylcholine")
    lplc2_l = _add_n("LPLC2", "LC", "left", "acetylcholine")
    _add_e(lplc2_l, dnp01_l, 40.0, 1, "acetylcholine")

    for feat in lplc2_r + lc4_r:
        _add_e(feat, dnp01_r, 30.0, 1, "acetylcholine")
    # Weak LPi inhibitory link (weight 3 < min_syn_weight 5) -> must still be preserved!
    for lpi in lpi_r:
        _add_e(lpi, lplc2_r[0], 3.0, -1, "glutamate", src="override_lit")

    # 100 T4a/T5a neurons across 8x8 coordinates on right side (including an unknown_glu T4a edge)
    for idx in range(80):
        ct = "T4a" if idx % 2 == 0 else "T5b"
        nt = "glutamate" if idx == 79 else "acetylcholine"
        t_rid = _add_n(
            ct,
            "T4_T5",
            "right",
            nt,
            pos_y=float((idx % 8) * 100 + 10),
            pos_z=float((idx // 8) * 100 + 10),
        )
        if idx == 79:
            _add_e(t_rid, lplc2_r[0], 10.0, 0, "glutamate", src="unknown_glu")
        else:
            _add_e(t_rid, lplc2_r[idx % len(lplc2_r)], 10.0, 1, "acetylcholine")
            _add_e(t_rid, lc4_r[idx % len(lc4_r)], 7.0, 1, "acetylcholine")

    # Right hemisphere MB circuit
    pns_r = [_add_n(f"PN_{i}", "ALPN", "right", "acetylcholine") for i in range(6)]
    kcs_r = [_add_n(f"KCab_{i}", "KC", "right", "acetylcholine") for i in range(12)]
    apl_r = _add_n("APL", "APL", "right", "gaba")
    mbon_r = _add_n("MBON-a'3", "MBON", "right", "acetylcholine")
    for pn in pns_r:
        for kc in kcs_r[:4]:
            _add_e(pn, kc, 8.0, 1, "acetylcholine")
    for kc in kcs_r:
        _add_e(kc, apl_r, 4.0, 1, "acetylcholine")
        _add_e(apl_r, kc, 10.0, -1, "gaba")
        _add_e(kc, mbon_r, 6.0, 1, "acetylcholine")

    # CX circuit
    epg = [_add_n(f"EPG_{w}", "CX", "center", "acetylcholine", sub_class="EPG") for w in range(8)]
    pen = [_add_n(f"PEN_a_{w}", "CX", "center", "acetylcholine", sub_class="PEN_a") for w in range(8)]
    d7 = [_add_n(f"Delta7_{w}", "CX", "center", "gaba", sub_class="Delta7") for w in range(8)]
    for w in range(8):
        _add_e(epg[w], pen[w], 10.0, 1, "acetylcholine")
        _add_e(pen[w], epg[(w + 1) % 8], 12.0, 1, "acetylcholine")
        _add_e(epg[w], d7[w], 8.0, 1, "acetylcholine")
        _add_e(d7[w], epg[(w + 4) % 8], 6.0, -1, "gaba")

    n_cols = {k: [r[k] for r in neurons] for k in NEURONS_ARROW_SCHEMA.names}
    e_cols = {k: [e[k] for e in edges] for k in EDGES_ARROW_SCHEMA.names}

    n_path = derived_dir / "neurons.parquet"
    e_path = derived_dir / "edges.parquet"
    pq.write_table(pa.table(n_cols, schema=NEURONS_ARROW_SCHEMA), n_path)
    pq.write_table(pa.table(e_cols, schema=EDGES_ARROW_SCHEMA), e_path)
    return n_path, e_path


def test_subgraph_extraction_caps_hemisphere_and_provenance(tmp_path: Path) -> None:
    n_path, e_path = _write_rich_mock_derived_tables(tmp_path / "derived")

    # 1. visual_fafb_core: unilateral right, preserves weak LPi inhibition, respects cap <= 40
    core_dir = tmp_path / "out_core"
    core = extract_visual_fafb_core(
        neurons_path=n_path,
        edges_path=e_path,
        primary_side="right",
        max_nodes=40,
        min_syn_weight=5,
        sensitivity_min_syn_weight=2,
        out_dir=core_dir,
        allow_fixture_fallback=False,
    )
    assert core.nodes.num_rows <= 40
    assert set(core.nodes.column("side").to_pylist()) == {"right"}
    assert core.provenance["provenance"] == "flywire_real"
    assert core.provenance["paths_to_output"] > 0
    assert core.provenance["extraction_sensitivity"]["core_inhibitory_edges"] >= 2
    assert core.provenance["published_pair_direction_checks"]["LPLC2->DNp01"]["passed"] is True
    validate_provenance(read_json(core_dir / "provenance.json"))
    reloaded = GraphBundle.load(core_dir)
    assert reloaded.bundle_hash() == core.bundle_hash()

    # 2. visual_fafb_retino: mixed provenance with retinotopic_grid_projection
    ret_dir = tmp_path / "out_retino"
    ret = extract_visual_fafb_retino(
        neurons_path=n_path,
        edges_path=e_path,
        primary_side="right",
        max_nodes=120,
        max_neurons_per_bin=3,
        out_dir=ret_dir,
        allow_fixture_fallback=False,
    )
    assert ret.nodes.num_rows <= 120
    assert set(ret.nodes.column("side").to_pylist()) == {"right"}
    assert ret.provenance["provenance"] == "mixed"
    assert "retinotopic_grid_projection" in ret.provenance["synthetic_parts"]
    ret_csr = build_csr_from_bundle(ret, drop_zero_sign=True)
    assert ret.provenance["paths_to_output"] == count_paths_to_output(ret_csr)
    assert ret.provenance["raw_paths_to_output"] >= ret.provenance["paths_to_output"]
    validate_provenance(read_json(ret_dir / "provenance.json"))

    # 3. Independent MB extractions for wake vs governor
    mb_wake = extract_mb_subgraph(
        cache_namespace="mb_wake",
        neurons_path=n_path,
        edges_path=e_path,
        out_dir=tmp_path / "mb_wake",
        allow_fixture_fallback=False,
    )
    mb_gov = extract_mb_subgraph(
        cache_namespace="mb_governor",
        neurons_path=n_path,
        edges_path=e_path,
        out_dir=tmp_path / "mb_gov",
        allow_fixture_fallback=False,
    )
    assert mb_wake.name == "mb_wake"
    assert mb_gov.name == "mb_governor"
    assert mb_wake.provenance["published_pair_direction_checks"]["ALPN->KC"]["passed"] is True
    assert mb_wake.provenance["published_pair_direction_checks"]["KC->MBON"]["passed"] is True

    # 4. CX extraction
    cx = extract_cx_subgraph(
        neurons_path=n_path,
        edges_path=e_path,
        out_dir=tmp_path / "cx",
        allow_fixture_fallback=False,
    )
    assert cx.provenance["subgraph_label"] == "flywire_cx"
    assert cx.provenance["paths_to_output"] > 0


def test_fixture_fallback_and_provenance_validator(tmp_path: Path) -> None:
    missing_n = tmp_path / "nonexistent_neurons.parquet"
    missing_e = tmp_path / "nonexistent_edges.parquet"

    fb_vis = extract_visual_fafb_core(
        neurons_path=missing_n,
        edges_path=missing_e,
        out_dir=tmp_path / "fb_vis",
        allow_fixture_fallback=True,
    )
    assert fb_vis.provenance["provenance"] == "synthetic_surrogate"
    assert fb_vis.provenance["synthetic_parts"]

    fb_cx = extract_cx_subgraph(
        neurons_path=missing_n,
        edges_path=missing_e,
        out_dir=tmp_path / "fb_cx",
        allow_fixture_fallback=True,
    )
    assert fb_cx.provenance["provenance"] == "synthetic_surrogate"
    assert fb_cx.provenance["subgraph_name"] == "constructed_ring"

    # Mixed provenance without synthetic_parts must be rejected
    bad_prov = dict(fb_vis.provenance)
    bad_prov["provenance"] = "mixed"
    bad_prov["synthetic_parts"] = []
    with pytest.raises(CorruptArtifactError, match="synthetic_parts"):
        validate_provenance(bad_prov)
