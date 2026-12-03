"""Unit tests for raw file validation, FlyWire index reconstruction, and sign policies."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mosca.artifacts import format_root_id_str, read_json
from mosca.data.fetch import (
    DataFetchError,
    KNOWN_FILE_METADATA,
    fetch_sources,
    validate_raw_file,
)
from mosca.data.inspect import inspect_sources
from mosca.data.normalize import (
    EDGES_ARROW_SCHEMA,
    NEURONS_ARROW_SCHEMA,
    DataIntegrityError,
    derive_edge_sign,
    normalize_dataset,
)
from mosca.runtime import find_repo_root, load_configs


def _build_synthetic_raw_dataset(
    base_dir: Path,
    *,
    duplicate_root_id: bool = False,
    oob_index: bool = False,
) -> tuple[Path, Path, Path, list[int]]:
    """Create small non-sorted 64-bit FlyWire raw fixtures on disk."""
    base_dir.mkdir(parents=True, exist_ok=True)
    # Intentionally unsorted 64-bit root_ids (> 2^53 so float64 would lose precision!)
    root_ids = [
        720575940612345679,  # 0: LPi (right, glutamate -> override_lit to T4a)
        720575940612345671,  # 1: T4a (right, acetylcholine)
        720575940612345699,  # 2: LPLC2 (right, acetylcholine)
        720575940612345603,  # 3: LC4 (right, acetylcholine)
        720575940612345617,  # 4: DNp01 (right, acetylcholine)
        720575940612345625,  # 5: GluOther (right, glutamate, NO override)
        720575940612345633,  # 6: DAN (right, dopamine -> unknown_modulatory)
        720575940612345641,  # 7: LowConf (right, gaba, conf=0.20 -> unknown)
        720575940612345657,  # 8: GABA_L (left, gaba -> opposite hemisphere)
    ]
    if duplicate_root_id:
        root_ids[3] = root_ids[1]

    comp_path = base_dir / "Completeness_783.csv"
    with open(comp_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["", "Completed"])
        for rid in root_ids:
            w.writerow([str(rid), "True"])

    ann_rows = [
        {
            "root_id": str(root_ids[0]),
            "cell_type": "LPi3-4",
            "hemibrain_type": "LPi",
            "super_class": "optic",
            "cell_class": "LPi",
            "cell_sub_class": "LPi",
            "flow": "intrinsic",
            "side": "right",
            "top_nt": "glutamate",
            "top_nt_conf": "0.88",
            "known_nt": "",
            "pos_x": "100",
            "pos_y": "200",
            "pos_z": "300",
            "soma_x": "100",
            "soma_y": "200",
            "soma_z": "300",
        },
        {
            "root_id": str(root_ids[1]),
            "cell_type": "T4a",
            "hemibrain_type": "T4a",
            "super_class": "optic",
            "cell_class": "T4_T5",
            "cell_sub_class": "T4a",
            "flow": "afferent",
            "side": "right",
            "top_nt": "acetylcholine",
            "top_nt_conf": "0.91",
            "known_nt": "acetylcholine",
            "pos_x": "120",
            "pos_y": "250",
            "pos_z": "350",
            "soma_x": "",
            "soma_y": "",
            "soma_z": "",
        },
        {
            "root_id": str(root_ids[2]),
            "cell_type": "LPLC2",
            "hemibrain_type": "LPLC2",
            "super_class": "optic",
            "cell_class": "LC",
            "cell_sub_class": "LPLC2",
            "flow": "intrinsic",
            "side": "right",
            "top_nt": "acetylcholine",
            "top_nt_conf": "0.94",
            "known_nt": "",
            "pos_x": "200",
            "pos_y": "300",
            "pos_z": "400",
            "soma_x": "",
            "soma_y": "",
            "soma_z": "",
        },
        {
            "root_id": str(root_ids[3]),
            "cell_type": "LC4",
            "hemibrain_type": "LC4",
            "super_class": "optic",
            "cell_class": "LC",
            "cell_sub_class": "LC4",
            "flow": "intrinsic",
            "side": "right",
            "top_nt": "acetylcholine",
            "top_nt_conf": "0.93",
            "known_nt": "",
            "pos_x": "210",
            "pos_y": "310",
            "pos_z": "410",
            "soma_x": "",
            "soma_y": "",
            "soma_z": "",
        },
        {
            "root_id": str(root_ids[4]),
            "cell_type": "DNp01",
            "hemibrain_type": "DNp01",
            "super_class": "descending",
            "cell_class": "DN",
            "cell_sub_class": "DNp01",
            "flow": "efferent",
            "side": "right",
            "top_nt": "acetylcholine",
            "top_nt_conf": "0.96",
            "known_nt": "acetylcholine",
            "pos_x": "400",
            "pos_y": "400",
            "pos_z": "400",
            "soma_x": "",
            "soma_y": "",
            "soma_z": "",
        },
        {
            "root_id": str(root_ids[5]),
            "cell_type": "TmY5a",
            "hemibrain_type": "TmY5a",
            "super_class": "optic",
            "cell_class": "TmY",
            "cell_sub_class": "TmY5a",
            "flow": "intrinsic",
            "side": "right",
            "top_nt": "glutamate",
            "top_nt_conf": "0.85",
            "known_nt": "",
            "pos_x": "150",
            "pos_y": "210",
            "pos_z": "310",
            "soma_x": "",
            "soma_y": "",
            "soma_z": "",
        },
        {
            "root_id": str(root_ids[6]),
            "cell_type": "PAM01",
            "hemibrain_type": "PAM01",
            "super_class": "central",
            "cell_class": "DAN",
            "cell_sub_class": "PAM",
            "flow": "intrinsic",
            "side": "right",
            "top_nt": "dopamine",
            "top_nt_conf": "0.90",
            "known_nt": "dopamine",
            "pos_x": "300",
            "pos_y": "300",
            "pos_z": "300",
            "soma_x": "",
            "soma_y": "",
            "soma_z": "",
        },
        {
            "root_id": str(root_ids[7]),
            "cell_type": "CT1",
            "hemibrain_type": "CT1",
            "super_class": "optic",
            "cell_class": "CT",
            "cell_sub_class": "CT1",
            "flow": "intrinsic",
            "side": "right",
            "top_nt": "gaba",
            "top_nt_conf": "0.20",
            "known_nt": "",
            "pos_x": "160",
            "pos_y": "220",
            "pos_z": "320",
            "soma_x": "",
            "soma_y": "",
            "soma_z": "",
        },
        {
            "root_id": str(root_ids[8]),
            "cell_type": "LPi3-4",
            "hemibrain_type": "LPi",
            "super_class": "optic",
            "cell_class": "LPi",
            "cell_sub_class": "LPi",
            "flow": "intrinsic",
            "side": "left",
            "top_nt": "gaba",
            "top_nt_conf": "0.91",
            "known_nt": "gaba",
            "pos_x": "100",
            "pos_y": "200",
            "pos_z": "900",
            "soma_x": "",
            "soma_y": "",
            "soma_z": "",
        },
    ]

    ann_path = base_dir / "Supplemental_file1_neuron_annotations.tsv"
    fieldnames = list(ann_rows[0].keys())
    with open(ann_path, "w", encoding="utf-8", newline="") as fh:
        dw = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        dw.writeheader()
        for r in ann_rows:
            dw.writerow(r)

    # Edges using 0-based indices into Completeness_783.csv
    pre_idx = [0, 1, 2, 3, 4, 5, 6, 7]
    post_idx = [1, 2, 4, 4, 2, 2, 2, 2]
    weights = [-12.0, 20.0, 45.0, 30.0, 5.0, -8.0, 10.0, -6.0]
    if oob_index:
        post_idx[0] = 999

    conn_tbl = pa.table(
        {
            "Presynaptic_Index": pa.array(pre_idx, type=pa.int64()),
            "Postsynaptic_Index": pa.array(post_idx, type=pa.int64()),
            "Excitatory x Connectivity": pa.array(weights, type=pa.float32()),
        }
    )
    conn_path = base_dir / "Connectivity_783.parquet"
    pq.write_table(conn_tbl, conn_path)
    return conn_path, comp_path, ann_path, root_ids


def test_index_reconstruction_precision_and_error_cases(tmp_path: Path) -> None:
    conn_path, comp_path, ann_path, root_ids = _build_synthetic_raw_dataset(tmp_path / "raw_ok")
    out_dir = tmp_path / "derived_ok"
    summary = normalize_dataset(
        repo_root=find_repo_root(),
        out_dir=out_dir,
        connectivity_path=conn_path,
        completeness_path=comp_path,
        annotations_path=ann_path,
        sign_policy="conservative_nt",
        batch_size=3,
    )

    assert summary["duplicate_root_ids"] == 0
    assert summary["total_nodes"] == len(root_ids)
    assert summary["total_edges"] == 8
    assert summary["syn_count_source"] == "shiu_abs_weight"
    assert summary["published_pair_direction_checks"]["LPLC2->DNp01"]["passed"] is True
    assert summary["published_pair_direction_checks"]["LC4->DNp01"]["passed"] is True

    # Verify exact int64 non-sorted root_id reconstruction and JSON decimal string precision
    edges_tbl = pq.read_table(out_dir / "edges.parquet")
    assert edges_tbl.schema.equals(EDGES_ARROW_SCHEMA)
    pre_col = edges_tbl.column("pre_root_id").to_pylist()
    post_col = edges_tbl.column("post_root_id").to_pylist()
    assert pre_col[0] == root_ids[0]
    assert post_col[0] == root_ids[1]
    assert format_root_id_str(pre_col[0]) == "720575940612345679"
    assert format_root_id_str(pre_col[0]) != str(int(float(pre_col[0])))

    neurons_tbl = pq.read_table(out_dir / "neurons.parquet")
    assert neurons_tbl.schema.equals(NEURONS_ARROW_SCHEMA)
    assert all(x == -1 for x in neurons_tbl.column("node_idx").to_pylist())

    # Duplicate root_id rejection
    conn_d, comp_d, ann_d, _ = _build_synthetic_raw_dataset(tmp_path / "raw_dup", duplicate_root_id=True)
    with pytest.raises(DataIntegrityError, match="Duplicate root_id"):
        normalize_dataset(
            repo_root=find_repo_root(),
            out_dir=tmp_path / "derived_dup",
            connectivity_path=conn_d,
            completeness_path=comp_d,
            annotations_path=ann_d,
        )

    # Out-of-bounds index rejection
    conn_o, comp_o, ann_o, _ = _build_synthetic_raw_dataset(tmp_path / "raw_oob", oob_index=True)
    with pytest.raises(DataIntegrityError, match="Out-of-bounds index"):
        normalize_dataset(
            repo_root=find_repo_root(),
            out_dir=tmp_path / "derived_oob",
            connectivity_path=conn_o,
            completeness_path=comp_o,
            annotations_path=ann_o,
        )


def test_sign_policies_conservative_vs_shiu_glu(tmp_path: Path) -> None:
    conn_path, comp_path, ann_path, _ = _build_synthetic_raw_dataset(tmp_path / "raw_sign")
    base_cfg = load_configs(find_repo_root() / "configs")["base"]

    # Conservative policy
    out_cons = tmp_path / "derived_cons"
    res_cons = normalize_dataset(
        repo_root=find_repo_root(),
        out_dir=out_cons,
        connectivity_path=conn_path,
        completeness_path=comp_path,
        annotations_path=ann_path,
        sign_policy="conservative_nt",
        base_config=base_cfg,
    )
    edges_cons = pq.read_table(out_cons / "edges.parquet").to_pydict()
    # Edge 0: LPi3-4 -> T4a (glutamate override_lit -> -1)
    assert edges_cons["sign_effective"][0] == -1
    assert edges_cons["sign_source"][0] == "override_lit"
    # Edge 5: TmY5a -> LPLC2 (glutamate without override -> 0, unknown_glu)
    assert edges_cons["sign_effective"][5] == 0
    assert edges_cons["sign_source"][5] == "unknown_glu"
    # Edge 6: PAM01 -> LPLC2 (dopamine -> 0, unknown_modulatory)
    assert edges_cons["sign_effective"][6] == 0
    assert edges_cons["sign_source"][6] == "unknown_modulatory"
    # Edge 7: CT1 -> LPLC2 (gaba with conf 0.20 < 0.50 -> 0, unknown)
    assert edges_cons["sign_effective"][7] == 0
    assert edges_cons["sign_source"][7] == "unknown"
    assert res_cons["overrides_applied"].get("lpi_to_t4_t5_glucl") == 1

    # Sensitivity policy: shiu_glu_inhibitory
    out_shiu = tmp_path / "derived_shiu"
    normalize_dataset(
        repo_root=find_repo_root(),
        out_dir=out_shiu,
        connectivity_path=conn_path,
        completeness_path=comp_path,
        annotations_path=ann_path,
        sign_policy="shiu_glu_inhibitory",
        base_config=base_cfg,
    )
    edges_shiu = pq.read_table(out_shiu / "edges.parquet").to_pydict()
    assert edges_shiu["sign_effective"][5] == -1
    assert edges_shiu["sign_source"][5] == "shiu_signed"

    # Direct derive_edge_sign check for APL -> KC glutamate override
    _, _, s_eff, s_src, ov = derive_edge_sign(
        known_nt=None,
        top_nt="glutamate",
        top_nt_conf=0.80,
        pre_cell_type="APL",
        post_cell_type="KCab",
        sign_policy="conservative_nt",
        glutamate_overrides=base_cfg["sign_policy"]["glutamate_overrides"],
    )
    assert s_eff == -1
    assert s_src == "override_lit"
    assert ov == "apl_feedback_inhibition"


def test_raw_file_rejection_html_lfs_part_and_truncated(tmp_path: Path) -> None:
    # 1. HTML error page rejection
    html_file = tmp_path / "Connectivity_783.parquet"
    html_file.write_text("<!DOCTYPE html><html><body>404 Not Found</body></html>", encoding="utf-8")
    with pytest.raises(DataFetchError, match="html_error_page"):
        validate_raw_file(html_file, expected_format="parquet")

    # 2. Git LFS pointer rejection
    lfs_file = tmp_path / "Connectivity_783.parquet"
    lfs_file.write_text(
        "version https://git-lfs.github.com/spec/v1\noid sha256:abcdef\nsize 100804642\n",
        encoding="utf-8",
    )
    with pytest.raises(DataFetchError, match="git_lfs_pointer"):
        validate_raw_file(lfs_file, expected_format="parquet")

    # 3. Truncated / wrong size rejection
    trunc_file = tmp_path / "Completeness_783.csv"
    trunc_file.write_text(",Completed\n123,True\n", encoding="utf-8")
    with pytest.raises(DataFetchError, match="Size mismatch"):
        validate_raw_file(trunc_file, expected_bytes=999, expected_format="csv")

    # 4. .part leftover rejection
    part_file = tmp_path / "Completeness_783.csv.part"
    part_file.write_text("partial", encoding="utf-8")
    with pytest.raises(DataFetchError, match=".part leftover"):
        validate_raw_file(trunc_file, expected_format="csv")

    # 5. Forbidden 9.49 GB synapse dump rejection
    forb = tmp_path / "flywire_synapses_783.feather"
    forb.write_bytes(b"ARROW1" + b"\x00" * 16 + b"ARROW1")
    with pytest.raises(DataFetchError, match="Forbidden file"):
        validate_raw_file(forb)


def test_fetch_sources_mocked_and_offline_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Copy configs into temp repo root
    src_cfg = find_repo_root() / "configs"
    dst_cfg = tmp_path / "configs"
    dst_cfg.mkdir(parents=True)
    for p in src_cfg.glob("*.toml"):
        (dst_cfg / p.name).write_bytes(p.read_bytes())

    conn_p, comp_p, ann_p, _ = _build_synthetic_raw_dataset(tmp_path / "fixture_src")
    payloads = {
        "Connectivity_783.parquet": conn_p.read_bytes(),
        "Completeness_783.csv": comp_p.read_bytes(),
        "Supplemental_file1_neuron_annotations.tsv": ann_p.read_bytes(),
    }

    # Adjust KNOWN_FILE_METADATA temporarily for small synthetic payloads
    for name, data in payloads.items():
        monkeypatch.setitem(
            KNOWN_FILE_METADATA,
            name,
            {**KNOWN_FILE_METADATA[name], "expected_bytes": len(data)},
        )

    class _FakeResp:
        def __init__(self, data: bytes) -> None:
            self._buf = io.BytesIO(data)
            self.headers = {"Content-Length": str(len(data))}

        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n)

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def _fake_opener(req, timeout=120.0):
        fname = req.full_url.rsplit("/", 1)[-1]
        return _FakeResp(payloads[fname])

    res_online = fetch_sources(sources="flywire-lite", offline=False, repo_root=tmp_path, opener=_fake_opener)
    assert res_online["execution_status"] == "complete"
    assert (tmp_path / "data" / "raw" / "inputs.lock.json").is_file()
    assert (tmp_path / "data" / "raw" / "downloads.jsonl").is_file()

    # Offline verification passes cleanly
    res_off = fetch_sources(sources="flywire-lite", offline=True, repo_root=tmp_path)
    assert res_off["execution_status"] == "complete"

    # Leftover .part in data/raw causes offline validation to fail cleanly
    leftover = tmp_path / "data" / "raw" / "tmp" / "bad.part"
    leftover.parent.mkdir(parents=True, exist_ok=True)
    leftover.write_bytes(b"incomplete")
    res_bad = fetch_sources(sources="flywire-lite", offline=True, repo_root=tmp_path)
    assert res_bad["execution_status"] == "blocked"
    leftover.unlink()

    # Run inspect_sources end-to-end on temp repo
    out_audit = tmp_path / "audit.json"
    rep = inspect_sources(sources="flywire-lite", out_path=out_audit, repo_root=tmp_path)
    assert rep["execution_status"] == "complete"
    assert rep["schema_audit"]["passed"] is True
    assert read_json(out_audit)["total_nodes"] == 9
