"""Unit tests for `graph_v1` serialization, corruption/truncation validation, and C99 build wrapper."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from mosca.artifacts import CorruptArtifactError, read_json
from mosca.factory.export import (
    GRAPH_V1_HEADER_SIZE,
    compile_native_kernel,
    encode_graph_v1,
    encode_inputs_v1,
    validate_graph_v1,
    write_graph_v1,
)
from mosca.factory.lif import LIFParams
from mosca.vision.fixtures import build_visual_fixture_arrays


def test_graph_v1_exact_96_byte_header_and_crc32(tmp_path: Path) -> None:
    vg = build_visual_fixture_arrays()
    p = LIFParams(dt_ms=0.5, k_readout=3, q_shift=10)
    blob = encode_graph_v1(params=p, weight_scale=1.0, graph=vg)

    expected_len = (
        96
        + (vg.n_nodes + 1) * 4
        + vg.n_edges * 8
        + (len(vg.input_nodes) + len(vg.output_nodes)) * 4
        + vg.n_nodes * 4
        + 4
    )
    assert len(blob) == expected_len
    assert blob[:8] == b"MOSCAGV1"
    hdr = validate_graph_v1(blob)
    assert hdr.n_nodes == vg.n_nodes
    assert hdr.n_edges == vg.n_edges
    assert hdr.q_shift == 10
    assert hdr.k_readout == 3

    out_path, sha = write_graph_v1(tmp_path / "fixture.gv1", params=p, graph=vg)
    assert out_path.is_file()
    assert len(sha) == 64
    assert validate_graph_v1(out_path) == hdr


def test_graph_v1_python_validator_rejects_corruptions() -> None:
    vg = build_visual_fixture_arrays()
    valid = bytearray(encode_graph_v1(graph=vg))

    # 1. Truncated
    with pytest.raises(CorruptArtifactError, match="size|small"):
        validate_graph_v1(valid[:80])
    with pytest.raises(CorruptArtifactError, match="size mismatch"):
        validate_graph_v1(valid[:-1])

    # 2. Extra trailing byte
    with pytest.raises(CorruptArtifactError, match="size mismatch"):
        validate_graph_v1(valid + b"\x00")

    # 3. Bad magic
    bad_magic = bytearray(valid)
    bad_magic[:8] = b"BADMAGIC"
    with pytest.raises(CorruptArtifactError, match="magic"):
        validate_graph_v1(bad_magic)

    # 4. Bad version
    bad_ver = bytearray(valid)
    struct.pack_into("<I", bad_ver, 8, 99)
    with pytest.raises(CorruptArtifactError, match="version"):
        validate_graph_v1(bad_ver)

    # 5. Wrong endianness tag
    bad_end = bytearray(valid)
    struct.pack_into("<I", bad_end, 12, 0x04030201)
    with pytest.raises(CorruptArtifactError, match="endian_tag"):
        validate_graph_v1(bad_end)

    # 6. CRC32 mismatch (payload bit flip without updating trailer)
    bad_crc = bytearray(valid)
    bad_crc[GRAPH_V1_HEADER_SIZE + 4] ^= 0x01
    with pytest.raises(CorruptArtifactError, match="CRC32"):
        validate_graph_v1(bad_crc)


def test_compile_native_kernel_o3_and_sanitizer(tmp_path: Path) -> None:
    o3_bin = tmp_path / "mosca_lif_o3"
    log_p = tmp_path / "compile.log"
    json_p = tmp_path / "compiler.json"
    res_o3 = compile_native_kernel(o3_bin, sanitizer=False, log_path=log_p, compiler_json_path=json_p)
    assert res_o3["success"] is True
    assert res_o3["returncode"] == 0
    assert o3_bin.is_file()
    assert log_p.is_file()
    meta = read_json(json_p)
    assert meta["success"] is True
    assert meta["bin_sha256"] == res_o3["bin_sha256"]

    asan_bin = tmp_path / "mosca_lif_asan"
    res_asan = compile_native_kernel(asan_bin, sanitizer=True)
    assert res_asan["success"] is True
    assert asan_bin.is_file()


def test_encode_inputs_v1_layout() -> None:
    arr = np.ones((2, 5, 4), dtype=np.float32) * 0.5
    blob = encode_inputs_v1(arr, q_shift=10)
    assert blob[:8] == b"MOSCAIV1"
    assert len(blob) == 28 + 2 * 5 * 4 * 4
