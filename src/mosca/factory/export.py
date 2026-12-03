"""`graph_v1` binary serializer/validator, `inputs_v1` encoder, C99 compiler wrapper, and runner."""

from __future__ import annotations

import json
import struct
import subprocess
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mosca.artifacts import CorruptArtifactError, write_json
from mosca.factory.lif import (
    CLAMP32_MAX,
    CLAMP32_MIN,
    LIFParams,
    LIFQuantizedParams,
    _unpack_graph_arrays,
    quantize_lif_params,
)
from mosca.runtime import (
    atomic_write_bytes,
    atomic_write_text,
    find_repo_root,
    probe_toolchains,
    sha256_bytes,
    sha256_file,
)

GRAPH_V1_MAGIC: bytes = b"MOSCAGV1"
GRAPH_V1_VERSION: int = 1
GRAPH_V1_ENDIAN_TAG: int = 0x01020304
GRAPH_V1_HEADER_FMT: str = "<8s7I11i4I"
GRAPH_V1_HEADER_SIZE: int = 96

INPUTS_V1_MAGIC: bytes = b"MOSCAIV1"
INPUTS_V1_VERSION: int = 1
INPUTS_V1_HEADER_FMT: str = "<8s5I"
INPUTS_V1_HEADER_SIZE: int = 28

MAX_NODES: int = 1_000_000
MAX_EDGES: int = 20_000_000
MAX_DELAY_STEPS: int = 32


@dataclass(frozen=True)
class GraphV1Header:
    magic: bytes
    version: int
    endian_tag: int
    q_shift: int
    n_nodes: int
    n_edges: int
    n_inputs: int
    n_outputs: int
    dt_q: int
    tau_m_q: int
    tau_exc_q: int
    tau_inh_q: int
    alpha_m_q: int
    alpha_exc_q: int
    alpha_inh_q: int
    v_rest_q: int
    v_thresh_q: int
    v_reset_q: int
    input_scale_q: int
    refractory_steps: int
    delay_steps: int
    readout_window_steps: int
    k_readout: int


def encode_graph_v1(
    *,
    params: LIFParams | LIFQuantizedParams | None = None,
    weight_scale: float = 1.0,
    n_nodes: int | None = None,
    row_ptr: np.ndarray | None = None,
    dst: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    input_nodes: np.ndarray | None = None,
    output_nodes: np.ndarray | None = None,
    node_thresh: np.ndarray | None = None,
    graph: Any = None,
    weights_already_quantized: bool = False,
    thresh_already_quantized: bool = False,
) -> bytes:
    """Serialize CSR graph + LIF parameters into exact 96-byte header + payload + CRC32 `graph_v1` bytes."""
    n_n, rp, ds, w_raw, inp_idx, out_idx, nt_raw = _unpack_graph_arrays(
        n_nodes=n_nodes,
        row_ptr=row_ptr,
        dst=dst,
        weights=weights,
        input_nodes=input_nodes,
        output_nodes=output_nodes,
        node_thresh=node_thresh,
        graph=graph,
    )

    if params is None:
        qp = quantize_lif_params(LIFParams())
    elif isinstance(params, LIFParams):
        qp = quantize_lif_params(params)
    else:
        qp = params

    n_edges = int(ds.size)
    n_inputs = int(inp_idx.size)
    n_outputs = int(out_idx.size)

    if not (1 <= n_n <= MAX_NODES):
        raise ValueError(f"n_nodes out of range [1, {MAX_NODES}]: {n_n}")
    if not (0 <= n_edges <= MAX_EDGES):
        raise ValueError(f"n_edges out of range [0, {MAX_EDGES}]: {n_edges}")
    if not (0 <= qp.delay_steps <= MAX_DELAY_STEPS):
        raise ValueError(f"delay_steps out of range [0, {MAX_DELAY_STEPS}]: {qp.delay_steps}")
    if not (1 <= qp.q_shift <= 20):
        raise ValueError(f"q_shift out of range [1, 20]: {qp.q_shift}")

    q_scale = float(1 << qp.q_shift)
    if weights_already_quantized:
        weights_q = np.asarray(w_raw, dtype="<i4")
    else:
        w_f = np.nan_to_num(np.asarray(w_raw, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        weights_q = np.clip(np.rint(w_f * float(weight_scale) * q_scale), CLAMP32_MIN, CLAMP32_MAX).astype("<i4")

    if nt_raw is None:
        node_thresh_q = np.full((n_n,), qp.v_thresh_q, dtype="<i4")
    elif thresh_already_quantized:
        node_thresh_q = np.asarray(nt_raw, dtype="<i4")
    else:
        nt_f = np.nan_to_num(np.asarray(nt_raw, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        node_thresh_q = np.clip(np.rint(nt_f * q_scale), CLAMP32_MIN, CLAMP32_MAX).astype("<i4")

    header = struct.pack(
        GRAPH_V1_HEADER_FMT,
        GRAPH_V1_MAGIC,
        GRAPH_V1_VERSION,
        GRAPH_V1_ENDIAN_TAG,
        int(qp.q_shift),
        n_n,
        n_edges,
        n_inputs,
        n_outputs,
        int(qp.dt_q),
        int(qp.tau_m_q),
        int(qp.tau_exc_q),
        int(qp.tau_inh_q),
        int(qp.alpha_m_q),
        int(qp.alpha_exc_q),
        int(qp.alpha_inh_q),
        int(qp.v_rest_q),
        int(qp.v_thresh_q),
        int(qp.v_reset_q),
        int(qp.input_scale_q),
        int(qp.refractory_steps),
        int(qp.delay_steps),
        int(qp.readout_window_steps),
        int(qp.k_readout),
    )
    assert len(header) == GRAPH_V1_HEADER_SIZE

    payload_parts = [
        header,
        np.asarray(rp, dtype="<u4").tobytes(),
        np.asarray(ds, dtype="<u4").tobytes(),
        np.asarray(weights_q, dtype="<i4").tobytes(),
        np.asarray(inp_idx, dtype="<u4").tobytes(),
        np.asarray(out_idx, dtype="<u4").tobytes(),
        np.asarray(node_thresh_q, dtype="<i4").tobytes(),
    ]
    body = b"".join(payload_parts)
    crc = zlib.crc32(body) & 0xFFFFFFFF
    return body + struct.pack("<I", crc)


def write_graph_v1(path: Path | str, **kwargs: Any) -> tuple[Path, str]:
    """Encode and atomically write a `graph_v1` binary file, returning `(path, sha256)`."""
    blob = encode_graph_v1(**kwargs)
    out_path = atomic_write_bytes(path, blob)
    return out_path, sha256_bytes(blob)


def validate_graph_v1(data_or_path: bytes | bytearray | Path | str) -> GraphV1Header:
    """Validate `graph_v1` header, payload bounds, exact size, CSR invariants, and CRC32."""
    if isinstance(data_or_path, (Path, str)):
        raw = Path(data_or_path).read_bytes()
    else:
        raw = bytes(data_or_path)

    if len(raw) < GRAPH_V1_HEADER_SIZE + 4:
        raise CorruptArtifactError(f"graph_v1 too small: {len(raw)} bytes")

    unpacked = struct.unpack(GRAPH_V1_HEADER_FMT, raw[:GRAPH_V1_HEADER_SIZE])
    hdr = GraphV1Header(*unpacked)

    if hdr.magic != GRAPH_V1_MAGIC:
        raise CorruptArtifactError(f"Invalid graph_v1 magic: {hdr.magic!r}")
    if hdr.version != GRAPH_V1_VERSION:
        raise CorruptArtifactError(f"Invalid graph_v1 version: {hdr.version}")
    if hdr.endian_tag != GRAPH_V1_ENDIAN_TAG:
        raise CorruptArtifactError(f"Invalid graph_v1 endian_tag: 0x{hdr.endian_tag:08x}")
    if not (1 <= hdr.q_shift <= 20):
        raise CorruptArtifactError(f"Invalid q_shift: {hdr.q_shift}")
    if not (1 <= hdr.n_nodes <= MAX_NODES):
        raise CorruptArtifactError(f"n_nodes out of range: {hdr.n_nodes}")
    if not (0 <= hdr.n_edges <= MAX_EDGES):
        raise CorruptArtifactError(f"n_edges out of range: {hdr.n_edges}")
    if hdr.n_inputs > MAX_NODES or hdr.n_outputs > MAX_NODES:
        raise CorruptArtifactError("n_inputs or n_outputs exceeds MAX_NODES")
    if hdr.delay_steps > MAX_DELAY_STEPS:
        raise CorruptArtifactError(f"delay_steps out of range: {hdr.delay_steps}")

    expected_size = (
        GRAPH_V1_HEADER_SIZE
        + (hdr.n_nodes + 1) * 4
        + hdr.n_edges * 8
        + (hdr.n_inputs + hdr.n_outputs) * 4
        + hdr.n_nodes * 4
        + 4
    )
    if len(raw) != expected_size:
        raise CorruptArtifactError(f"graph_v1 size mismatch: got {len(raw)}, expected {expected_size}")

    expected_crc = struct.unpack("<I", raw[-4:])[0]
    actual_crc = zlib.crc32(raw[:-4]) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise CorruptArtifactError(
            f"graph_v1 CRC32 mismatch: expected 0x{expected_crc:08x}, got 0x{actual_crc:08x}"
        )

    off = GRAPH_V1_HEADER_SIZE
    rp_end = off + (hdr.n_nodes + 1) * 4
    row_ptr = np.frombuffer(raw[off:rp_end], dtype="<u4")
    off = rp_end
    dst_end = off + hdr.n_edges * 4
    dst = np.frombuffer(raw[off:dst_end], dtype="<u4")
    off = dst_end + hdr.n_edges * 4  # skip weights_q
    inp_end = off + hdr.n_inputs * 4
    input_nodes = np.frombuffer(raw[off:inp_end], dtype="<u4")
    off = inp_end
    out_end = off + hdr.n_outputs * 4
    output_nodes = np.frombuffer(raw[off:out_end], dtype="<u4")

    if int(row_ptr[0]) != 0 or int(row_ptr[-1]) != hdr.n_edges:
        raise CorruptArtifactError("Invalid CSR row_ptr endpoints")
    if np.any(row_ptr[1:] < row_ptr[:-1]):
        raise CorruptArtifactError("Non-monotonic CSR row_ptr")
    if hdr.n_edges > 0 and int(np.max(dst)) >= hdr.n_nodes:
        raise CorruptArtifactError("CSR dst index >= n_nodes")
    if hdr.n_inputs > 0 and int(np.max(input_nodes)) >= hdr.n_nodes:
        raise CorruptArtifactError("input_nodes index >= n_nodes")
    if hdr.n_outputs > 0 and int(np.max(output_nodes)) >= hdr.n_nodes:
        raise CorruptArtifactError("output_nodes index >= n_nodes")

    return hdr


def encode_inputs_v1(
    inputs: np.ndarray,
    *,
    q_shift: int = 10,
    already_quantized: bool = False,
) -> bytes:
    """Encode `(n_clips, n_steps, n_inputs)` stimulus array into `MOSCAIV1` binary bytes."""
    arr = np.asarray(inputs)
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D inputs (n_clips, n_steps, n_inputs), got {arr.shape}")

    n_clips, n_steps, n_inputs = arr.shape
    if already_quantized:
        q_arr = np.asarray(arr, dtype="<i4")
    else:
        scale = float(1 << int(q_shift))
        f_arr = np.nan_to_num(np.asarray(arr, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        q_arr = np.clip(np.rint(f_arr * scale), CLAMP32_MIN, CLAMP32_MAX).astype("<i4")

    hdr = struct.pack(
        INPUTS_V1_HEADER_FMT,
        INPUTS_V1_MAGIC,
        INPUTS_V1_VERSION,
        GRAPH_V1_ENDIAN_TAG,
        int(n_clips),
        int(n_steps),
        int(n_inputs),
    )
    assert len(hdr) == INPUTS_V1_HEADER_SIZE
    return hdr + np.ascontiguousarray(q_arr, dtype="<i4").tobytes()


def write_inputs_v1(
    path: Path | str,
    inputs: np.ndarray,
    *,
    q_shift: int = 10,
    already_quantized: bool = False,
) -> Path:
    """Atomically write `MOSCAIV1` binary input batch."""
    blob = encode_inputs_v1(inputs, q_shift=q_shift, already_quantized=already_quantized)
    return atomic_write_bytes(path, blob)


def compile_native_kernel(
    out_bin_path: Path | str,
    *,
    repo_root: Path | None = None,
    sanitizer: bool = False,
    log_path: Path | str | None = None,
    compiler_json_path: Path | str | None = None,
    compiler: str = "clang",
) -> dict[str, Any]:
    """Compile `native/main.c` + `native/lif_kernel.c` with strict C99 flags."""
    root = (repo_root or find_repo_root()).resolve()
    native_dir = root / "native"
    main_c = native_dir / "main.c"
    kernel_c = native_dir / "lif_kernel.c"
    out_bin = Path(out_bin_path)
    out_bin.parent.mkdir(parents=True, exist_ok=True)

    flags = ["-std=c99", "-Wall", "-Wextra", "-Werror"]
    if sanitizer:
        flags.extend(["-O1", "-g", "-fsanitize=address,undefined"])
    else:
        flags.append("-O3")

    cmd = [compiler, *flags, str(main_c), str(kernel_c), "-lm", "-o", str(out_bin)]
    tc = probe_toolchains()

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
        returncode = int(proc.returncode)
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
    except OSError as exc:
        returncode = 127
        stdout = ""
        stderr = str(exc)

    success = bool(returncode == 0 and out_bin.is_file())
    bin_sha = sha256_file(out_bin) if success else None

    if log_path is not None:
        log_text = (
            f"cmd: {' '.join(cmd)}\n"
            f"returncode: {returncode}\n"
            f"--- stdout ---\n{stdout}\n"
            f"--- stderr ---\n{stderr}\n"
        )
        atomic_write_text(log_path, log_text)

    meta = {
        "success": success,
        "sanitizer": bool(sanitizer),
        "cmd": cmd,
        "returncode": returncode,
        "compiler": compiler,
        "compiler_version": tc.get("clang_version"),
        "clang_available": tc.get("clang_available"),
        "bin_path": str(out_bin) if success else None,
        "bin_sha256": bin_sha,
        "stdout": stdout,
        "stderr": stderr,
    }
    if compiler_json_path is not None:
        write_json(compiler_json_path, meta)
    return meta


def run_native_kernel(
    bin_path: Path | str,
    graph_v1_path: Path | str,
    inputs_bin_path: Path | str,
    *,
    bench_reps: int = 1,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Execute compiled C99 binary on `(graph_v1, inputs_v1)` and parse JSON results."""
    cmd = [
        str(bin_path),
        str(graph_v1_path),
        str(inputs_bin_path),
        "--bench-reps",
        str(int(bench_reps)),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Native kernel exited with code {proc.returncode}: {proc.stderr.strip() or proc.stdout.strip()}"
        )
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON from native kernel: {exc}\nOutput: {proc.stdout[:400]}") from exc


def verify_double_rebuild_equivalence(
    work_dir: Path | str,
    *,
    graph_kwargs: dict[str, Any],
    inputs: np.ndarray,
    q_shift: int = 10,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Compile C99 twice in separate directories, export graph_v1 twice, and verify exact equivalence."""
    base = Path(work_dir)
    dir_a = base / "build_a"
    dir_b = base / "build_b"
    dir_a.mkdir(parents=True, exist_ok=True)
    dir_b.mkdir(parents=True, exist_ok=True)

    comp_a = compile_native_kernel(
        dir_a / "mosca_lif",
        repo_root=repo_root,
        log_path=dir_a / "compile.log",
        compiler_json_path=dir_a / "compiler.json",
    )
    comp_b = compile_native_kernel(
        dir_b / "mosca_lif",
        repo_root=repo_root,
        log_path=dir_b / "compile.log",
        compiler_json_path=dir_b / "compiler.json",
    )
    if not comp_a["success"] or not comp_b["success"]:
        return {
            "passed": False,
            "reason": "compile_failed",
            "compile_a": comp_a,
            "compile_b": comp_b,
        }

    g_a, sha_a = write_graph_v1(dir_a / "graph.gv1", **graph_kwargs)
    g_b, sha_b = write_graph_v1(dir_b / "graph.gv1", **graph_kwargs)
    inp_a = write_inputs_v1(dir_a / "inputs.iv1", inputs, q_shift=q_shift)
    inp_b = write_inputs_v1(dir_b / "inputs.iv1", inputs, q_shift=q_shift)

    res_a = run_native_kernel(comp_a["bin_path"], g_a, inp_a)
    res_b = run_native_kernel(comp_b["bin_path"], g_b, inp_b)

    keys = ("decision", "output_spikes", "max_window_spikes", "total_spikes", "saturation_count", "first_alert_step")
    clips_a = [{k: c[k] for k in keys} for c in res_a["clips"]]
    clips_b = [{k: c[k] for k in keys} for c in res_b["clips"]]

    crc_match = res_a["crc32"] == res_b["crc32"]
    sha_match = sha_a == sha_b
    clips_match = clips_a == clips_b

    return {
        "passed": bool(crc_match and sha_match and clips_match),
        "graph_sha_match": sha_match,
        "crc32_match": crc_match,
        "outputs_match": clips_match,
        "crc32_a": res_a["crc32"],
        "crc32_b": res_b["crc32"],
        "graph_sha256": sha_a,
        "n_clips": len(clips_a),
    }
