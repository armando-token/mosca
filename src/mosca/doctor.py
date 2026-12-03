"""Environment probe (`mosca doctor`) generating `env.json` and double-run determinism check."""

from __future__ import annotations

import hashlib
import socket
from pathlib import Path
from typing import Any

import numpy as np

from mosca.artifacts import EnvReport, read_json, write_json
from mosca.runtime import (
    THREAD_ENV_VARS,
    check_low_power_mode,
    check_memory_pressure,
    configure_threads,
    find_repo_root,
    get_git_info,
    probe_hardware_os,
    probe_toolchains,
    set_cv2_threads,
    sha256_file,
    utc_now_iso,
)
from mosca.seeds import derive_seed, make_rng


def _synthetic_visual_fixture_eval(master_seed: int = 20261203) -> dict[str, Any]:
    """Deterministic double-callable synthetic looming fixture check (no external deps)."""
    rng = make_rng(master_seed, "doctor_fixture", "smoke", "session_0", "looming")
    t_steps, height, width = 10, 32, 32
    yy, xx = np.mgrid[0:height, 0:width]
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    dx = xx - cx
    dy = yy - cy
    dist = np.sqrt(dx * dx + dy * dy) + 1e-6
    r_hat_x = dx / dist
    r_hat_y = dy / dist

    radial_scores: list[float] = []
    frame_hashes: list[str] = []
    for t in range(t_steps):
        radius = 3.0 + 0.8 * t
        frame = np.where(dist <= radius, 40, 200).astype(np.float32)
        noise = rng.normal(0.0, 1.5, size=(height, width)).astype(np.float32)
        frame_u8 = np.clip(frame + noise, 0, 255).astype(np.uint8)
        frame_hashes.append(hashlib.sha256(frame_u8.tobytes()).hexdigest()[:16])
        # Radial gradient surrogate matching expanding dark disc
        gy, gx = np.gradient(frame_u8.astype(np.float32))
        div = float(np.sum(gx * r_hat_x + gy * r_hat_y))
        radial_scores.append(round(div, 6))

    score = float(np.mean(radial_scores))
    decision = "ALERT" if score > 0.0 else "QUIET"
    return {
        "seed": str(derive_seed(master_seed, "doctor_fixture", "smoke", "session_0", "looming")),
        "frame_hashes": frame_hashes,
        "radial_scores": radial_scores,
        "mean_score": round(score, 6),
        "decision": decision,
    }


def run_determinism_smoke_check(master_seed: int = 20261203) -> bool:
    """Execute synthetic fixture twice and verify exact equality of functional outputs."""
    out_a = _synthetic_visual_fixture_eval(master_seed=master_seed)
    out_b = _synthetic_visual_fixture_eval(master_seed=master_seed)
    return out_a == out_b


def _probe_blas_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "numpy_version": np.__version__,
        "thread_env": {var: __import__("os").environ.get(var) for var in THREAD_ENV_VARS},
    }
    try:
        cfg = np.show_config(mode="dicts")
        if isinstance(cfg, dict):
            build_deps = cfg.get("Build Dependencies", {})
            blas = build_deps.get("blas", {})
            info["blas_name"] = blas.get("name")
            info["blas_version"] = blas.get("version")
    except Exception:
        pass
    return info


def _probe_opencv() -> tuple[str | None, int | None]:
    try:
        import cv2  # noqa: PLC0415

        threads = set_cv2_threads(1)
        return str(cv2.__version__), threads
    except Exception:
        return None, None


def _check_network_ok(offline: bool) -> bool | None:
    if offline:
        return None
    try:
        with socket.create_connection(("github.com", 443), timeout=3.0):
            return True
    except OSError:
        return False


def check_cache_offline_ready(repo_root: Path) -> bool:
    """Verify whether pinned raw FlyWire cache files exist locally."""
    lock_path = repo_root / "data" / "raw" / "inputs.lock.json"
    if not lock_path.is_file():
        return False
    try:
        lock_data = read_json(lock_path)
    except Exception:
        return False
    files = lock_data.get("files") or lock_data.get("entries")
    if not files:
        return False
    if isinstance(files, dict):
        items = list(files.values())
    elif isinstance(files, list):
        items = files
    else:
        return False
    for entry in items:
        if not isinstance(entry, dict):
            return False
        rel_or_abs = entry.get("cache_path") or entry.get("path")
        if not rel_or_abs:
            return False
        p = Path(rel_or_abs)
        if not p.is_absolute():
            p = repo_root / p
        if not p.is_file():
            return False
    return True


def run_doctor(
    *,
    profile: str = "smoke",
    offline: bool = False,
    out_path: Path | str | None = None,
    repo_root: Path | None = None,
) -> EnvReport:
    """Probe Mac Mini hardware/toolchain environment and run double-run determinism check."""
    configure_threads(1)
    root = (repo_root or find_repo_root()).resolve()
    hw = probe_hardware_os()
    tc = probe_toolchains()
    blas_info = _probe_blas_info()
    cv_ver, cv_threads = _probe_opencv()
    git_sha, git_dirty = get_git_info(root)
    lock_path = root / "uv.lock"
    uv_lock_sha = sha256_file(lock_path) if lock_path.is_file() else None
    det_ok = run_determinism_smoke_check()

    report = EnvReport(
        timestamp_utc=utc_now_iso(),
        macos_version=hw["macos_version"],
        build_version=hw["build_version"],
        hw_model=hw["hw_model"],
        arch=hw["arch"],
        total_ram_bytes=hw["total_ram_bytes"],
        free_disk_bytes=hw["free_disk_bytes"],
        cpu_logical=hw["cpu_logical"],
        python_version=hw["python_version"],
        uv_version=tc["uv_version"],
        clang_version=tc["clang_version"],
        clang_available=tc["clang_available"],
        blas_info={**blas_info, "profile": profile},
        opencv_version=cv_ver,
        opencv_threads=cv_threads,
        low_power_mode=check_low_power_mode(),
        memory_pressure=check_memory_pressure(),
        git_sha=git_sha,
        git_dirty=git_dirty,
        uv_lock_sha256=uv_lock_sha,
        network_ok=_check_network_ok(offline),
        cache_offline_ready=check_cache_offline_ready(root),
        determinism_check_passed=det_ok,
    )

    if out_path is not None:
        write_json(out_path, report.to_dict())
    return report
