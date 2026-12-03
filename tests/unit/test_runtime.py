"""Unit tests for mosca.runtime."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from mosca.runtime import (
    THREAD_ENV_VARS,
    RunLock,
    RunLockError,
    atomic_write_bytes,
    atomic_write_text,
    check_low_power_mode,
    check_memory_pressure,
    compute_config_hash,
    configure_threads,
    get_rss_mib,
    load_configs,
    set_cv2_threads,
)


def test_thread_pinning_on_import() -> None:
    import mosca  # noqa: F401

    for var in THREAD_ENV_VARS:
        assert os.environ.get(var) == "1"

    applied = configure_threads(1)
    assert all(v == "1" for v in applied.values())

    cv_threads = set_cv2_threads(1)
    assert cv_threads == 1


def test_rss_and_macos_probes() -> None:
    rss = get_rss_mib()
    assert isinstance(rss, float)
    assert rss > 0.0

    lpm = check_low_power_mode()
    assert lpm is None or isinstance(lpm, bool)

    mp = check_memory_pressure()
    assert mp is None or isinstance(mp, str)


def test_atomic_write_leaves_no_temp_files(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "artifact.txt"
    atomic_write_text(target, "first-version\n")
    assert target.read_text(encoding="utf-8") == "first-version\n"

    atomic_write_bytes(target, b"second-version\n")
    assert target.read_bytes() == b"second-version\n"

    leftover = [p.name for p in target.parent.iterdir() if ".tmp." in p.name]
    assert leftover == []


def test_run_lock_exclusivity(tmp_path: Path) -> None:
    lock_file = tmp_path / "runs" / "r1" / ".run.lock"
    lock1 = RunLock(lock_file)
    lock2 = RunLock(lock_file)

    lock1.acquire()
    try:
        with pytest.raises(RunLockError):
            lock2.acquire()
    finally:
        lock1.release()

    # Reacquiring after release must succeed
    with lock2:
        assert lock_file.is_file()


def test_load_configs_and_hash() -> None:
    configs = load_configs()
    assert set(configs.keys()) == {"base", "factory", "wake", "governor", "thresholds"}
    smoke = configs["base"]["profiles"]["smoke"]
    standard = configs["base"]["profiles"]["standard"]
    assert smoke["bootstrap_resamples"] == 200
    assert standard["bootstrap_resamples"] == 2000
    assert standard["factory_level_b_holdout"] == 240
    assert standard["governor_toy_tasks"] == 18

    h_smoke = compute_config_hash(configs, profile="smoke")
    h_std = compute_config_hash(configs, profile="standard")
    assert len(h_smoke) == 64
    assert h_smoke != h_std
