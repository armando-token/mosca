"""Sequential stage supervisor with lazy registry, --resume validation, locks, and heartbeats."""

from __future__ import annotations

import importlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from mosca.artifacts import (
    CorruptArtifactError,
    PipelineStatus,
    StageStatus,
    read_json,
    write_json,
)
from mosca.doctor import check_cache_offline_ready, run_doctor
from mosca.runtime import (
    RunLock,
    RunLockError,
    compute_config_hash,
    configure_threads,
    find_repo_root,
    get_code_fingerprint,
    load_configs,
    sha256_file,
    utc_now_iso,
)

VALID_STAGES = ("factory", "wake", "governor", "compare")

STAGE_REGISTRY: dict[str, tuple[str, str]] = {
    "factory": ("mosca.factory.eval", "01_factory"),
    "wake": ("mosca.wake.eval", "02_wake"),
    "governor": ("mosca.governor.eval", "03_governor"),
    "compare": ("mosca.compare.report", "04_compare"),
}

STAGE_UPSTREAM_ARTIFACTS: dict[str, list[tuple[str, str]]] = {
    "factory": [],
    "wake": [("01_factory", "shared_reflex.json"), ("01_factory", "stage.json")],
    "governor": [("02_wake", "stage.json")],
    "compare": [
        ("01_factory", "stage.json"),
        ("02_wake", "stage.json"),
        ("03_governor", "stage.json"),
    ],
}


@dataclass
class StageContext:
    """Execution context passed to every stage `run_stage(ctx)` entrypoint."""

    run_id: str
    profile: str
    stage: str
    run_dir: Path
    stage_dir: Path
    env_dir: Path
    repo_root: Path
    configs: dict[str, Any]
    profile_config: dict[str, Any]
    code_sha: str
    config_hash: str
    dataset_lock_hash: str
    offline: bool = False
    enable_local_vlm: bool = False
    upstream_hashes: dict[str, str] = field(default_factory=dict)
    master_seed: int = 20261203

    def to_serializable(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "profile": self.profile,
            "stage": self.stage,
            "run_dir": str(self.run_dir),
            "stage_dir": str(self.stage_dir),
            "env_dir": str(self.env_dir),
            "repo_root": str(self.repo_root),
            "configs": self.configs,
            "profile_config": self.profile_config,
            "code_sha": self.code_sha,
            "config_hash": self.config_hash,
            "dataset_lock_hash": self.dataset_lock_hash,
            "offline": self.offline,
            "enable_local_vlm": self.enable_local_vlm,
            "upstream_hashes": self.upstream_hashes,
            "master_seed": self.master_seed,
        }

    @classmethod
    def from_serializable(cls, data: dict[str, Any]) -> "StageContext":
        return cls(
            run_id=data["run_id"],
            profile=data["profile"],
            stage=data["stage"],
            run_dir=Path(data["run_dir"]),
            stage_dir=Path(data["stage_dir"]),
            env_dir=Path(data["env_dir"]),
            repo_root=Path(data["repo_root"]),
            configs=data["configs"],
            profile_config=data["profile_config"],
            code_sha=data["code_sha"],
            config_hash=data["config_hash"],
            dataset_lock_hash=data["dataset_lock_hash"],
            offline=bool(data.get("offline", False)),
            enable_local_vlm=bool(data.get("enable_local_vlm", False)),
            upstream_hashes=dict(data.get("upstream_hashes") or {}),
            master_seed=int(data.get("master_seed", 20261203)),
        )


def parse_sequence(sequence_str: str | Sequence[str]) -> list[str]:
    """Parse and validate requested stage sequence."""
    if isinstance(sequence_str, str):
        items = [part.strip().lower() for part in sequence_str.split(",") if part.strip()]
    else:
        items = [str(part).strip().lower() for part in sequence_str if str(part).strip()]
    if not items:
        raise ValueError("Stage sequence cannot be empty")
    invalid = [s for s in items if s not in STAGE_REGISTRY]
    if invalid:
        raise ValueError(f"Unknown stages {invalid}; valid stages: {list(VALID_STAGES)}")
    deduped: list[str] = []
    for item in items:
        if item not in deduped:
            deduped.append(item)
    return deduped


def compute_dataset_lock_hash(repo_root: Path) -> str:
    lock_path = repo_root / "data" / "raw" / "inputs.lock.json"
    if lock_path.is_file():
        return sha256_file(lock_path)
    return "missing"


def compute_upstream_hashes(run_dir: Path, stage: str) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for folder, fname in STAGE_UPSTREAM_ARTIFACTS.get(stage, []):
        p = run_dir / folder / fname
        key = f"{folder}/{fname}"
        hashes[key] = sha256_file(p) if p.is_file() else "missing"
    return hashes


def validate_resume_checkpoint(
    stage_json_path: Path,
    *,
    expected_code_sha: str,
    expected_config_hash: str,
    expected_dataset_lock_hash: str,
    expected_upstream_hashes: dict[str, str],
) -> tuple[bool, str]:
    """Validate whether an existing `stage.json` allows skipping via `--resume`."""
    if not stage_json_path.is_file():
        return False, "missing_stage_json"
    try:
        raw = read_json(stage_json_path)
        status = StageStatus.from_dict(raw)
    except CorruptArtifactError as exc:
        return False, f"corrupt_stage_json:{exc}"

    if status.execution_status != "complete":
        return False, f"incomplete_execution_status:{status.execution_status}"
    if status.code_git_sha != expected_code_sha:
        return False, "code_sha_mismatch"
    if status.config_hash != expected_config_hash:
        return False, "config_hash_mismatch"
    if status.input_hashes.get("dataset_lock_hash") != expected_dataset_lock_hash:
        return False, "dataset_lock_hash_mismatch"
    for key, val in expected_upstream_hashes.items():
        if status.input_hashes.get(key) != val:
            return False, f"upstream_hash_mismatch:{key}"
    return True, "valid"


def validate_unit_checkpoint(
    checkpoint_path: Path,
    *,
    expected_code_sha: str,
    expected_config_hash: str,
    expected_dataset_lock_hash: str,
    expected_scenario_hash: str,
    expected_input_hashes: dict[str, str] | None = None,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Validate a per-world/arm checkpoint file for `--resume`."""
    if not checkpoint_path.is_file():
        return False, "missing_checkpoint", None
    try:
        data = read_json(checkpoint_path)
    except CorruptArtifactError as exc:
        return False, f"corrupt_checkpoint:{exc}", None

    if not bool(data.get("completed_events_ok", False)):
        return False, "incomplete_events", None
    if str(data.get("code_sha", "")) != expected_code_sha:
        return False, "code_sha_mismatch", None
    if str(data.get("config_hash", "")) != expected_config_hash:
        return False, "config_hash_mismatch", None
    if str(data.get("dataset_lock_hash", "")) != expected_dataset_lock_hash:
        return False, "dataset_lock_hash_mismatch", None
    if str(data.get("scenario_hash", "")) != expected_scenario_hash:
        return False, "scenario_hash_mismatch", None
    stored_inputs = dict(data.get("input_hashes") or {})
    for key, val in (expected_input_hashes or {}).items():
        if stored_inputs.get(key) != val:
            return False, f"input_hash_mismatch:{key}", None
    return True, "valid", data


class SignalInterruptFlag:
    """Context manager trapping SIGINT/SIGTERM into an inspectable flag and restoring handlers on exit."""

    def __init__(self) -> None:
        self.interrupted = False
        self.signal_name: str | None = None
        self._prev_sigint: Any = None
        self._prev_sigterm: Any = None

    def _handle(self, signum: int, _frame: Any) -> None:
        self.interrupted = True
        try:
            self.signal_name = signal.Signals(signum).name
        except Exception:
            self.signal_name = str(signum)

    def __enter__(self) -> "SignalInterruptFlag":
        try:
            self._prev_sigint = signal.getsignal(signal.SIGINT)
            self._prev_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGINT, self._handle)
            signal.signal(signal.SIGTERM, self._handle)
        except ValueError:
            # Non-main thread cannot install signal handlers
            self._prev_sigint = None
            self._prev_sigterm = None
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._prev_sigint is not None:
            try:
                signal.signal(signal.SIGINT, self._prev_sigint)
            except Exception:
                pass
        if self._prev_sigterm is not None:
            try:
                signal.signal(signal.SIGTERM, self._prev_sigterm)
            except Exception:
                pass


def _write_heartbeat(
    heartbeat_path: Path,
    *,
    run_id: str,
    stage: str,
    pid: int,
    state: str,
    elapsed_s: float,
) -> None:
    write_json(
        heartbeat_path,
        {
            "run_id": run_id,
            "stage": stage,
            "pid": pid,
            "state": state,
            "elapsed_s": round(elapsed_s, 3),
            "timestamp_utc": utc_now_iso(),
        },
    )


def _normalize_stage_result(
    raw_result: Any,
    *,
    ctx: StageContext,
    started_utc: str,
    duration_s: float,
) -> StageStatus:
    finished_utc = utc_now_iso()
    input_hashes = {
        "dataset_lock_hash": ctx.dataset_lock_hash,
        **ctx.upstream_hashes,
    }
    if isinstance(raw_result, StageStatus):
        raw_result.input_hashes = {**input_hashes, **raw_result.input_hashes}
        raw_result.code_git_sha = ctx.code_sha
        raw_result.config_hash = ctx.config_hash
        return raw_result
    if isinstance(raw_result, dict):
        return StageStatus(
            stage=ctx.stage,
            run_id=ctx.run_id,
            execution_status=str(raw_result.get("execution_status", "complete")),
            technical_verdict=str(raw_result.get("technical_verdict", "untested")),
            started_utc=str(raw_result.get("started_utc", started_utc)),
            finished_utc=str(raw_result.get("finished_utc", finished_utc)),
            duration_s=float(raw_result.get("duration_s", duration_s)),
            inputs=dict(raw_result.get("inputs") or {"profile": ctx.profile}),
            input_hashes={**input_hashes, **dict(raw_result.get("input_hashes") or {})},
            code_git_sha=ctx.code_sha,
            config_hash=ctx.config_hash,
            seeds=dict(raw_result.get("seeds") or {"master_seed": ctx.master_seed}),
            metrics_summary=dict(raw_result.get("metrics_summary") or {}),
            pending_reasons=list(raw_result.get("pending_reasons") or []),
            error_log_path=raw_result.get("error_log_path"),
        )
    raise CorruptArtifactError(f"Unsupported stage return type from {ctx.stage}: {type(raw_result).__name__}")


def _is_missing_stage_impl_error(exc: BaseException, module_name: str) -> bool:
    if isinstance(exc, ModuleNotFoundError):
        missing = exc.name or ""
        pkg_prefix = ".".join(module_name.split(".")[:2])
        return missing == module_name or missing == pkg_prefix or module_name.startswith(missing + ".")
    return False


def invoke_stage_in_process(ctx: StageContext) -> StageStatus:
    """Lazy-import stage module and execute `run_stage(ctx)` in current process."""
    module_name, _ = STAGE_REGISTRY[ctx.stage]
    started_utc = utc_now_iso()
    t0 = time.monotonic()
    input_hashes = {
        "dataset_lock_hash": ctx.dataset_lock_hash,
        **ctx.upstream_hashes,
    }

    try:
        mod = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if _is_missing_stage_impl_error(exc, module_name):
            return StageStatus(
                stage=ctx.stage,
                run_id=ctx.run_id,
                execution_status="blocked",
                technical_verdict="untested",
                started_utc=started_utc,
                finished_utc=utc_now_iso(),
                duration_s=round(time.monotonic() - t0, 4),
                inputs={"profile": ctx.profile, "module": module_name},
                input_hashes=input_hashes,
                code_git_sha=ctx.code_sha,
                config_hash=ctx.config_hash,
                seeds={"master_seed": ctx.master_seed},
                metrics_summary={},
                pending_reasons=["missing_stage_implementation"],
                error_log_path=None,
            )
        err_path = ctx.stage_dir / "error.log"
        err_path.parent.mkdir(parents=True, exist_ok=True)
        err_path.write_text(traceback.format_exc(), encoding="utf-8")
        return StageStatus(
            stage=ctx.stage,
            run_id=ctx.run_id,
            execution_status="blocked",
            technical_verdict="untested",
            started_utc=started_utc,
            finished_utc=utc_now_iso(),
            duration_s=round(time.monotonic() - t0, 4),
            inputs={"profile": ctx.profile, "module": module_name},
            input_hashes=input_hashes,
            code_git_sha=ctx.code_sha,
            config_hash=ctx.config_hash,
            seeds={"master_seed": ctx.master_seed},
            metrics_summary={},
            pending_reasons=[f"import_error:{type(exc).__name__}"],
            error_log_path=str(err_path),
        )

    run_stage_fn = getattr(mod, "run_stage", None)
    if run_stage_fn is None or not callable(run_stage_fn):
        return StageStatus(
            stage=ctx.stage,
            run_id=ctx.run_id,
            execution_status="blocked",
            technical_verdict="untested",
            started_utc=started_utc,
            finished_utc=utc_now_iso(),
            duration_s=round(time.monotonic() - t0, 4),
            inputs={"profile": ctx.profile, "module": module_name},
            input_hashes=input_hashes,
            code_git_sha=ctx.code_sha,
            config_hash=ctx.config_hash,
            seeds={"master_seed": ctx.master_seed},
            metrics_summary={},
            pending_reasons=["missing_stage_implementation"],
            error_log_path=None,
        )

    try:
        raw_res = run_stage_fn(ctx)
        return _normalize_stage_result(
            raw_res,
            ctx=ctx,
            started_utc=started_utc,
            duration_s=round(time.monotonic() - t0, 4),
        )
    except Exception as exc:
        err_path = ctx.stage_dir / "error.log"
        err_path.parent.mkdir(parents=True, exist_ok=True)
        err_path.write_text(traceback.format_exc(), encoding="utf-8")
        return StageStatus(
            stage=ctx.stage,
            run_id=ctx.run_id,
            execution_status="blocked",
            technical_verdict="untested",
            started_utc=started_utc,
            finished_utc=utc_now_iso(),
            duration_s=round(time.monotonic() - t0, 4),
            inputs={"profile": ctx.profile, "module": module_name},
            input_hashes=input_hashes,
            code_git_sha=ctx.code_sha,
            config_hash=ctx.config_hash,
            seeds={"master_seed": ctx.master_seed},
            metrics_summary={},
            pending_reasons=[f"stage_exception:{type(exc).__name__}"],
            error_log_path=str(err_path),
        )


def run_command_with_timeout(
    cmd: Sequence[str],
    *,
    timeout_s: float,
    grace_s: float = 5.0,
    heartbeat_path: Path | None = None,
    heartbeat_interval_s: float = 10.0,
    run_id: str = "",
    stage: str = "",
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> tuple[int | None, bool, str, str]:
    """Run subprocess with periodic heartbeat and SIGTERM -> grace_s -> SIGKILL timeout."""
    t0 = time.monotonic()
    proc = subprocess.Popen(
        list(cmd),
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    last_hb = -heartbeat_interval_s
    timed_out = False

    try:
        while True:
            now = time.monotonic()
            elapsed = now - t0
            if heartbeat_path is not None and (now - last_hb) >= heartbeat_interval_s:
                _write_heartbeat(
                    heartbeat_path,
                    run_id=run_id,
                    stage=stage,
                    pid=proc.pid,
                    state="running",
                    elapsed_s=elapsed,
                )
                last_hb = now

            ret = proc.poll()
            if ret is not None:
                stdout, stderr = proc.communicate()
                if heartbeat_path is not None:
                    _write_heartbeat(
                        heartbeat_path,
                        run_id=run_id,
                        stage=stage,
                        pid=proc.pid,
                        state="finished",
                        elapsed_s=time.monotonic() - t0,
                    )
                return ret, False, stdout, stderr

            if elapsed >= timeout_s:
                timed_out = True
                if heartbeat_path is not None:
                    _write_heartbeat(
                        heartbeat_path,
                        run_id=run_id,
                        stage=stage,
                        pid=proc.pid,
                        state="timeout_sigterm",
                        elapsed_s=elapsed,
                    )
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    stdout, stderr = proc.communicate(timeout=grace_s)
                    return proc.returncode, timed_out, stdout, stderr
                except subprocess.TimeoutExpired:
                    if heartbeat_path is not None:
                        _write_heartbeat(
                            heartbeat_path,
                            run_id=run_id,
                            stage=stage,
                            pid=proc.pid,
                            state="timeout_sigkill",
                            elapsed_s=time.monotonic() - t0,
                        )
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    stdout, stderr = proc.communicate()
                    return proc.returncode, timed_out, stdout, stderr

            time.sleep(min(0.1, max(0.01, heartbeat_interval_s / 10.0)))
    except KeyboardInterrupt:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=min(2.0, grace_s))
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass
        raise


def _run_stage_subprocess(
    ctx: StageContext,
    *,
    timeout_s: float,
    heartbeat_interval_s: float,
) -> StageStatus:
    """Execute stage in a fresh Python subprocess with timeout and heartbeat."""
    ctx_path = ctx.stage_dir / ".stage_ctx.tmp.json"
    out_path = ctx.stage_dir / ".stage_out.tmp.json"
    heartbeat_path = ctx.stage_dir / "heartbeat.json"
    ctx_path.parent.mkdir(parents=True, exist_ok=True)
    ctx_path.write_text(json.dumps(ctx.to_serializable()), encoding="utf-8")

    started_utc = utc_now_iso()
    t0 = time.monotonic()
    runner_code = (
        "import json, sys; "
        "from pathlib import Path; "
        "from mosca.runner import StageContext, invoke_stage_in_process; "
        "from mosca.artifacts import write_json; "
        "ctx = StageContext.from_serializable(json.loads(Path(sys.argv[1]).read_text())); "
        "st = invoke_stage_in_process(ctx); "
        "write_json(sys.argv[2], st.to_dict())"
    )
    env = os.environ.copy()
    src_path = str(ctx.repo_root / "src")
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_path}:{existing_pp}" if existing_pp else src_path

    try:
        rc, timed_out, stdout, stderr = run_command_with_timeout(
            [sys.executable, "-c", runner_code, str(ctx_path), str(out_path)],
            timeout_s=timeout_s,
            grace_s=5.0,
            heartbeat_path=heartbeat_path,
            heartbeat_interval_s=heartbeat_interval_s,
            run_id=ctx.run_id,
            stage=ctx.stage,
            cwd=ctx.repo_root,
            env=env,
        )
        if timed_out:
            err_path = ctx.stage_dir / "error.log"
            err_path.write_text(
                f"Stage {ctx.stage} timed out after {timeout_s}s\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}\n",
                encoding="utf-8",
            )
            return StageStatus(
                stage=ctx.stage,
                run_id=ctx.run_id,
                execution_status="blocked",
                technical_verdict="untested",
                started_utc=started_utc,
                finished_utc=utc_now_iso(),
                duration_s=round(time.monotonic() - t0, 4),
                inputs={"profile": ctx.profile},
                input_hashes={"dataset_lock_hash": ctx.dataset_lock_hash, **ctx.upstream_hashes},
                code_git_sha=ctx.code_sha,
                config_hash=ctx.config_hash,
                seeds={"master_seed": ctx.master_seed},
                metrics_summary={},
                pending_reasons=[f"stage_timeout:{timeout_s}s"],
                error_log_path=str(err_path),
            )
        if rc != 0 or not out_path.is_file():
            err_path = ctx.stage_dir / "error.log"
            err_path.write_text(
                f"Stage {ctx.stage} subprocess exited {rc}\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}\n",
                encoding="utf-8",
            )
            return StageStatus(
                stage=ctx.stage,
                run_id=ctx.run_id,
                execution_status="blocked",
                technical_verdict="untested",
                started_utc=started_utc,
                finished_utc=utc_now_iso(),
                duration_s=round(time.monotonic() - t0, 4),
                inputs={"profile": ctx.profile},
                input_hashes={"dataset_lock_hash": ctx.dataset_lock_hash, **ctx.upstream_hashes},
                code_git_sha=ctx.code_sha,
                config_hash=ctx.config_hash,
                seeds={"master_seed": ctx.master_seed},
                metrics_summary={},
                pending_reasons=[f"subprocess_exit:{rc}"],
                error_log_path=str(err_path),
            )
        return StageStatus.from_dict(read_json(out_path))
    finally:
        for tmp in (ctx_path, out_path):
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass


def _copy_config_snapshot(repo_root: Path, env_dir: Path) -> None:
    src_cfg = repo_root / "configs"
    dst_cfg = env_dir / "config_snapshot"
    dst_cfg.mkdir(parents=True, exist_ok=True)
    if src_cfg.is_dir():
        for toml_file in sorted(src_cfg.glob("*.toml")):
            shutil.copy2(toml_file, dst_cfg / toml_file.name)


def _best_effort_auto_fetch(repo_root: Path) -> None:
    """Lazy-call `mosca.data.fetch` if available and cache is not yet ready."""
    if check_cache_offline_ready(repo_root):
        return
    try:
        fetch_mod = importlib.import_module("mosca.data.fetch")
    except ModuleNotFoundError:
        return
    fetch_fn = getattr(fetch_mod, "fetch_sources", None) or getattr(fetch_mod, "run_fetch", None)
    if callable(fetch_fn):
        try:
            fetch_fn(sources="flywire-lite", offline=False)
        except Exception:
            pass


def compute_exit_code(stages: dict[str, dict[str, Any]]) -> int:
    """Return 0 if all stages complete, 2 if any partial/blocked."""
    if not stages:
        return 0
    statuses = [str(info.get("execution_status", "blocked")) for info in stages.values()]
    if all(s == "complete" for s in statuses):
        return 0
    return 2


def run_pipeline(
    *,
    sequence: str | Sequence[str],
    profile: str,
    run_id: str,
    resume: bool = False,
    offline: bool = False,
    enable_local_vlm: bool = False,
    inject_fault: str | None = None,
    repo_root: Path | None = None,
    runs_root: Path | None = None,
    use_subprocess: bool = True,
) -> tuple[int, PipelineStatus]:
    """Run requested stages sequentially with locking, env probe, --resume, and fault injection."""
    configure_threads(1)
    root = (repo_root or find_repo_root()).resolve()
    try:
        stage_list = parse_sequence(sequence)
    except ValueError:
        placeholder = PipelineStatus(
            run_id=run_id,
            profile=profile,
            started_utc=utc_now_iso(),
            updated_utc=utc_now_iso(),
            exit_code=1,
            overall_execution_status="failed",
            stages={},
            active_lock_pid=None,
        )
        return 1, placeholder

    configs = load_configs(root / "configs")
    profiles = configs["base"].get("profiles", {})
    if profile not in profiles:
        placeholder = PipelineStatus(
            run_id=run_id,
            profile=profile,
            started_utc=utc_now_iso(),
            updated_utc=utc_now_iso(),
            exit_code=1,
            overall_execution_status="failed",
            stages={},
            active_lock_pid=None,
        )
        return 1, placeholder

    profile_cfg = profiles[profile]
    master_seed = int(configs["base"].get("general", {}).get("master_seed", 20261203))
    heartbeat_interval_s = float(configs["base"].get("general", {}).get("heartbeat_interval_s", 10.0))
    stage_timeouts = profile_cfg.get("stage_timeouts_s", {})

    base_runs_dir = (runs_root or (root / "runs")).resolve()
    run_dir = base_runs_dir / run_id
    lock_path = run_dir / ".run.lock"
    pipeline_status_path = run_dir / "pipeline_status.json"

    try:
        run_dir.mkdir(parents=True, exist_ok=True)
        lock = RunLock(lock_path)
        lock.acquire()
    except (OSError, RunLockError):
        placeholder = PipelineStatus(
            run_id=run_id,
            profile=profile,
            started_utc=utc_now_iso(),
            updated_utc=utc_now_iso(),
            exit_code=1,
            overall_execution_status="failed",
            stages={},
            active_lock_pid=None,
        )
        return 1, placeholder

    try:
        started_utc = utc_now_iso()
        existing_stages: dict[str, dict[str, Any]] = {}
        if resume and pipeline_status_path.is_file():
            try:
                prev = PipelineStatus.from_dict(read_json(pipeline_status_path))
                started_utc = prev.started_utc
                existing_stages = dict(prev.stages)
            except CorruptArtifactError:
                # Non-recoverable corrupt pipeline_status.json on --resume -> exit code 1
                return 1, PipelineStatus(
                    run_id=run_id,
                    profile=profile,
                    started_utc=started_utc,
                    updated_utc=utc_now_iso(),
                    exit_code=1,
                    overall_execution_status="corrupt_pipeline_status",
                    stages={},
                    active_lock_pid=None,
                )

        env_dir = run_dir / "00_env"
        env_dir.mkdir(parents=True, exist_ok=True)
        _copy_config_snapshot(root, env_dir)

        if not offline:
            _best_effort_auto_fetch(root)

        run_doctor(
            profile=profile,
            offline=offline,
            out_path=env_dir / "env.json",
            repo_root=root,
        )

        # Snapshot inputs.lock.json & downloads.jsonl into 00_env/ if present
        for raw_name in ("inputs.lock.json", "downloads.jsonl"):
            raw_src = root / "data" / "raw" / raw_name
            if raw_src.is_file():
                shutil.copy2(raw_src, env_dir / raw_name)

        code_sha = get_code_fingerprint(root)
        config_hash = compute_config_hash(configs, profile=profile)
        dataset_lock_hash = compute_dataset_lock_hash(root)

        pipeline_status = PipelineStatus(
            run_id=run_id,
            profile=profile,
            started_utc=started_utc,
            updated_utc=utc_now_iso(),
            exit_code=0,
            overall_execution_status="running",
            stages=existing_stages,
            active_lock_pid=os.getpid(),
        )
        write_json(pipeline_status_path, pipeline_status.to_dict())

        upstream_invalidated = False
        for stage in stage_list:
            module_name, folder_name = STAGE_REGISTRY[stage]
            stage_dir = run_dir / folder_name
            stage_dir.mkdir(parents=True, exist_ok=True)
            stage_json_path = stage_dir / "stage.json"
            upstream_hashes = compute_upstream_hashes(run_dir, stage)

            if resume and not upstream_invalidated:
                can_skip, _reason = validate_resume_checkpoint(
                    stage_json_path,
                    expected_code_sha=code_sha,
                    expected_config_hash=config_hash,
                    expected_dataset_lock_hash=dataset_lock_hash,
                    expected_upstream_hashes=upstream_hashes,
                )
                if can_skip:
                    prev_stage = StageStatus.from_dict(read_json(stage_json_path))
                    pipeline_status.stages[stage] = {
                        "execution_status": prev_stage.execution_status,
                        "technical_verdict": prev_stage.technical_verdict,
                        "stage_json_path": str(stage_json_path),
                        "resumed_skipped": True,
                    }
                    pipeline_status.updated_utc = utc_now_iso()
                    write_json(pipeline_status_path, pipeline_status.to_dict())
                    continue

            # Once any stage reruns, downstream stages cannot rely on old skipped artifacts.
            upstream_invalidated = True
            ctx = StageContext(
                run_id=run_id,
                profile=profile,
                stage=stage,
                run_dir=run_dir,
                stage_dir=stage_dir,
                env_dir=env_dir,
                repo_root=root,
                configs=configs,
                profile_config=profile_cfg,
                code_sha=code_sha,
                config_hash=config_hash,
                dataset_lock_hash=dataset_lock_hash,
                offline=offline,
                enable_local_vlm=enable_local_vlm,
                upstream_hashes=upstream_hashes,
                master_seed=master_seed,
            )

            if inject_fault and inject_fault == stage:
                err_path = stage_dir / "error.log"
                err_path.write_text(
                    f"Injected fault for stage '{stage}' at {utc_now_iso()}\n",
                    encoding="utf-8",
                )
                stage_status = StageStatus(
                    stage=stage,
                    run_id=run_id,
                    execution_status="blocked",
                    technical_verdict="untested",
                    started_utc=utc_now_iso(),
                    finished_utc=utc_now_iso(),
                    duration_s=0.0,
                    inputs={"profile": profile, "injected_fault": True},
                    input_hashes={"dataset_lock_hash": dataset_lock_hash, **upstream_hashes},
                    code_git_sha=code_sha,
                    config_hash=config_hash,
                    seeds={"master_seed": master_seed},
                    metrics_summary={},
                    pending_reasons=[f"injected_fault:{stage}"],
                    error_log_path=str(err_path),
                )
            else:
                # If module is already monkeypatched in-memory without a file, run in-process.
                mod_in_mem = sys.modules.get(module_name)
                is_synthetic_mod = mod_in_mem is not None and not getattr(mod_in_mem, "__file__", None)
                if use_subprocess and not is_synthetic_mod:
                    timeout_s = float(stage_timeouts.get(stage, 3600))
                    stage_status = _run_stage_subprocess(
                        ctx,
                        timeout_s=timeout_s,
                        heartbeat_interval_s=heartbeat_interval_s,
                    )
                else:
                    _write_heartbeat(
                        stage_dir / "heartbeat.json",
                        run_id=run_id,
                        stage=stage,
                        pid=os.getpid(),
                        state="running",
                        elapsed_s=0.0,
                    )
                    stage_status = invoke_stage_in_process(ctx)
                    _write_heartbeat(
                        stage_dir / "heartbeat.json",
                        run_id=run_id,
                        stage=stage,
                        pid=os.getpid(),
                        state="finished",
                        elapsed_s=stage_status.duration_s,
                    )

            write_json(stage_json_path, stage_status.to_dict())
            pipeline_status.stages[stage] = {
                "execution_status": stage_status.execution_status,
                "technical_verdict": stage_status.technical_verdict,
                "stage_json_path": str(stage_json_path),
                "resumed_skipped": False,
            }
            pipeline_status.updated_utc = utc_now_iso()
            write_json(pipeline_status_path, pipeline_status.to_dict())

        exit_code = compute_exit_code(pipeline_status.stages)
        overall_exec = "complete" if exit_code == 0 else "partial_or_blocked"
        pipeline_status.exit_code = exit_code
        pipeline_status.overall_execution_status = overall_exec
        pipeline_status.active_lock_pid = None
        pipeline_status.updated_utc = utc_now_iso()
        write_json(pipeline_status_path, pipeline_status.to_dict())
        return exit_code, pipeline_status
    finally:
        lock.release()
