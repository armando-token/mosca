"""WAKE VLM backends: deterministic `stub_virtual`, real-subprocess `stub_wallclock`, and guarded `local_vlm`."""

from __future__ import annotations

import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from mosca.artifacts import WakeEvent
from mosca.runtime import get_rss_mib
from mosca.seeds import rng_from_seed
from mosca.wake.scheduler import WakeScheduler


@dataclass
class VLMResponse:
    episode_id: str
    ok: bool
    in_time: bool
    summary: str
    latency_ns: int
    finish_ts_ns: int
    error: str | None = None


class VirtualStubBackend:
    """Deterministic virtual-clock VLM backend supporting fault injection (timeouts, crashes, late responses)."""

    def __init__(
        self,
        *,
        seed: int = 20261203,
        base_latency_s: float = 0.25,
        jitter_s: float = 0.08,
        burst_every_n: int = 0,
        burst_latency_s: float = 0.90,
        timeout_rate: float = 0.0,
        crash_rate: float = 0.0,
        late_response_rate: float = 0.0,
    ) -> None:
        self.seed = int(seed)
        self.rng = rng_from_seed(self.seed)
        self.base_latency_ns = int(round(float(base_latency_s) * 1e9))
        self.jitter_ns = int(round(float(jitter_s) * 1e9))
        self.burst_every_n = int(burst_every_n)
        self.burst_latency_ns = int(round(float(burst_latency_s) * 1e9))
        self.timeout_rate = float(timeout_rate)
        self.crash_rate = float(crash_rate)
        self.late_response_rate = float(late_response_rate)
        self.call_count = 0

    def process_request(self, started_ev: WakeEvent) -> VLMResponse:
        """Simulate deterministic virtual-clock execution for one started `WakeEvent`."""
        self.call_count += 1
        idx = self.call_count

        # Fault checks
        if self.crash_rate > 0.0 and float(self.rng.random()) < self.crash_rate:
            lat = max(1_000_000, self.base_latency_ns // 2)
            return VLMResponse(
                episode_id=started_ev.episode_id,
                ok=False,
                in_time=True,
                summary="",
                latency_ns=lat,
                finish_ts_ns=started_ev.ts_ns + lat,
                error="injected_worker_crash",
            )

        if self.timeout_rate > 0.0 and float(self.rng.random()) < self.timeout_rate:
            lat = max(1, (started_ev.deadline_ns - started_ev.ts_ns) + 500_000_000)
            return VLMResponse(
                episode_id=started_ev.episode_id,
                ok=False,
                in_time=False,
                summary="",
                latency_ns=lat,
                finish_ts_ns=started_ev.ts_ns + lat,
                error="injected_timeout",
            )

        if self.late_response_rate > 0.0 and float(self.rng.random()) < self.late_response_rate:
            lat = max(1, (started_ev.deadline_ns - started_ev.ts_ns) + 250_000_000)
            return VLMResponse(
                episode_id=started_ev.episode_id,
                ok=True,
                in_time=False,
                summary=f"late_stub_description:{started_ev.episode_id}",
                latency_ns=lat,
                finish_ts_ns=started_ev.ts_ns + lat,
                error=None,
            )

        jitter = int(self.rng.integers(-self.jitter_ns, self.jitter_ns + 1)) if self.jitter_ns > 0 else 0
        lat = max(10_000_000, self.base_latency_ns + jitter)
        if self.burst_every_n > 0 and (idx % self.burst_every_n) == 0:
            lat += self.burst_latency_ns
        finish_ns = started_ev.ts_ns + lat
        in_time = finish_ns <= started_ev.deadline_ns
        return VLMResponse(
            episode_id=started_ev.episode_id,
            ok=True,
            in_time=in_time,
            summary=f"stub_virtual_ok:{started_ev.episode_id}:score={started_ev.novelty_score:.3f}",
            latency_ns=lat,
            finish_ts_ns=finish_ns,
            error=None,
        )

    @staticmethod
    def inject_stream_faults(
        items: Sequence[tuple[int, int, np.ndarray]],
        *,
        seed: int = 0,
        drop_indices: Sequence[int] = (),
        duplicate_indices: Sequence[int] = (),
        swap_pairs: Sequence[tuple[int, int]] = (),
    ) -> list[tuple[int, int, np.ndarray]]:
        """Inject dropped, duplicated, and reordered frames into a `(seq, ts_ns, frame)` stream."""
        _ = seed
        drop_set = set(int(x) for x in drop_indices)
        dup_set = set(int(x) for x in duplicate_indices)
        out: list[tuple[int, int, np.ndarray]] = []
        for idx, (seq, ts_ns, frame) in enumerate(items):
            if idx in drop_set:
                continue
            out.append((seq, ts_ns, frame))
            if idx in dup_set:
                out.append((seq, ts_ns + 1_000_000, frame))
        for a, b in swap_pairs:
            if 0 <= a < len(out) and 0 <= b < len(out):
                out[a], out[b] = out[b], out[a]
        return out


_WALLCLOCK_WORKER_SCRIPT = r"""
import json, math, signal, sys, time

def _handle_term(signum, frame):
    sys.exit(0)

signal.signal(signal.SIGTERM, _handle_term)

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    if req.get("cmd") == "quit":
        break
    req_id = req.get("episode_id", "")
    work_ms = float(req.get("work_ms", 20.0))
    cpu_iters = int(req.get("cpu_iters", 4000))
    t0 = time.perf_counter_ns()
    acc = 0.0
    for i in range(cpu_iters):
        acc += math.sin(i * 0.01) * math.cos(i * 0.007)
    rem_s = max(0.0, work_ms / 1000.0 - (time.perf_counter_ns() - t0) / 1e9)
    if rem_s > 0.0:
        time.sleep(rem_s)
    dt_ns = time.perf_counter_ns() - t0
    sys.stdout.write(json.dumps({"episode_id": req_id, "ok": True, "worker_ns": dt_ns, "checksum": round(acc, 4)}) + "\n")
    sys.stdout.flush()
"""


class WallclockStubBackend:
    """Real `subprocess.Popen` worker executing bounded synthetic CPU/sleep load with SIGTERM->SIGKILL timeout."""

    def __init__(
        self,
        *,
        work_ms: float = 35.0,
        cpu_iters: int = 8000,
        request_timeout_s: float = 0.5,
        kill_grace_s: float = 0.25,
    ) -> None:
        self.work_ms = float(work_ms)
        self.cpu_iters = int(cpu_iters)
        self.request_timeout_s = float(request_timeout_s)
        self.kill_grace_s = float(kill_grace_s)
        self._proc: subprocess.Popen[str] | None = None
        self._io_lock = threading.Lock()
        self.spawn_count = 0
        self.timeout_kills = 0
        self.completed_requests = 0

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self._proc = subprocess.Popen(
            [sys.executable, "-c", _WALLCLOCK_WORKER_SCRIPT],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        self.spawn_count += 1

    def _terminate_proc(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=self.kill_grace_s)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=1.0)
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass

    def close(self) -> None:
        with self._io_lock:
            proc = self._proc
            if proc is not None and proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    proc.stdin.flush()
                    proc.wait(timeout=0.3)
                except Exception:
                    pass
            self._terminate_proc()

    def __enter__(self) -> "WallclockStubBackend":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def execute_request(
        self,
        episode_id: str,
        *,
        work_ms: float | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Execute a single synchronous request on the subprocess worker with SIGTERM->SIGKILL timeout."""
        eff_work = self.work_ms if work_ms is None else float(work_ms)
        eff_timeout = self.request_timeout_s if timeout_s is None else float(timeout_s)
        t0 = time.perf_counter_ns()

        with self._io_lock:
            self.start()
            proc = self._proc
            assert proc is not None and proc.stdin is not None and proc.stdout is not None
            payload = json.dumps(
                {
                    "episode_id": episode_id,
                    "work_ms": eff_work,
                    "cpu_iters": self.cpu_iters,
                }
            )
            try:
                proc.stdin.write(payload + "\n")
                proc.stdin.flush()
            except OSError as exc:
                self._terminate_proc()
                return {
                    "episode_id": episode_id,
                    "ok": False,
                    "timed_out": False,
                    "latency_ns": time.perf_counter_ns() - t0,
                    "error": f"write_error:{exc}",
                }

            # Read response line with bounded timeout in a small reader thread so timeout triggers SIGTERM->SIGKILL
            res_q: queue.Queue[str | None] = queue.Queue(maxsize=1)

            def _read_line() -> None:
                try:
                    line = proc.stdout.readline()  # type: ignore[union-attr]
                    res_q.put(line)
                except Exception:
                    res_q.put(None)

            rt = threading.Thread(target=_read_line, daemon=True)
            rt.start()
            try:
                line = res_q.get(timeout=eff_timeout)
            except queue.Empty:
                self.timeout_kills += 1
                self._terminate_proc()
                return {
                    "episode_id": episode_id,
                    "ok": False,
                    "timed_out": True,
                    "latency_ns": time.perf_counter_ns() - t0,
                    "error": "worker_timeout_sigterm_sigkill",
                }

            if not line:
                self._terminate_proc()
                return {
                    "episode_id": episode_id,
                    "ok": False,
                    "timed_out": False,
                    "latency_ns": time.perf_counter_ns() - t0,
                    "error": "worker_eof",
                }

            data = json.loads(line)
            self.completed_requests += 1
            return {
                "episode_id": episode_id,
                "ok": bool(data.get("ok", True)),
                "timed_out": False,
                "latency_ns": time.perf_counter_ns() - t0,
                "worker_ns": int(data.get("worker_ns", 0)),
                "error": None,
            }


def probe_free_ram_mb() -> float | None:
    """Best-effort probe of available/free RAM in MiB on macOS (or Linux)."""
    if sys.platform == "darwin":
        try:
            ps = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5, check=False)
            if ps.returncode != 0:
                return None
            page_size = 4096
            pages_free = 0
            pages_inactive = 0
            pages_purgeable = 0
            for line in ps.stdout.splitlines():
                if "page size of" in line:
                    for tok in line.split():
                        if tok.isdigit():
                            page_size = int(tok)
                            break
                elif line.startswith("Pages free:"):
                    pages_free = int(line.split(":")[1].strip().rstrip("."))
                elif line.startswith("Pages inactive:"):
                    pages_inactive = int(line.split(":")[1].strip().rstrip("."))
                elif line.startswith("Pages purgeable:"):
                    pages_purgeable = int(line.split(":")[1].strip().rstrip("."))
            avail_bytes = (pages_free + pages_inactive + pages_purgeable) * page_size
            return float(avail_bytes) / (1024.0 * 1024.0)
        except Exception:
            return None
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        psize = os.sysconf("SC_PAGE_SIZE")
        return float(pages * psize) / (1024.0 * 1024.0)
    except Exception:
        return None


@dataclass
class LocalVLMBackend:
    """Guarded optional MLX-VLM backend (`W05`), cleanly reporting `untested` when disabled."""

    enable_local_vlm: bool = False
    model_repo: str = "mlx-community/SmolVLM2-500M-Video-Instruct-mlx"
    model_commit: str = "fa57db46815177fbdfd65cc85a2b3416a8332268"
    min_free_ram_mb: float = 3500.0
    min_free_disk_gb: float = 10.0
    max_tokens: int = 64
    image_size: int = 224
    smoke_images: int = 3
    status: str = field(init=False, default="untested")
    diagnostics: dict[str, Any] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        self.diagnostics = {}
        self.status = "untested"

    def run_smoke_and_check(self, work_dir: Path | None = None) -> dict[str, Any]:
        free_ram_mb = probe_free_ram_mb()
        free_disk_gb = float(shutil.disk_usage(Path.cwd()).free) / (1024.0**3)
        base_diag: dict[str, Any] = {
            "enable_local_vlm": self.enable_local_vlm,
            "model_repo": self.model_repo,
            "model_commit": self.model_commit,
            "free_ram_mb": round(free_ram_mb, 2) if free_ram_mb is not None else None,
            "min_free_ram_mb": self.min_free_ram_mb,
            "free_disk_gb": round(free_disk_gb, 2),
            "min_free_disk_gb": self.min_free_disk_gb,
            "max_tokens": self.max_tokens,
            "image_size": self.image_size,
            "rss_mib": round(get_rss_mib(), 2),
        }

        if not self.enable_local_vlm:
            self.status = "untested"
            self.diagnostics = {
                **base_diag,
                "status": "untested",
                "reason": "local_vlm_not_enabled_default_stub",
            }
            return self.diagnostics

        # Explicitly requested via --enable-local-vlm: validate hardware & package prerequisites
        if free_ram_mb is not None and free_ram_mb < self.min_free_ram_mb:
            self.status = "blocked"
            self.diagnostics = {
                **base_diag,
                "status": "blocked",
                "reason": f"insufficient_free_ram_mb:{free_ram_mb:.1f}<{self.min_free_ram_mb}",
            }
            return self.diagnostics

        if free_disk_gb < self.min_free_disk_gb:
            self.status = "blocked"
            self.diagnostics = {
                **base_diag,
                "status": "blocked",
                "reason": f"insufficient_free_disk_gb:{free_disk_gb:.2f}<{self.min_free_disk_gb}",
            }
            return self.diagnostics

        try:
            import mlx_vlm  # type: ignore[import-not-found]  # noqa: PLC0415
        except Exception as exc:
            self.status = "blocked"
            self.diagnostics = {
                **base_diag,
                "status": "blocked",
                "reason": f"mlx_vlm_unavailable:{type(exc).__name__}:{exc}",
            }
            return self.diagnostics

        # Attempt pinned 3-image smoke test
        t_cold0 = time.perf_counter_ns()
        try:
            model, processor = mlx_vlm.load(self.model_repo, revision=self.model_commit)
            cold_ms = (time.perf_counter_ns() - t_cold0) / 1e6
            warm_ms_list: list[float] = []
            sample_outputs: list[str] = []
            tmp_dir = work_dir or Path("/tmp")
            tmp_dir.mkdir(parents=True, exist_ok=True)
            import cv2  # noqa: PLC0415

            for i in range(self.smoke_images):
                img = np.full((self.image_size, self.image_size, 3), 80 + 40 * i, dtype=np.uint8)
                cv2.circle(img, (112, 112), 20 + 10 * i, (220, 40, 40), -1)
                img_path = tmp_dir / f"vlm_smoke_{i}.png"
                cv2.imwrite(str(img_path), img)
                t0 = time.perf_counter_ns()
                out = mlx_vlm.generate(
                    model,
                    processor,
                    str(img_path),
                    prompt="Describe the object briefly.",
                    max_tokens=self.max_tokens,
                    verbose=False,
                )
                warm_ms_list.append((time.perf_counter_ns() - t0) / 1e6)
                sample_outputs.append(str(out)[:120])

            self.status = "complete"
            self.diagnostics = {
                **base_diag,
                "status": "complete",
                "mlx_vlm_version": getattr(mlx_vlm, "__version__", "unknown"),
                "cold_start_ms": round(cold_ms, 2),
                "warm_latencies_ms": [round(x, 2) for x in warm_ms_list],
                "sample_outputs": sample_outputs,
                "rss_mib_after": round(get_rss_mib(), 2),
            }
            return self.diagnostics
        except Exception as exc:
            self.status = "blocked"
            self.diagnostics = {
                **base_diag,
                "status": "blocked",
                "reason": f"mlx_vlm_smoke_failed:{type(exc).__name__}:{exc}",
                "rss_mib_after": round(get_rss_mib(), 2),
            }
            return self.diagnostics
