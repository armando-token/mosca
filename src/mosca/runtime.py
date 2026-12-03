"""Runtime utilities: thread pinning, macOS resource probes, atomic IO, and run locks."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import platform
import re
import resource
import shutil
import subprocess
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


class RunLockError(RuntimeError):
    """Raised when a run lock cannot be acquired."""


def configure_threads(num_threads: int = 1, *, force: bool = True) -> dict[str, str]:
    """Pin BLAS/OpenMP thread environment variables before heavy imports."""
    val = str(int(num_threads))
    applied: dict[str, str] = {}
    for var in THREAD_ENV_VARS:
        if force or var not in os.environ:
            os.environ[var] = val
        applied[var] = os.environ[var]
    return applied


def set_cv2_threads(num_threads: int = 1) -> int | None:
    """Import cv2 lazily and set its thread pool size (falling back to 0 on GCD if 1 is ignored)."""
    try:
        import cv2  # noqa: PLC0415

        cv2.setNumThreads(int(num_threads))
        actual = int(cv2.getNumThreads())
        if int(num_threads) == 1 and actual > 1:
            # On macOS GCD backend, setNumThreads(0) disables parallel_for_ and yields getNumThreads()==1.
            cv2.setNumThreads(0)
            actual = int(cv2.getNumThreads())
        return actual
    except Exception:
        return None


def get_rss_mib() -> float:
    """Return current process max RSS in MiB (normalized for macOS bytes vs Linux KiB)."""
    ru_maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(ru_maxrss) / (1024.0 * 1024.0)
    return float(ru_maxrss) / 1024.0


def get_process_tree_ps_mib(pid: int | None = None) -> float | None:
    """Best-effort RSS sum in MiB via `ps` for a process and direct children."""
    target_pid = pid or os.getpid()
    try:
        proc = subprocess.run(
            ["ps", "-o", "pid=,ppid=,rss=", "-ax"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return None
        children: dict[int, list[int]] = {}
        rss_kib: dict[int, int] = {}
        for line in proc.stdout.splitlines():
            parts = line.split()
            if len(parts) != 3:
                continue
            p, pp, r = int(parts[0]), int(parts[1]), int(parts[2])
            rss_kib[p] = r
            children.setdefault(pp, []).append(p)
        if target_pid not in rss_kib:
            return None
        visited: set[int] = set()
        stack = [target_pid]
        total_kib = 0
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            total_kib += rss_kib.get(cur, 0)
            stack.extend(children.get(cur, []))
        return float(total_kib) / 1024.0
    except Exception:
        return None


def check_low_power_mode() -> bool | None:
    """Detect macOS Low Power Mode via `pmset -g` (best-effort, non-fatal)."""
    if sys.platform != "darwin":
        return None
    try:
        proc = subprocess.run(
            ["pmset", "-g"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return None
        for line in proc.stdout.splitlines():
            match = re.search(r"\blowpowermode\s+(\d+)", line)
            if match:
                return int(match.group(1)) == 1
        return None
    except Exception:
        return None


def check_memory_pressure() -> str | None:
    """Detect macOS memory pressure via `memory_pressure -Q` (best-effort, non-fatal)."""
    if sys.platform != "darwin":
        return None
    try:
        proc = subprocess.run(
            ["memory_pressure", "-Q"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        out = (proc.stdout or proc.stderr or "").strip()
        if not out:
            return None
        lower = out.lower()
        if "critical" in lower:
            return "critical"
        if "warn" in lower:
            return "warn"
        if "normal" in lower:
            return "normal"
        return out.splitlines()[-1].strip()
    except Exception:
        return None


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format with Z suffix."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_bytes(path: Path | str, data: bytes) -> Path:
    """Atomically write bytes to `path` via `<path>.tmp.<pid>`, fsync, and os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f"{target.name}.tmp.{os.getpid()}")
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return target


def atomic_write_text(path: Path | str, text: str, encoding: str = "utf-8") -> Path:
    """Atomically write UTF-8 text to `path`."""
    return atomic_write_bytes(path, text.encode(encoding))


class RunLock:
    """Non-blocking fcntl.flock file lock for `runs/<run_id>/.run.lock`."""

    def __init__(self, lock_path: Path | str) -> None:
        self.lock_path = Path(lock_path)
        self._fd: int | None = None

    def acquire(self) -> None:
        if self._fd is not None:
            return
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.lock_path, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(fd)
            raise RunLockError(f"Run lock already held: {self.lock_path}") from exc
        except OSError as exc:
            os.close(fd)
            raise RunLockError(f"Unable to acquire run lock {self.lock_path}: {exc}") from exc
        self._fd = fd
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, f"{os.getpid()}\n".encode("utf-8"))
        os.fsync(fd)

    def release(self) -> None:
        if self._fd is not None:
            fd = self._fd
            self._fd = None
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    def __enter__(self) -> "RunLock":
        self.acquire()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()


def find_repo_root(start: Path | None = None) -> Path:
    """Locate repository root containing `pyproject.toml` and `configs/`."""
    cur = (start or Path(__file__).resolve()).resolve()
    if cur.is_file():
        cur = cur.parent
    for candidate in [cur, *cur.parents]:
        if (candidate / "pyproject.toml").is_file() and (candidate / "configs").is_dir():
            return candidate
    return Path.cwd().resolve()


def load_configs(config_dir: Path | str | None = None) -> dict[str, Any]:
    """Load `{base,factory,wake,governor,thresholds}.toml` into a structured dict."""
    if config_dir is None:
        cfg_dir = find_repo_root() / "configs"
    else:
        cfg_dir = Path(config_dir)
    names = ("base", "factory", "wake", "governor", "thresholds")
    loaded: dict[str, Any] = {}
    for name in names:
        path = cfg_dir / f"{name}.toml"
        with open(path, "rb") as fh:
            loaded[name] = tomllib.load(fh)
    return loaded


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def compute_config_hash(configs: dict[str, Any], *, profile: str | None = None) -> str:
    """Compute canonical SHA-256 hash of configuration dict (optionally scoped by profile)."""
    payload_obj: dict[str, Any] = {"configs": configs}
    if profile is not None:
        payload_obj["profile"] = profile
    canonical = json.dumps(payload_obj, sort_keys=True, separators=(",", ":"), default=str)
    return sha256_bytes(canonical.encode("utf-8"))


def get_git_info(repo_root: Path | None = None) -> tuple[str | None, bool | None]:
    """Return (git_sha, git_dirty) if inside a git repository, else (None, None)."""
    root = repo_root or find_repo_root()
    try:
        sha_proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if sha_proc.returncode != 0:
            return None, None
        sha = sha_proc.stdout.strip()
        dirty_proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        dirty = bool(dirty_proc.stdout.strip()) if dirty_proc.returncode == 0 else None
        return sha, dirty
    except Exception:
        return None, None


def compute_code_tree_sha(repo_root: Path | None = None) -> str:
    """Compute deterministic SHA-256 over `src/mosca/**/*.py` and `native/*`."""
    root = repo_root or find_repo_root()
    h = hashlib.sha256()
    files: list[Path] = []
    src_dir = root / "src" / "mosca"
    if src_dir.is_dir():
        files.extend(sorted(src_dir.rglob("*.py")))
    native_dir = root / "native"
    if native_dir.is_dir():
        files.extend(sorted(p for p in native_dir.rglob("*") if p.is_file()))
    for path in files:
        rel = path.relative_to(root).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(path.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def get_code_fingerprint(repo_root: Path | None = None) -> str:
    """Return reproducible code fingerprint combining git SHA (when clean) and tree SHA."""
    root = repo_root or find_repo_root()
    git_sha, git_dirty = get_git_info(root)
    tree_sha = compute_code_tree_sha(root)
    if git_sha and git_dirty is False:
        return f"{git_sha}:{tree_sha[:16]}"
    if git_sha:
        return f"{git_sha}:dirty:{tree_sha[:16]}"
    return f"tree:{tree_sha}"


def probe_hardware_os() -> dict[str, Any]:
    """Probe OS version, hardware model, arch, RAM, CPU count, disk space."""
    info: dict[str, Any] = {
        "arch": platform.machine(),
        "python_version": platform.python_version(),
        "cpu_logical": os.cpu_count() or 1,
        "macos_version": None,
        "build_version": None,
        "hw_model": None,
        "total_ram_bytes": None,
        "free_disk_bytes": shutil.disk_usage(Path.cwd()).free,
    }
    if sys.platform == "darwin":
        try:
            sw = subprocess.run(["sw_vers"], capture_output=True, text=True, timeout=5, check=False)
            if sw.returncode == 0:
                for line in sw.stdout.splitlines():
                    if line.startswith("ProductVersion:"):
                        info["macos_version"] = line.split(":", 1)[1].strip()
                    elif line.startswith("BuildVersion:"):
                        info["build_version"] = line.split(":", 1)[1].strip()
        except Exception:
            pass
        try:
            hw = subprocess.run(
                ["sysctl", "-n", "hw.model", "hw.memsize", "hw.logicalcpu"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if hw.returncode == 0:
                lines = [ln.strip() for ln in hw.stdout.splitlines() if ln.strip()]
                if len(lines) >= 1:
                    info["hw_model"] = lines[0]
                if len(lines) >= 2 and lines[1].isdigit():
                    info["total_ram_bytes"] = int(lines[1])
                if len(lines) >= 3 and lines[2].isdigit():
                    info["cpu_logical"] = int(lines[2])
        except Exception:
            pass
    else:
        info["macos_version"] = platform.platform()
    return info


def probe_toolchains() -> dict[str, Any]:
    """Probe `uv` and `clang` availability and versions."""
    uv_version: str | None = None
    clang_version: str | None = None
    clang_available = False
    try:
        uv_proc = subprocess.run(["uv", "--version"], capture_output=True, text=True, timeout=5, check=False)
        if uv_proc.returncode == 0:
            uv_version = uv_proc.stdout.strip()
    except Exception:
        pass
    try:
        cl_proc = subprocess.run(["clang", "--version"], capture_output=True, text=True, timeout=5, check=False)
        if cl_proc.returncode == 0:
            clang_available = True
            clang_version = cl_proc.stdout.splitlines()[0].strip() if cl_proc.stdout else "clang"
    except Exception:
        pass
    return {
        "uv_version": uv_version,
        "clang_version": clang_version,
        "clang_available": clang_available,
    }
