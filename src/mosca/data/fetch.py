"""Content-addressed raw dataset fetcher and offline cache validator."""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from mosca.artifacts import read_json, sanitize_json_value, write_json
from mosca.runtime import find_repo_root, load_configs, sha256_file, utc_now_iso

# Explicitly forbidden massive raw synapse dump (9.49 GB per SPEC §1.2).
FORBIDDEN_FILENAMES = frozenset({"flywire_synapses_783.feather"})

# Known pinned byte sizes and checksums from SPEC §1.2.
KNOWN_FILE_METADATA: dict[str, dict[str, Any]] = {
    "Connectivity_783.parquet": {
        "expected_bytes": 100_804_642,
        "format": "parquet",
        "source_group": "flywire-lite",
        "license_code": "MIT (philshiu/Drosophila_brain_model)",
        "license_dataset": "CC-BY-4.0 (FlyWire v783 / Shiu et al. 2024)",
        "attribution": "Shiu et al. 2024 Nature; FlyWire v783",
    },
    "Completeness_783.csv": {
        "expected_bytes": 3_327_347,
        "format": "csv",
        "source_group": "flywire-lite",
        "license_code": "MIT (philshiu/Drosophila_brain_model)",
        "license_dataset": "CC-BY-4.0 (FlyWire v783 / Shiu et al. 2024)",
        "attribution": "Shiu et al. 2024 Nature; FlyWire v783",
    },
    "Supplemental_file1_neuron_annotations.tsv": {
        "expected_bytes": 31_720_298,
        "format": "tsv",
        "source_group": "flywire-lite",
        "license_code": "GPL-3.0 (flyconnectome/flywire_annotations scripts)",
        "license_dataset": "CC-BY-4.0 (Schlegel et al. 2024 / FlyWire v783)",
        "attribution": "Schlegel et al. 2024 Nature; FlyWire v783 annotations v3.2.0",
    },
    "proofread_connections_783.feather": {
        "expected_bytes": 852_022_274,
        "format": "feather",
        "source_group": "zenodo-connections",
        "license_code": "N/A (data archive)",
        "license_dataset": "CC-BY-4.0 (Zenodo 10676866 / Dorkenwald et al. 2024)",
        "attribution": "Dorkenwald et al. 2024 Nature; Zenodo record 10676866",
    },
    "proofread_root_ids_783.npy": {
        "expected_bytes": 1_114_168,
        "format": "npy",
        "source_group": "zenodo-connections",
        "license_code": "N/A (data archive)",
        "license_dataset": "CC-BY-4.0 (Zenodo 10676866 / Dorkenwald et al. 2024)",
        "attribution": "Dorkenwald et al. 2024 Nature; Zenodo record 10676866",
    },
}


class DataFetchError(RuntimeError):
    """Raised when downloading or validating a raw dataset file fails."""


@dataclass(frozen=True)
class RemoteSpec:
    name: str
    url: str
    commit: str
    format: str
    source_group: str
    expected_bytes: int | None
    expected_md5: str | None
    license_code: str
    license_dataset: str
    attribution: str


def _github_raw_url(repo_url: str, commit: str, rel_path: str) -> str:
    stripped = repo_url.rstrip("/")
    if stripped.startswith("https://github.com/"):
        slug = stripped[len("https://github.com/") :]
    elif stripped.startswith("http://github.com/"):
        slug = stripped[len("http://github.com/") :]
    else:
        slug = stripped
    rel = rel_path.lstrip("/")
    return f"https://raw.githubusercontent.com/{slug}/{commit}/{rel}"


def _zenodo_file_url(record_id: str, filename: str) -> str:
    return f"https://zenodo.org/records/{record_id}/files/{filename}?download=1"


def build_remote_specs(sources: str, base_cfg: dict[str, Any]) -> list[RemoteSpec]:
    """Resolve pinned remote file specs from `configs/base.toml`."""
    ds = base_cfg.get("data_sources", {})
    shiu_repo = str(ds.get("shiu_repo", "https://github.com/philshiu/Drosophila_brain_model"))
    shiu_commit = str(ds.get("shiu_commit", "91bdd1e7dcf193f3e7ca5a8933497fcef63b7960"))
    shiu_conn = str(ds.get("shiu_connectivity_file", "Connectivity_783.parquet"))
    shiu_comp = str(ds.get("shiu_completeness_file", "Completeness_783.csv"))

    ann_repo = str(ds.get("annotations_repo", "https://github.com/flyconnectome/flywire_annotations"))
    ann_commit = str(ds.get("annotations_commit", "a83b2776d60d5764cef36b927f5f9679c16c47a2"))
    ann_file = str(ds.get("annotations_file", "supplemental_files/Supplemental_file1_neuron_annotations.tsv"))

    zen_rec = str(ds.get("zenodo_record", "10676866"))
    zen_conn = str(ds.get("zenodo_connections_file", "proofread_connections_783.feather"))
    zen_conn_md5 = str(ds.get("zenodo_connections_md5", "f48f972d262323a102aed49af1396b8a"))
    zen_roots = str(ds.get("zenodo_root_ids_file", "proofread_root_ids_783.npy"))
    zen_roots_md5 = str(ds.get("zenodo_root_ids_md5", "e0e6c19732fd8c7a4e39a2d170105421"))

    specs: list[RemoteSpec] = []
    if sources in ("flywire-lite", "all"):
        for fname, rel in ((shiu_conn, shiu_conn), (shiu_comp, shiu_comp)):
            if fname in FORBIDDEN_FILENAMES:
                raise DataFetchError(f"Forbidden dataset file requested: {fname}")
            meta = KNOWN_FILE_METADATA.get(fname, {})
            specs.append(
                RemoteSpec(
                    name=fname,
                    url=_github_raw_url(shiu_repo, shiu_commit, rel),
                    commit=shiu_commit,
                    format=str(meta.get("format", Path(fname).suffix.lstrip("."))),
                    source_group="flywire-lite",
                    expected_bytes=meta.get("expected_bytes"),
                    expected_md5=None,
                    license_code=str(meta.get("license_code", "MIT")),
                    license_dataset=str(meta.get("license_dataset", "CC-BY-4.0")),
                    attribution=str(meta.get("attribution", "Shiu et al. 2024")),
                )
            )
        ann_name = Path(ann_file).name
        if ann_name in FORBIDDEN_FILENAMES:
            raise DataFetchError(f"Forbidden dataset file requested: {ann_name}")
        ann_meta = KNOWN_FILE_METADATA.get(ann_name, {})
        specs.append(
            RemoteSpec(
                name=ann_name,
                url=_github_raw_url(ann_repo, ann_commit, ann_file),
                commit=ann_commit,
                format=str(ann_meta.get("format", "tsv")),
                source_group="flywire-lite",
                expected_bytes=ann_meta.get("expected_bytes"),
                expected_md5=None,
                license_code=str(ann_meta.get("license_code", "GPL-3.0")),
                license_dataset=str(ann_meta.get("license_dataset", "CC-BY-4.0")),
                attribution=str(ann_meta.get("attribution", "Schlegel et al. 2024")),
            )
        )

    if sources in ("zenodo-connections", "all"):
        for fname, md5 in ((zen_conn, zen_conn_md5), (zen_roots, zen_roots_md5)):
            if fname in FORBIDDEN_FILENAMES:
                raise DataFetchError(f"Forbidden dataset file requested: {fname}")
            meta = KNOWN_FILE_METADATA.get(fname, {})
            specs.append(
                RemoteSpec(
                    name=fname,
                    url=_zenodo_file_url(zen_rec, fname),
                    commit=f"zenodo:{zen_rec}",
                    format=str(meta.get("format", Path(fname).suffix.lstrip("."))),
                    source_group="zenodo-connections",
                    expected_bytes=meta.get("expected_bytes"),
                    expected_md5=md5,
                    license_code=str(meta.get("license_code", "N/A")),
                    license_dataset=str(meta.get("license_dataset", "CC-BY-4.0")),
                    attribution=str(meta.get("attribution", f"Zenodo {zen_rec}")),
                )
            )

    if not specs:
        raise ValueError(f"Unsupported sources value: {sources!r}")
    return specs


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def is_html_or_lfs_pointer(head_bytes: bytes) -> tuple[bool, str | None]:
    """Detect HTML error pages or Git-LFS pointer text inside downloaded payload head."""
    stripped = head_bytes.lstrip().lower()
    if stripped.startswith((b"<!doctype html", b"<html", b"<head", b"<title", b"<?xml")):
        return True, "html_error_page"
    if b"version https://git-lfs.github.com/spec/v1" in head_bytes[:512]:
        return True, "git_lfs_pointer"
    return False, None


def validate_raw_file(
    path: Path | str,
    *,
    expected_bytes: int | None = None,
    expected_md5: str | None = None,
    expected_sha256: str | None = None,
    expected_format: str | None = None,
) -> dict[str, Any]:
    """Validate a downloaded or cached raw file for integrity and format sanity.

    Rejects missing/empty files, `.part` leftovers, HTML error responses, Git LFS pointers,
    truncated/mismatched byte sizes, invalid magic headers, and checksum mismatches.
    """
    p = Path(path)
    if p.name in FORBIDDEN_FILENAMES:
        raise DataFetchError(f"Forbidden file rejected: {p.name}")
    if p.name.endswith(".part"):
        raise DataFetchError(f"Partial .part file rejected: {p}")
    part_sibling = p.with_name(p.name + ".part")
    if part_sibling.exists():
        raise DataFetchError(f"Incomplete .part leftover detected alongside {p}: {part_sibling}")
    if not p.is_file():
        raise DataFetchError(f"Missing raw file: {p}")

    size = p.stat().st_size
    if size <= 0:
        raise DataFetchError(f"Empty raw file (0 bytes): {p}")
    if expected_bytes is not None and size != int(expected_bytes):
        raise DataFetchError(
            f"Size mismatch / truncated file for {p.name}: got {size} bytes, expected {expected_bytes}"
        )

    with open(p, "rb") as fh:
        head = fh.read(1024)
        tail = b""
        if size >= 12:
            fh.seek(max(0, size - 16))
            tail = fh.read(16)

    bad_content, reason = is_html_or_lfs_pointer(head)
    if bad_content:
        raise DataFetchError(f"Invalid payload ({reason}) in {p.name}")

    fmt = (expected_format or p.suffix.lstrip(".")).lower()
    if fmt == "parquet":
        if not head.startswith(b"PAR1") or not tail.endswith(b"PAR1"):
            raise DataFetchError(f"Invalid Parquet magic bytes in {p.name} (truncated or corrupt)")
    elif fmt == "feather":
        if not head.startswith(b"ARROW1") or not tail.endswith(b"ARROW1"):
            raise DataFetchError(f"Invalid Feather/Arrow magic bytes in {p.name} (truncated or corrupt)")
    elif fmt == "npy":
        if not head.startswith(b"\x93NUMPY"):
            raise DataFetchError(f"Invalid NumPy .npy magic bytes in {p.name}")
    elif fmt in ("csv", "tsv"):
        try:
            first_line = head.decode("utf-8", errors="strict").splitlines()[0]
        except (UnicodeDecodeError, IndexError) as exc:
            raise DataFetchError(f"Invalid UTF-8 text header in {p.name}: {exc}") from exc
        sep = "\t" if fmt == "tsv" else ","
        if sep not in first_line:
            raise DataFetchError(f"Expected delimiter {sep!r} missing in {p.name} header")

    actual_sha256 = sha256_file(p)
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        raise DataFetchError(
            f"SHA-256 mismatch for {p.name}: got {actual_sha256}, expected {expected_sha256}"
        )

    actual_md5 = _md5_file(p)
    if expected_md5 is not None and actual_md5 != expected_md5:
        raise DataFetchError(
            f"MD5 mismatch for {p.name}: got {actual_md5}, expected {expected_md5}"
        )

    return {
        "bytes": size,
        "sha256": actual_sha256,
        "md5": actual_md5,
        "format": fmt,
    }


def _scan_part_leftovers(raw_dir: Path) -> list[str]:
    if not raw_dir.exists():
        return []
    return sorted(str(p) for p in raw_dir.rglob("*.part") if p.is_file())


def _append_download_log(downloads_path: Path, records: list[dict[str, Any]]) -> None:
    downloads_path.parent.mkdir(parents=True, exist_ok=True)
    existing = ""
    if downloads_path.is_file():
        existing = downloads_path.read_text(encoding="utf-8")
    new_lines = [
        json.dumps(sanitize_json_value(rec), separators=(",", ":"), allow_nan=False)
        for rec in records
    ]
    combined = existing
    if combined and not combined.endswith("\n"):
        combined += "\n"
    combined += "\n".join(new_lines) + ("\n" if new_lines else "")
    from mosca.runtime import atomic_write_text  # noqa: PLC0415

    atomic_write_text(downloads_path, combined)


def _download_with_retries(
    spec: RemoteSpec,
    *,
    tmp_dir: Path,
    max_retries: int,
    backoff_s: list[float],
    connect_timeout_s: float,
    read_timeout_s: float,
    opener: Callable[..., Any] | None = None,
) -> tuple[Path, dict[str, str], str, str, int]:
    """Stream remote URL to a `.part` temp file with exponential backoff retries."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    part_path = tmp_dir / f"{spec.name}.{os.getpid()}.part"
    open_fn = opener or urllib.request.urlopen
    timeout = max(float(connect_timeout_s), float(read_timeout_s))

    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        if part_path.exists():
            try:
                part_path.unlink()
            except OSError:
                pass
        try:
            req = urllib.request.Request(
                spec.url,
                headers={"User-Agent": "mosca-loca/0.1 (+https://github.com/philshiu/Drosophila_brain_model)"},
            )
            with open_fn(req, timeout=timeout) as resp:
                headers = {str(k).lower(): str(v) for k, v in getattr(resp, "headers", {}).items()}
                h_sha = hashlib.sha256()
                h_md5 = hashlib.md5()
                total_bytes = 0
                with open(part_path, "wb") as out_fh:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        out_fh.write(chunk)
                        h_sha.update(chunk)
                        h_md5.update(chunk)
                        total_bytes += len(chunk)
                    out_fh.flush()
                    os.fsync(out_fh.fileno())

            # Validate staged .part content via temp non-.part validation view
            if total_bytes <= 0:
                raise DataFetchError(f"Downloaded 0 bytes from {spec.url}")
            if spec.expected_bytes is not None and total_bytes != spec.expected_bytes:
                raise DataFetchError(
                    f"Truncated download for {spec.name}: {total_bytes} != {spec.expected_bytes}"
                )
            with open(part_path, "rb") as chk_fh:
                head = chk_fh.read(1024)
            bad, reason = is_html_or_lfs_pointer(head)
            if bad:
                raise DataFetchError(f"Downloaded invalid content ({reason}) from {spec.url}")
            actual_md5 = h_md5.hexdigest()
            if spec.expected_md5 is not None and actual_md5 != spec.expected_md5:
                raise DataFetchError(
                    f"MD5 mismatch for {spec.name}: got {actual_md5}, expected {spec.expected_md5}"
                )
            return part_path, headers, h_sha.hexdigest(), actual_md5, total_bytes
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, DataFetchError) as exc:
            last_exc = exc
            if part_path.exists():
                try:
                    part_path.unlink()
                except OSError:
                    pass
            if attempt < max_retries:
                delay = backoff_s[min(attempt, len(backoff_s) - 1)] if backoff_s else (2.0 ** (attempt + 1))
                time.sleep(float(delay))
                continue
            break

    raise DataFetchError(f"Failed to download {spec.name} from {spec.url} after {max_retries + 1} attempts: {last_exc}")


def fetch_sources(
    sources: str = "flywire-lite",
    offline: bool = False,
    repo_root: Path | None = None,
    *,
    opener: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Fetch pinned raw data files into content-addressed `data/raw/sha256/<digest>/` or validate offline."""
    root = (repo_root or find_repo_root()).resolve()
    configs = load_configs(root / "configs")
    base_cfg = configs["base"]
    dl_cfg = base_cfg.get("download", {})
    max_retries = int(dl_cfg.get("max_retries", 3))
    backoff_s = [float(x) for x in dl_cfg.get("backoff_s", [2.0, 4.0, 8.0])]
    connect_timeout_s = float(dl_cfg.get("connect_timeout_s", 15.0))
    read_timeout_s = float(dl_cfg.get("read_timeout_s", 120.0))

    raw_dir = root / "data" / "raw"
    sha_root = raw_dir / "sha256"
    tmp_dir = raw_dir / "tmp"
    lock_path = raw_dir / "inputs.lock.json"
    downloads_path = raw_dir / "downloads.jsonl"

    specs = build_remote_specs(sources, base_cfg)

    existing_lock: dict[str, Any] = {}
    if lock_path.is_file():
        try:
            existing_lock = read_json(lock_path)
        except Exception:
            existing_lock = {}
    existing_files: dict[str, Any] = dict(existing_lock.get("files") or {})

    part_leftovers = _scan_part_leftovers(raw_dir)
    errors: list[dict[str, str]] = []
    log_records: list[dict[str, Any]] = []
    verified_entries: dict[str, dict[str, Any]] = dict(existing_files)

    if offline:
        if part_leftovers:
            errors.append({"name": ".part", "error": f"Leftover .part files detected: {part_leftovers}"})
        for spec in specs:
            entry = existing_files.get(spec.name)
            if not isinstance(entry, dict) or not entry.get("cache_path"):
                err_msg = f"Missing cache lock entry for {spec.name} in offline mode"
                errors.append({"name": spec.name, "error": err_msg})
                log_records.append(
                    {
                        "timestamp_utc": utc_now_iso(),
                        "name": spec.name,
                        "url": spec.url,
                        "commit": spec.commit,
                        "bytes": None,
                        "format": spec.format,
                        "license_code": spec.license_code,
                        "license_dataset": spec.license_dataset,
                        "attribution": spec.attribution,
                        "headers": {},
                        "sha256": None,
                        "md5": None,
                        "cache_path": None,
                        "status": "failed",
                        "error": err_msg,
                    }
                )
                continue
            rel_or_abs = Path(entry["cache_path"])
            target_path = rel_or_abs if rel_or_abs.is_absolute() else (root / rel_or_abs)
            try:
                info = validate_raw_file(
                    target_path,
                    expected_bytes=spec.expected_bytes if entry.get("expected_bytes") is None else int(entry["expected_bytes"]),
                    expected_md5=spec.expected_md5 or entry.get("md5"),
                    expected_sha256=entry.get("sha256"),
                    expected_format=spec.format,
                )
                log_records.append(
                    {
                        "timestamp_utc": utc_now_iso(),
                        "name": spec.name,
                        "url": spec.url,
                        "commit": spec.commit,
                        "bytes": info["bytes"],
                        "format": info["format"],
                        "license_code": spec.license_code,
                        "license_dataset": spec.license_dataset,
                        "attribution": spec.attribution,
                        "headers": entry.get("headers", {}),
                        "sha256": info["sha256"],
                        "md5": info["md5"],
                        "cache_path": str(entry["cache_path"]),
                        "status": "verified_offline",
                        "error": None,
                    }
                )
            except DataFetchError as exc:
                errors.append({"name": spec.name, "error": str(exc)})
                log_records.append(
                    {
                        "timestamp_utc": utc_now_iso(),
                        "name": spec.name,
                        "url": spec.url,
                        "commit": spec.commit,
                        "bytes": None,
                        "format": spec.format,
                        "license_code": spec.license_code,
                        "license_dataset": spec.license_dataset,
                        "attribution": spec.attribution,
                        "headers": {},
                        "sha256": entry.get("sha256"),
                        "md5": entry.get("md5"),
                        "cache_path": str(entry["cache_path"]),
                        "status": "failed",
                        "error": str(exc),
                    }
                )

        if log_records:
            _append_download_log(downloads_path, log_records)
        status = "complete" if not errors else "blocked"
        return {
            "execution_status": status,
            "reason": None if status == "complete" else "offline_cache_validation_failed",
            "offline": True,
            "sources": sources,
            "lock_path": str(lock_path),
            "files": {s.name: verified_entries.get(s.name) for s in specs},
            "errors": errors,
        }

    # Online mode: check cache first, download missing/invalid files via .part atomic staging.
    for spec in specs:
        cached_ok = False
        existing_entry = existing_files.get(spec.name)
        if isinstance(existing_entry, dict) and existing_entry.get("cache_path"):
            rel_or_abs = Path(existing_entry["cache_path"])
            candidate = rel_or_abs if rel_or_abs.is_absolute() else (root / rel_or_abs)
            try:
                info = validate_raw_file(
                    candidate,
                    expected_bytes=spec.expected_bytes,
                    expected_md5=spec.expected_md5,
                    expected_sha256=existing_entry.get("sha256"),
                    expected_format=spec.format,
                )
                cached_ok = True
                log_records.append(
                    {
                        "timestamp_utc": utc_now_iso(),
                        "name": spec.name,
                        "url": spec.url,
                        "commit": spec.commit,
                        "bytes": info["bytes"],
                        "format": info["format"],
                        "license_code": spec.license_code,
                        "license_dataset": spec.license_dataset,
                        "attribution": spec.attribution,
                        "headers": existing_entry.get("headers", {}),
                        "sha256": info["sha256"],
                        "md5": info["md5"],
                        "cache_path": str(existing_entry["cache_path"]),
                        "status": "cached",
                        "error": None,
                    }
                )
            except DataFetchError:
                cached_ok = False

        if cached_ok:
            continue

        try:
            part_path, headers, sha_hex, md5_hex, nbytes = _download_with_retries(
                spec,
                tmp_dir=tmp_dir,
                max_retries=max_retries,
                backoff_s=backoff_s,
                connect_timeout_s=connect_timeout_s,
                read_timeout_s=read_timeout_s,
                opener=opener,
            )
            dest_dir = sha_root / sha_hex
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_path = dest_dir / spec.name
            os.replace(part_path, dest_path)

            # Full post-move format/magic/checksum verification
            info = validate_raw_file(
                dest_path,
                expected_bytes=spec.expected_bytes,
                expected_md5=spec.expected_md5,
                expected_sha256=sha_hex,
                expected_format=spec.format,
            )
            rel_cache = dest_path.relative_to(root).as_posix()
            now_ts = utc_now_iso()
            entry = {
                "name": spec.name,
                "source_group": spec.source_group,
                "url": spec.url,
                "commit": spec.commit,
                "format": info["format"],
                "bytes": info["bytes"],
                "expected_bytes": spec.expected_bytes,
                "sha256": info["sha256"],
                "md5": info["md5"],
                "cache_path": rel_cache,
                "license_code": spec.license_code,
                "license_dataset": spec.license_dataset,
                "attribution": spec.attribution,
                "headers": headers,
                "fetched_utc": now_ts,
            }
            verified_entries[spec.name] = entry
            log_records.append(
                {
                    "timestamp_utc": now_ts,
                    "name": spec.name,
                    "url": spec.url,
                    "commit": spec.commit,
                    "bytes": info["bytes"],
                    "format": info["format"],
                    "license_code": spec.license_code,
                    "license_dataset": spec.license_dataset,
                    "attribution": spec.attribution,
                    "headers": headers,
                    "sha256": info["sha256"],
                    "md5": info["md5"],
                    "cache_path": rel_cache,
                    "status": "downloaded",
                    "error": None,
                }
            )
        except Exception as exc:
            errors.append({"name": spec.name, "error": str(exc)})
            log_records.append(
                {
                    "timestamp_utc": utc_now_iso(),
                    "name": spec.name,
                    "url": spec.url,
                    "commit": spec.commit,
                    "bytes": None,
                    "format": spec.format,
                    "license_code": spec.license_code,
                    "license_dataset": spec.license_dataset,
                    "attribution": spec.attribution,
                    "headers": {},
                    "sha256": None,
                    "md5": None,
                    "cache_path": None,
                    "status": "failed",
                    "error": str(exc),
                }
            )

    lock_payload = {
        "schema_version": "1.0",
        "updated_utc": utc_now_iso(),
        "sources": sources,
        "files": verified_entries,
    }
    write_json(lock_path, lock_payload)
    if log_records:
        _append_download_log(downloads_path, log_records)

    all_ok = (len(errors) == 0) and all(s.name in verified_entries for s in specs)
    return {
        "execution_status": "complete" if all_ok else ("partial" if verified_entries else "blocked"),
        "reason": None if all_ok else "fetch_errors",
        "offline": False,
        "sources": sources,
        "lock_path": str(lock_path),
        "files": {s.name: verified_entries.get(s.name) for s in specs},
        "errors": errors,
    }
