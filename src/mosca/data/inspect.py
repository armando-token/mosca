"""Dataset inspection and schema/integrity audit (`mosca data inspect`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from mosca.artifacts import write_json
from mosca.data.fetch import DataFetchError
from mosca.data.normalize import (
    EDGES_ARROW_SCHEMA,
    NEURONS_ARROW_SCHEMA,
    DataIntegrityError,
    normalize_dataset,
)
from mosca.runtime import find_repo_root, utc_now_iso


def _audit_parquet_schema(path: Path, expected_schema: Any) -> dict[str, Any]:
    pf = pq.ParquetFile(path)
    actual = pf.schema_arrow
    expected_types = {f.name: str(f.type) for f in expected_schema}
    actual_types = {f.name: str(f.type) for f in actual}
    matches = actual_types == expected_types
    return {
        "path": str(path),
        "num_rows": pf.metadata.num_rows,
        "schema_exact_match": matches,
        "expected_types": expected_types,
        "actual_types": actual_types,
    }


def inspect_sources(
    sources: str = "flywire-lite",
    out_path: Path | None = None,
    repo_root: Path | None = None,
    sign_policy: str = "conservative_nt",
    *,
    batch_size: int | None = None,
    connectivity_path: Path | None = None,
    completeness_path: Path | None = None,
    annotations_path: Path | None = None,
) -> dict[str, Any]:
    """Normalize datasets in streaming Arrow batches and emit an audit JSON report."""
    root = (repo_root or find_repo_root()).resolve()
    try:
        summary = normalize_dataset(
            sources=sources,
            repo_root=root,
            sign_policy=sign_policy,
            batch_size=batch_size,
            connectivity_path=connectivity_path,
            completeness_path=completeness_path,
            annotations_path=annotations_path,
        )
    except (DataFetchError, DataIntegrityError, FileNotFoundError) as exc:
        report = {
            "execution_status": "blocked",
            "reason": str(exc),
            "sources": sources,
            "sign_policy": sign_policy,
            "timestamp_utc": utc_now_iso(),
        }
        if out_path is not None:
            write_json(out_path, report)
        return report

    neurons_audit = _audit_parquet_schema(Path(summary["neurons_path"]), NEURONS_ARROW_SCHEMA)
    edges_audit = _audit_parquet_schema(Path(summary["edges_path"]), EDGES_ARROW_SCHEMA)

    schema_ok = neurons_audit["schema_exact_match"] and edges_audit["schema_exact_match"]
    report = {
        "execution_status": "complete" if schema_ok else "partial",
        "timestamp_utc": utc_now_iso(),
        "schema_audit": {
            "passed": schema_ok,
            "neurons": neurons_audit,
            "edges": edges_audit,
        },
        **summary,
    }

    default_report_path = root / "data" / "derived" / "inspect_report.json"
    write_json(default_report_path, report)
    if out_path is not None:
        write_json(out_path, report)
    return report
