"""Artifact schemas, validation, and atomic JSON/JSONL/Parquet/CSV IO."""

from __future__ import annotations

import csv
import io
import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, TypeVar

import pyarrow as pa
import pyarrow.parquet as pq

from mosca.runtime import atomic_write_bytes, atomic_write_text

EXECUTION_STATUSES = frozenset({"complete", "partial", "blocked"})
TECHNICAL_VERDICTS = frozenset({"passes", "fails", "inconclusive", "untested"})
PROVENANCE_TAGS = frozenset({"flywire_real", "synthetic_surrogate", "mixed"})
WAKE_LANES = frozenset({"REFLEX_ALERT", "VLM_QUEUE"})
WAKE_STATUSES = frozenset(
    {"requested", "started", "timeout", "succeeded", "dropped", "deduped", "alert_emitted"}
)
GOVERNOR_DECISIONS = frozenset({"CONTINUE", "PAUSE_LOOP", "REVIEW_NOVELTY"})

T = TypeVar("T")


class CorruptArtifactError(ValueError):
    """Raised when an artifact file is corrupt, truncated, or fails schema validation."""


class CorrelationError(ValueError):
    """Raised when case IDs and label IDs cannot be cleanly correlated."""


def format_root_id_str(root_id: int | str) -> str:
    """Format a 64-bit FlyWire root_id as an exact decimal string (never float64)."""
    if isinstance(root_id, bool):
        raise ValueError("root_id cannot be bool")
    if isinstance(root_id, int):
        return str(root_id)
    if isinstance(root_id, str):
        s = root_id.strip()
        try:
            int(s, 10)
        except ValueError as exc:
            raise ValueError(f"Invalid root_id string: {root_id!r}") from exc
        return s
    raise TypeError(f"Unsupported root_id type: {type(root_id).__name__}")


def parse_root_id_int64(root_id: int | str) -> int:
    """Parse a 64-bit signed integer root_id without precision loss."""
    if isinstance(root_id, bool):
        raise ValueError("root_id cannot be bool")
    val = int(root_id, 10) if isinstance(root_id, str) else int(root_id)
    if val < -(1 << 63) or val >= (1 << 63):
        raise ValueError(f"root_id out of int64 range: {val}")
    return val


def sanitize_json_value(val: Any) -> Any:
    """Replace non-finite floats with None so JSON strictly emits `null` instead of NaN/Inf."""
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, dict):
        return {str(k): sanitize_json_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [sanitize_json_value(v) for v in val]
    return val


def write_json(path: Path | str, data: dict[str, Any] | list[Any], *, indent: int = 2) -> Path:
    """Atomically write JSON with non-finite floats sanitized to `null`."""
    cleaned = sanitize_json_value(data)
    text = json.dumps(cleaned, indent=indent, allow_nan=False) + "\n"
    return atomic_write_text(path, text)


def read_json(path: Path | str) -> dict[str, Any]:
    """Read a JSON object file, raising CorruptArtifactError on malformed or non-dict content."""
    target = Path(path)
    try:
        raw = target.read_text(encoding="utf-8")
    except OSError as exc:
        raise CorruptArtifactError(f"Failed to read JSON {target}: {exc}") from exc
    if not raw.strip():
        raise CorruptArtifactError(f"Empty JSON file: {target}")
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise CorruptArtifactError(f"Malformed JSON in {target}: {exc}") from exc
    if not isinstance(obj, dict):
        raise CorruptArtifactError(f"Expected JSON object in {target}, got {type(obj).__name__}")
    return obj


def write_jsonl(path: Path | str, records: Iterable[dict[str, Any]]) -> Path:
    """Atomically write JSON Lines file."""
    lines: list[str] = []
    for rec in records:
        cleaned = sanitize_json_value(rec)
        lines.append(json.dumps(cleaned, separators=(",", ":"), allow_nan=False))
    content = ("\n".join(lines) + "\n") if lines else ""
    return atomic_write_text(path, content)


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Read a JSON Lines file, raising CorruptArtifactError on any malformed line."""
    target = Path(path)
    try:
        raw = target.read_text(encoding="utf-8")
    except OSError as exc:
        raise CorruptArtifactError(f"Failed to read JSONL {target}: {exc}") from exc
    records: list[dict[str, Any]] = []
    for line_no, line in enumerate(raw.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise CorruptArtifactError(
                f"Malformed JSONL at {target}:{line_no}: {exc}"
            ) from exc
        if not isinstance(obj, dict):
            raise CorruptArtifactError(
                f"Expected JSON object at {target}:{line_no}, got {type(obj).__name__}"
            )
        records.append(obj)
    return records


def write_csv_atomic(
    path: Path | str, fieldnames: list[str], rows: Iterable[dict[str, Any]]
) -> Path:
    """Atomically write CSV file via buffer + atomic_write_text."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        out_row = {
            k: ("NA" if (row.get(k) is None or (isinstance(row.get(k), float) and not math.isfinite(row.get(k)))) else row.get(k))
            for k in fieldnames
        }
        writer.writerow(out_row)
    return atomic_write_text(path, buf.getvalue())


PREDICTIONS_ARROW_SCHEMA = pa.schema(
    [
        ("case_id", pa.string()),
        ("policy", pa.string()),
        ("provenance", pa.string()),
        ("seed", pa.string()),
        ("score", pa.float64()),
        ("decision", pa.string()),
        ("t_in_ns", pa.int64()),
        ("t_out_ns", pa.int64()),
        ("state_counters_json", pa.string()),
        ("error_code", pa.string()),
    ]
)


def write_parquet(path: Path | str, table: pa.Table) -> Path:
    """Atomically write a PyArrow Table to Parquet (`<path>.tmp.<pid>` -> fsync -> replace)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f"{target.name}.tmp.{os.getpid()}")
    try:
        pq.write_table(table, tmp_path)
        with open(tmp_path, "rb") as fh:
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


def read_parquet(path: Path | str, *, columns: list[str] | None = None) -> pa.Table:
    """Read a Parquet file, raising CorruptArtifactError if unreadable or corrupt."""
    target = Path(path)
    if not target.is_file():
        raise CorruptArtifactError(f"Parquet file does not exist: {target}")
    try:
        return pq.read_table(target, columns=columns)
    except (pa.ArrowInvalid, pa.ArrowIOError, OSError, ValueError) as exc:
        raise CorruptArtifactError(f"Corrupt or unreadable Parquet file {target}: {exc}") from exc


def _require_fields(d: dict[str, Any], required: tuple[str, ...], name: str) -> None:
    missing = [k for k in required if k not in d]
    if missing:
        raise CorruptArtifactError(f"{name} missing required fields: {missing}")


@dataclass
class CaseRecord:
    case_id: str
    session_id: str
    split: str
    family: str
    template_id: str
    seed: str | int
    asset_hash: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CaseRecord":
        _require_fields(
            d, ("case_id", "session_id", "split", "family", "template_id", "seed", "asset_hash"), "CaseRecord"
        )
        return cls(
            case_id=str(d["case_id"]),
            session_id=str(d["session_id"]),
            split=str(d["split"]),
            family=str(d["family"]),
            template_id=str(d["template_id"]),
            seed=d["seed"],
            asset_hash=str(d["asset_hash"]),
            metadata=dict(d.get("metadata") or {}),
        )


@dataclass
class LabelRecord:
    case_id: str
    label_class: str | int
    event_onset_ns: int | None = None
    event_offset_ns: int | None = None
    truth_episode_id: str | None = None
    stalled: bool | None = None
    productive_steps_remaining: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LabelRecord":
        _require_fields(d, ("case_id", "label_class"), "LabelRecord")
        return cls(
            case_id=str(d["case_id"]),
            label_class=d["label_class"],
            event_onset_ns=d.get("event_onset_ns"),
            event_offset_ns=d.get("event_offset_ns"),
            truth_episode_id=d.get("truth_episode_id"),
            stalled=d.get("stalled"),
            productive_steps_remaining=d.get("productive_steps_remaining"),
        )


def correlate_cases_and_labels(
    cases: Iterable[CaseRecord | dict[str, Any]],
    labels: Iterable[LabelRecord | dict[str, Any]],
    *,
    strict: bool = True,
) -> list[tuple[CaseRecord, LabelRecord]]:
    """Pair cases and labels by `case_id`, raising CorrelationError on ID mismatch or duplicates."""
    case_map: dict[str, CaseRecord] = {}
    for c in cases:
        rec = c if isinstance(c, CaseRecord) else CaseRecord.from_dict(c)
        if rec.case_id in case_map:
            raise CorrelationError(f"Duplicate case_id in cases: {rec.case_id}")
        case_map[rec.case_id] = rec

    label_map: dict[str, LabelRecord] = {}
    for lb in labels:
        lrec = lb if isinstance(lb, LabelRecord) else LabelRecord.from_dict(lb)
        if lrec.case_id in label_map:
            raise CorrelationError(f"Duplicate case_id in labels: {lrec.case_id}")
        label_map[lrec.case_id] = lrec

    if not case_map and not label_map:
        return []

    missing_labels = sorted(set(case_map) - set(label_map))
    orphan_labels = sorted(set(label_map) - set(case_map))
    if strict and (missing_labels or orphan_labels):
        raise CorrelationError(
            f"Uncorrelatable case/label IDs: missing_labels={missing_labels[:5]} "
            f"(count={len(missing_labels)}), orphan_labels={orphan_labels[:5]} "
            f"(count={len(orphan_labels)})"
        )

    paired_ids = [cid for cid in case_map if cid in label_map]
    if not paired_ids:
        raise CorrelationError("Zero overlapping case_ids between cases and labels")
    return [(case_map[cid], label_map[cid]) for cid in paired_ids]


@dataclass
class PredictionRecord:
    case_id: str
    policy: str
    provenance: str
    seed: str | int
    score: float | None
    decision: str | int | bool
    t_in_ns: int
    t_out_ns: int
    state_counters: dict[str, Any] = field(default_factory=dict)
    error_code: str = "OK"

    def __post_init__(self) -> None:
        if self.provenance not in PROVENANCE_TAGS:
            raise CorruptArtifactError(f"Invalid provenance {self.provenance!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PredictionRecord":
        _require_fields(
            d,
            ("case_id", "policy", "provenance", "seed", "score", "decision", "t_in_ns", "t_out_ns"),
            "PredictionRecord",
        )
        return cls(
            case_id=str(d["case_id"]),
            policy=str(d["policy"]),
            provenance=str(d["provenance"]),
            seed=d["seed"],
            score=d["score"],
            decision=d["decision"],
            t_in_ns=int(d["t_in_ns"]),
            t_out_ns=int(d["t_out_ns"]),
            state_counters=dict(d.get("state_counters") or {}),
            error_code=str(d.get("error_code", "OK")),
        )


def write_predictions_parquet(
    path: Path | str, predictions: Iterable[PredictionRecord | dict[str, Any]]
) -> Path:
    """Write PredictionRecords atomically to Parquet with strict provenance validation."""
    rows = [
        p if isinstance(p, PredictionRecord) else PredictionRecord.from_dict(p)
        for p in predictions
    ]
    table = pa.table(
        {
            "case_id": pa.array([r.case_id for r in rows], type=pa.string()),
            "policy": pa.array([r.policy for r in rows], type=pa.string()),
            "provenance": pa.array([r.provenance for r in rows], type=pa.string()),
            "seed": pa.array([str(r.seed) for r in rows], type=pa.string()),
            "score": pa.array(
                [None if r.score is None or not math.isfinite(float(r.score)) else float(r.score) for r in rows],
                type=pa.float64(),
            ),
            "decision": pa.array([str(r.decision) for r in rows], type=pa.string()),
            "t_in_ns": pa.array([int(r.t_in_ns) for r in rows], type=pa.int64()),
            "t_out_ns": pa.array([int(r.t_out_ns) for r in rows], type=pa.int64()),
            "state_counters_json": pa.array(
                [json.dumps(sanitize_json_value(r.state_counters), sort_keys=True) for r in rows],
                type=pa.string(),
            ),
            "error_code": pa.array([r.error_code for r in rows], type=pa.string()),
        },
        schema=PREDICTIONS_ARROW_SCHEMA,
    )
    return write_parquet(path, table)


def read_predictions_parquet(path: Path | str) -> list[PredictionRecord]:
    """Read PredictionRecords from Parquet with schema validation."""
    table = read_parquet(path)
    expected = set(PREDICTIONS_ARROW_SCHEMA.names)
    actual = set(table.column_names)
    if not expected.issubset(actual):
        raise CorruptArtifactError(
            f"Predictions Parquet {path} missing columns: {sorted(expected - actual)}"
        )
    cols = table.to_pydict()
    records: list[PredictionRecord] = []
    n = table.num_rows
    for i in range(n):
        sc_raw = cols["state_counters_json"][i]
        try:
            sc = json.loads(sc_raw) if sc_raw else {}
        except json.JSONDecodeError as exc:
            raise CorruptArtifactError(f"Corrupt state_counters_json at row {i}: {exc}") from exc
        records.append(
            PredictionRecord(
                case_id=cols["case_id"][i],
                policy=cols["policy"][i],
                provenance=cols["provenance"][i],
                seed=cols["seed"][i],
                score=cols["score"][i],
                decision=cols["decision"][i],
                t_in_ns=cols["t_in_ns"][i],
                t_out_ns=cols["t_out_ns"][i],
                state_counters=sc,
                error_code=cols["error_code"][i],
            )
        )
    return records


@dataclass
class WakeEvent:
    session_id: str
    episode_id: str
    frame_seq: int
    ts_ns: int
    novelty_score: float | None
    policy: str
    frame_hash: str
    deadline_ns: int
    reason: str
    status: str
    lane: str

    def __post_init__(self) -> None:
        if self.lane not in WAKE_LANES:
            raise CorruptArtifactError(f"Invalid WakeEvent lane: {self.lane!r}")
        if self.status not in WAKE_STATUSES:
            raise CorruptArtifactError(f"Invalid WakeEvent status: {self.status!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "WakeEvent":
        _require_fields(
            d,
            (
                "session_id",
                "episode_id",
                "frame_seq",
                "ts_ns",
                "novelty_score",
                "policy",
                "frame_hash",
                "deadline_ns",
                "reason",
                "status",
                "lane",
            ),
            "WakeEvent",
        )
        return cls(
            session_id=str(d["session_id"]),
            episode_id=str(d["episode_id"]),
            frame_seq=int(d["frame_seq"]),
            ts_ns=int(d["ts_ns"]),
            novelty_score=d["novelty_score"],
            policy=str(d["policy"]),
            frame_hash=str(d["frame_hash"]),
            deadline_ns=int(d["deadline_ns"]),
            reason=str(d["reason"]),
            status=str(d["status"]),
            lane=str(d["lane"]),
        )


@dataclass
class ActionEvent:
    session_id: str
    seq: int
    task_family: str
    action_type: str
    artifact_category: str
    params_signature: str
    prev_error_family: str
    prev_state_hash: str
    observable_delta: float | None
    timestamp_ns: int
    deadline_ns: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ActionEvent":
        _require_fields(
            d,
            (
                "session_id",
                "seq",
                "task_family",
                "action_type",
                "artifact_category",
                "params_signature",
                "prev_error_family",
                "prev_state_hash",
                "observable_delta",
                "timestamp_ns",
                "deadline_ns",
            ),
            "ActionEvent",
        )
        return cls(
            session_id=str(d["session_id"]),
            seq=int(d["seq"]),
            task_family=str(d["task_family"]),
            action_type=str(d["action_type"]),
            artifact_category=str(d["artifact_category"]),
            params_signature=str(d["params_signature"]),
            prev_error_family=str(d["prev_error_family"]),
            prev_state_hash=str(d["prev_state_hash"]),
            observable_delta=d["observable_delta"],
            timestamp_ns=int(d["timestamp_ns"]),
            deadline_ns=int(d["deadline_ns"]),
        )


@dataclass
class DecisionEvent:
    session_id: str
    seq: int
    decision: str
    reason: str
    readout: float | None
    novelty_score: float | None
    state_epoch: int
    latency_ns: int

    def __post_init__(self) -> None:
        if self.decision not in GOVERNOR_DECISIONS:
            raise CorruptArtifactError(f"Invalid DecisionEvent decision: {self.decision!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DecisionEvent":
        _require_fields(
            d,
            (
                "session_id",
                "seq",
                "decision",
                "reason",
                "readout",
                "novelty_score",
                "state_epoch",
                "latency_ns",
            ),
            "DecisionEvent",
        )
        return cls(
            session_id=str(d["session_id"]),
            seq=int(d["seq"]),
            decision=str(d["decision"]),
            reason=str(d["reason"]),
            readout=d["readout"],
            novelty_score=d["novelty_score"],
            state_epoch=int(d["state_epoch"]),
            latency_ns=int(d["latency_ns"]),
        )


@dataclass
class FrozenManifest:
    schema_version: str
    stage: str
    revision: int
    created_utc: str
    master_seed: int
    config_hash: str
    dataset_lock_hash: str
    subgraph_hash: str
    input_adapter_spec: dict[str, Any]
    output_rules: dict[str, Any]
    search_bounds: dict[str, Any]
    controls: list[str]
    selected_candidate: dict[str, Any]
    thresholds: dict[str, Any]
    calibration_summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FrozenManifest":
        _require_fields(
            d,
            (
                "schema_version",
                "stage",
                "revision",
                "created_utc",
                "master_seed",
                "config_hash",
                "dataset_lock_hash",
                "subgraph_hash",
                "input_adapter_spec",
                "output_rules",
                "search_bounds",
                "controls",
                "selected_candidate",
                "thresholds",
                "calibration_summary",
            ),
            "FrozenManifest",
        )
        return cls(**{k: d[k] for k in cls.__dataclass_fields__})


@dataclass
class StageStatus:
    stage: str
    run_id: str
    execution_status: str
    technical_verdict: str
    started_utc: str
    finished_utc: str
    duration_s: float
    inputs: dict[str, Any]
    input_hashes: dict[str, str]
    code_git_sha: str
    config_hash: str
    seeds: dict[str, Any]
    metrics_summary: dict[str, Any]
    pending_reasons: list[str]
    error_log_path: str | None = None

    def __post_init__(self) -> None:
        if self.execution_status not in EXECUTION_STATUSES:
            raise CorruptArtifactError(f"Invalid execution_status: {self.execution_status!r}")
        if self.technical_verdict not in TECHNICAL_VERDICTS:
            raise CorruptArtifactError(f"Invalid technical_verdict: {self.technical_verdict!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "StageStatus":
        _require_fields(
            d,
            (
                "stage",
                "run_id",
                "execution_status",
                "technical_verdict",
                "started_utc",
                "finished_utc",
                "duration_s",
                "inputs",
                "input_hashes",
                "code_git_sha",
                "config_hash",
                "seeds",
                "metrics_summary",
                "pending_reasons",
            ),
            "StageStatus",
        )
        return cls(
            stage=str(d["stage"]),
            run_id=str(d["run_id"]),
            execution_status=str(d["execution_status"]),
            technical_verdict=str(d["technical_verdict"]),
            started_utc=str(d["started_utc"]),
            finished_utc=str(d["finished_utc"]),
            duration_s=float(d["duration_s"]),
            inputs=dict(d["inputs"]),
            input_hashes=dict(d["input_hashes"]),
            code_git_sha=str(d["code_git_sha"]),
            config_hash=str(d["config_hash"]),
            seeds=dict(d["seeds"]),
            metrics_summary=dict(d["metrics_summary"]),
            pending_reasons=list(d["pending_reasons"]),
            error_log_path=d.get("error_log_path"),
        )


@dataclass
class PipelineStatus:
    run_id: str
    profile: str
    started_utc: str
    updated_utc: str
    exit_code: int
    overall_execution_status: str
    stages: dict[str, dict[str, Any]]
    active_lock_pid: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PipelineStatus":
        _require_fields(
            d,
            (
                "run_id",
                "profile",
                "started_utc",
                "updated_utc",
                "exit_code",
                "overall_execution_status",
                "stages",
            ),
            "PipelineStatus",
        )
        return cls(
            run_id=str(d["run_id"]),
            profile=str(d["profile"]),
            started_utc=str(d["started_utc"]),
            updated_utc=str(d["updated_utc"]),
            exit_code=int(d["exit_code"]),
            overall_execution_status=str(d["overall_execution_status"]),
            stages=dict(d["stages"]),
            active_lock_pid=d.get("active_lock_pid"),
        )


@dataclass
class SharedReflexContract:
    schema_version: str
    provenance: str
    factory_execution_status: str
    factory_verdict: str
    vision_adapter_spec: dict[str, Any]
    calibration_stats: dict[str, Any]
    selected_recipe: dict[str, Any]
    graph_v1_path: str | None
    graph_v1_sha256: str | None
    native_bin_path: str | None
    fallback_mode: str | None
    notes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.provenance not in PROVENANCE_TAGS:
            raise CorruptArtifactError(f"Invalid provenance: {self.provenance!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SharedReflexContract":
        _require_fields(
            d,
            (
                "schema_version",
                "provenance",
                "factory_execution_status",
                "factory_verdict",
                "vision_adapter_spec",
                "calibration_stats",
                "selected_recipe",
            ),
            "SharedReflexContract",
        )
        return cls(
            schema_version=str(d["schema_version"]),
            provenance=str(d["provenance"]),
            factory_execution_status=str(d["factory_execution_status"]),
            factory_verdict=str(d["factory_verdict"]),
            vision_adapter_spec=dict(d["vision_adapter_spec"]),
            calibration_stats=dict(d["calibration_stats"]),
            selected_recipe=dict(d["selected_recipe"]),
            graph_v1_path=d.get("graph_v1_path"),
            graph_v1_sha256=d.get("graph_v1_sha256"),
            native_bin_path=d.get("native_bin_path"),
            fallback_mode=d.get("fallback_mode"),
            notes=list(d.get("notes") or []),
        )


@dataclass
class EnvReport:
    timestamp_utc: str
    macos_version: str | None
    build_version: str | None
    hw_model: str | None
    arch: str
    total_ram_bytes: int | None
    free_disk_bytes: int
    cpu_logical: int
    python_version: str
    uv_version: str | None
    clang_version: str | None
    clang_available: bool
    blas_info: dict[str, Any]
    opencv_version: str | None
    opencv_threads: int | None
    low_power_mode: bool | None
    memory_pressure: str | None
    git_sha: str | None
    git_dirty: bool | None
    uv_lock_sha256: str | None
    network_ok: bool | None
    cache_offline_ready: bool
    determinism_check_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EnvReport":
        _require_fields(
            d,
            (
                "timestamp_utc",
                "arch",
                "free_disk_bytes",
                "cpu_logical",
                "python_version",
                "clang_available",
                "blas_info",
                "cache_offline_ready",
                "determinism_check_passed",
            ),
            "EnvReport",
        )
        return cls(**{k: d[k] for k in cls.__dataclass_fields__})


@dataclass
class ControlChecks:
    control_name: str
    duplicates: int
    self_loops: int
    in_degree_l1_diff: int
    out_degree_l1_diff: int
    weight_multiset_preserved: bool
    edge_jaccard: float
    swap_acceptance_pct: float
    paths_to_output: int
    silent_or_saturated_flag: bool
    immutable_strata: list[str]
    valid: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ControlChecks":
        _require_fields(
            d,
            (
                "control_name",
                "duplicates",
                "self_loops",
                "in_degree_l1_diff",
                "out_degree_l1_diff",
                "weight_multiset_preserved",
                "edge_jaccard",
                "swap_acceptance_pct",
                "paths_to_output",
                "silent_or_saturated_flag",
                "immutable_strata",
                "valid",
            ),
            "ControlChecks",
        )
        return cls(**{k: d[k] for k in cls.__dataclass_fields__})
