"""Unit & robustness tests for mosca.artifacts."""

from __future__ import annotations

from pathlib import Path

import pytest

from mosca.artifacts import (
    ActionEvent,
    CorrelationError,
    CorruptArtifactError,
    DecisionEvent,
    PredictionRecord,
    StageStatus,
    WakeEvent,
    correlate_cases_and_labels,
    format_root_id_str,
    parse_root_id_int64,
    read_json,
    read_jsonl,
    read_parquet,
    read_predictions_parquet,
    write_csv_atomic,
    write_json,
    write_jsonl,
    write_predictions_parquet,
)


def test_64bit_root_id_precision() -> None:
    rid = 720575940612345679  # > 2^53 (float64 loses precision here)
    assert float(rid) != rid
    s = format_root_id_str(rid)
    assert s == "720575940612345679"
    assert parse_root_id_int64(s) == rid


def test_json_jsonl_csv_and_parquet_roundtrip(tmp_path: Path) -> None:
    json_path = tmp_path / "stage.json"
    st = StageStatus(
        stage="factory",
        run_id="r1",
        execution_status="complete",
        technical_verdict="passes",
        started_utc="2026-12-03T00:00:00Z",
        finished_utc="2026-12-03T00:00:01Z",
        duration_s=1.0,
        inputs={"profile": "smoke"},
        input_hashes={"dataset_lock_hash": "abc"},
        code_git_sha="deadbeef",
        config_hash="cafebabe",
        seeds={"master_seed": 1},
        metrics_summary={"ba": 0.9, "missing": float("nan")},
        pending_reasons=[],
    )
    write_json(json_path, st.to_dict())
    loaded = read_json(json_path)
    assert loaded["metrics_summary"]["missing"] is None
    assert StageStatus.from_dict(loaded).stage == "factory"

    jsonl_path = tmp_path / "events.jsonl"
    ev = WakeEvent(
        session_id="s1",
        episode_id="ep1",
        frame_seq=0,
        ts_ns=100,
        novelty_score=0.75,
        policy="mb_wake",
        frame_hash="fh1",
        deadline_ns=2000,
        reason="novel",
        status="requested",
        lane="VLM_QUEUE",
    )
    write_jsonl(jsonl_path, [ev.to_dict()])
    events = read_jsonl(jsonl_path)
    assert WakeEvent.from_dict(events[0]).lane == "VLM_QUEUE"

    csv_path = tmp_path / "metrics.csv"
    write_csv_atomic(csv_path, ["name", "val"], [{"name": "ba", "val": None}])
    assert "ba,NA\n" in csv_path.read_text(encoding="utf-8")

    pq_path = tmp_path / "predictions.parquet"
    preds = [
        PredictionRecord(
            case_id="c1",
            policy="flywire",
            provenance="flywire_real",
            seed="123",
            score=0.88,
            decision="ALERT",
            t_in_ns=10,
            t_out_ns=20,
            state_counters={"spikes": 4},
        )
    ]
    write_predictions_parquet(pq_path, preds)
    read_back = read_predictions_parquet(pq_path)
    assert len(read_back) == 1
    assert read_back[0].provenance == "flywire_real"
    assert read_back[0].state_counters == {"spikes": 4}


def test_corrupt_json_jsonl_and_parquet_rejected(tmp_path: Path) -> None:
    fixtures_dir = Path(__file__).resolve().parents[1] / "fixtures"
    with pytest.raises(CorruptArtifactError):
        read_json(fixtures_dir / "sample_corrupt.json")

    empty_json = tmp_path / "empty.json"
    empty_json.write_text("", encoding="utf-8")
    with pytest.raises(CorruptArtifactError):
        read_json(empty_json)

    list_json = tmp_path / "list.json"
    list_json.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(CorruptArtifactError):
        read_json(list_json)

    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text('{"ok": 1}\n{broken\n', encoding="utf-8")
    with pytest.raises(CorruptArtifactError):
        read_jsonl(bad_jsonl)

    bad_pq = tmp_path / "corrupt.parquet"
    bad_pq.write_bytes(b"NOT_A_PARQUET_FILE_12345")
    with pytest.raises(CorruptArtifactError):
        read_parquet(bad_pq)


def test_schema_validation_rejects_invalid_enums() -> None:
    with pytest.raises(CorruptArtifactError):
        PredictionRecord(
            case_id="c1",
            policy="p",
            provenance="unknown_prov",
            seed="1",
            score=0.5,
            decision="1",
            t_in_ns=0,
            t_out_ns=1,
        )
    with pytest.raises(CorruptArtifactError):
        DecisionEvent(
            session_id="s1",
            seq=0,
            decision="HALT",
            reason="x",
            readout=0.1,
            novelty_score=0.2,
            state_epoch=1,
            latency_ns=50,
        )
    ae = ActionEvent.from_dict(
        {
            "session_id": "s1",
            "seq": 1,
            "task_family": "sort",
            "action_type": "edit",
            "artifact_category": "code",
            "params_signature": "p",
            "prev_error_family": "none",
            "prev_state_hash": "h",
            "observable_delta": 0.25,
            "timestamp_ns": 100,
            "deadline_ns": 200,
        }
    )
    assert ae.seq == 1


def test_correlate_cases_and_labels_strict_and_negative(tmp_path: Path) -> None:
    fixtures_dir = Path(__file__).resolve().parents[1] / "fixtures"
    cases = read_jsonl(fixtures_dir / "sample_cases.jsonl")
    labels = read_jsonl(fixtures_dir / "sample_labels.jsonl")
    paired = correlate_cases_and_labels(cases, labels, strict=True)
    assert len(paired) == 4

    # Mismatched / uncorrelatable IDs
    bad_labels = [{"case_id": "unmatched_id_999", "label_class": 1}]
    with pytest.raises(CorrelationError):
        correlate_cases_and_labels(cases, bad_labels, strict=True)

    with pytest.raises(CorrelationError):
        correlate_cases_and_labels(cases, bad_labels, strict=False)

    # Duplicate case_id in labels
    dup_labels = labels + [labels[0]]
    with pytest.raises(CorrelationError):
        correlate_cases_and_labels(cases, dup_labels, strict=True)
