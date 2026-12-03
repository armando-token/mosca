"""Decoupled deterministic replay viewer & standalone offline HTML exporter (Phase E1 / E10).

Strictly decoupled from simulator state, planner, and RNG: reads ONLY published
`warehouse_replay_frame_v1` JSONL logs and optional sibling R5 summary artifacts.
"""

from __future__ import annotations

import csv
import hashlib
import html
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping

REPLAY_SCHEMA_VERSION = "warehouse_replay_frame_v1"

# Cell type integers matching GridMap published in JSONL frames
_CELL_FREE = 0
_CELL_OBSTACLE = 1
_CELL_PICKUP = 2
_CELL_DROP = 3
_CELL_CORRIDOR = 4
_CELL_CROSSING = 5


def load_replay_frames(replay_path: Path) -> list[dict[str, Any]]:
    """Load and validate decoupled replay frames from a published JSONL file."""
    path = Path(replay_path)
    if not path.is_file():
        raise FileNotFoundError(f"Replay file not found: {path}")

    frames: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no}: replay frame must be a JSON object")
            schema = obj.get("schema_version")
            if schema != REPLAY_SCHEMA_VERSION:
                raise ValueError(
                    f"{path}:{line_no}: unexpected schema_version={schema!r} (expected {REPLAY_SCHEMA_VERSION!r})"
                )
            if "arms" not in obj or "grid" not in obj or "tick" not in obj:
                raise ValueError(f"{path}:{line_no}: missing required keys (tick/grid/arms)")
            frames.append(obj)

    if not frames:
        raise ValueError(f"Replay file contains no frames: {path}")

    frames.sort(key=lambda f: int(f["tick"]))
    return frames


def _robot_symbol(idx: int) -> str:
    if idx < 10:
        return str(idx)
    offset = idx - 10
    if offset < 26:
        return chr(ord("A") + offset)
    return "*"


def _render_single_grid_lines(
    grid: Mapping[str, Any],
    arm_snap: Mapping[str, Any],
    *,
    label: str,
) -> list[str]:
    height = int(grid["height"])
    width = int(grid["width"])
    cells = grid.get("cells") or []

    canvas: list[list[str]] = []
    for r in range(height):
        row_chars: list[str] = []
        row_cells = cells[r] if r < len(cells) else []
        for c in range(width):
            val = int(row_cells[c]) if c < len(row_cells) else _CELL_FREE
            if val == _CELL_OBSTACLE:
                row_chars.append("#")
            elif val == _CELL_PICKUP:
                row_chars.append("P")
            elif val == _CELL_DROP:
                row_chars.append("D")
            elif val == _CELL_CROSSING:
                row_chars.append("+")
            elif val == _CELL_CORRIDOR:
                row_chars.append(":")
            else:
                row_chars.append(".")
        canvas.append(row_chars)

    for bpos in arm_snap.get("blocked_cells") or ():
        br, bc = int(bpos[0]), int(bpos[1])
        if 0 <= br < height and 0 <= bc < width:
            canvas[br][bc] = "X"

    robots = sorted(arm_snap.get("robots") or (), key=lambda rb: str(rb.get("robot_id", "")))
    for idx, rb in enumerate(robots):
        pos = rb.get("pos") or [0, 0]
        rr, cc = int(pos[0]), int(pos[1])
        if 0 <= rr < height and 0 <= cc < width:
            canvas[rr][cc] = _robot_symbol(idx)

    header = (
        f"{label} | arm={arm_snap.get('arm', '?')} pol={arm_snap.get('policy', '?')} "
        f"| done={arm_snap.get('orders_completed', 0)}/{arm_snap.get('orders_emitted', 0)} "
        f"pend={arm_snap.get('orders_pending', 0)} blk={arm_snap.get('blocked_ticks_total', 0)} "
        f"iv={arm_snap.get('interventions_authorized', 0)}"
    )
    border = "+" + "-" * width + "+"
    lines = [header, border]
    for row_chars in canvas:
        lines.append("|" + "".join(row_chars) + "|")
    lines.append(border)

    iv_events = arm_snap.get("interventions") or ()
    if iv_events:
        iv_txt = "; ".join(
            f"{ev.get('target_id', '?')}:{ev.get('state', '?')}({ev.get('action', 'NONE')})"
            for ev in iv_events[:4]
        )
        lines.append(f"events: {iv_txt}")
    else:
        lines.append("events: none")
    return lines


def render_ascii_frame(frame: Mapping[str, Any], *, comparative: bool = True) -> str:
    """Render one published replay frame as deterministic split-screen (or single) ASCII."""
    grid = frame["grid"]
    meta = frame.get("scenario_meta") or {}
    arms = frame.get("arms") or {}
    p3 = arms.get("P3") or {}
    comp = arms.get("comparator") or {}

    tick = int(frame.get("tick", 0))
    horizon = int(frame.get("horizon_ticks", 0))
    replay_kind = str(frame.get("replay_kind", "unknown"))
    world_id = str(frame.get("world_id", meta.get("world_id", "unknown")))
    decision_source = str(frame.get("decision_source", "Mac"))
    comp_arm = str(meta.get("comparator_arm", comp.get("arm", "COMP")))

    top = (
        f"[{replay_kind}] world={world_id} tick={tick:03d}/{horizon:03d} "
        f"source=[{decision_source}] topology={meta.get('topology', grid.get('name', '?'))} "
        f"family={meta.get('family', '?')}"
    )

    p3_lines = _render_single_grid_lines(grid, p3, label="P3 (MB-GOVERNOR)")
    if not comparative or not comp:
        return "\n".join([top, *p3_lines])

    comp_lines = _render_single_grid_lines(grid, comp, label=f"Comparator ({comp_arm})")
    left_w = max(len(line) for line in p3_lines)
    max_rows = max(len(p3_lines), len(comp_lines))
    merged: list[str] = [top]
    for i in range(max_rows):
        l_txt = p3_lines[i] if i < len(p3_lines) else ""
        r_txt = comp_lines[i] if i < len(comp_lines) else ""
        merged.append(f"{l_txt.ljust(left_w)}   ||   {r_txt}")
    return "\n".join(merged)


def _extract_recovery_timeline(frames: list[Mapping[str, Any]], arm_key: str) -> list[dict[str, Any]]:
    timeline: list[dict[str, Any]] = []
    for fr in frames:
        snap = (fr.get("arms") or {}).get(arm_key) or {}
        for ev in snap.get("interventions") or ():
            timeline.append(
                {
                    "tick": int(ev.get("tick", fr.get("tick", 0))),
                    "target_id": str(ev.get("target_id", "")),
                    "zone_id": str(ev.get("zone_id", "")),
                    "state": str(ev.get("state", "")),
                    "action": str(ev.get("action", "")),
                    "score": float(ev.get("score", 0.0)),
                    "reason": str(ev.get("reason", "")),
                    "recovered_tick": ev.get("recovered_tick"),
                }
            )
    return timeline


def play_console_replay(
    replay_path: Path,
    *,
    speed: float = 1.0,
    max_frames: int | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    stream: Any = None,
) -> dict[str, Any]:
    """Play a decoupled JSONL replay to console and return a deterministic summary."""
    frames = load_replay_frames(replay_path)
    if max_frames is not None:
        frames = frames[: max(0, int(max_frames))]
    if not frames:
        raise ValueError("max_frames=0 left no frames to play")

    out_stream = stream if stream is not None else sys.stdout
    eff_speed = max(0.1, float(speed))
    delay_s = 0.05 / eff_speed

    rendered_chunks: list[str] = []
    for idx, fr in enumerate(frames):
        rendered = render_ascii_frame(fr, comparative=True)
        rendered_chunks.append(rendered)
        if out_stream is not None:
            out_stream.write(rendered + "\n\n")
        if idx + 1 < len(frames):
            if sleep_fn is not None:
                sleep_fn(delay_s)
            elif out_stream is sys.stdout and hasattr(out_stream, "isatty") and out_stream.isatty():
                time.sleep(delay_s)

    if out_stream is not None and hasattr(out_stream, "flush"):
        out_stream.flush()

    full_render = "\n\n".join(rendered_chunks)
    rendered_sha256 = hashlib.sha256(full_render.encode("utf-8")).hexdigest()
    first = frames[0]
    last = frames[-1]
    meta = dict(first.get("scenario_meta") or {})
    p3_last = (last.get("arms") or {}).get("P3") or {}
    cmp_last = (last.get("arms") or {}).get("comparator") or {}

    return {
        "schema_version": "warehouse_console_replay_summary_v1",
        "replay_path": str(Path(replay_path)),
        "replay_kind": str(first.get("replay_kind", "unknown")),
        "world_id": str(first.get("world_id", "unknown")),
        "decision_source": str(first.get("decision_source", "Mac")),
        "frames_played": len(frames),
        "comparator_arm": str(meta.get("comparator_arm", cmp_last.get("arm", "unknown"))),
        "candidate_policy": str(meta.get("candidate_policy", p3_last.get("policy", "unknown"))),
        "comparator_policy": str(meta.get("comparator_policy", cmp_last.get("policy", "unknown"))),
        "graph_hash": meta.get("graph_hash"),
        "provenance": meta.get("provenance"),
        "p3_final": {
            "orders_completed": int(p3_last.get("orders_completed", 0)),
            "orders_emitted": int(p3_last.get("orders_emitted", 0)),
            "orders_pending": int(p3_last.get("orders_pending", 0)),
            "blocked_ticks_total": int(p3_last.get("blocked_ticks_total", 0)),
            "committed_collisions": int(p3_last.get("committed_collisions", 0)),
            "interventions_authorized": int(p3_last.get("interventions_authorized", 0)),
        },
        "comparator_final": {
            "orders_completed": int(cmp_last.get("orders_completed", 0)),
            "orders_emitted": int(cmp_last.get("orders_emitted", 0)),
            "orders_pending": int(cmp_last.get("orders_pending", 0)),
            "blocked_ticks_total": int(cmp_last.get("blocked_ticks_total", 0)),
            "committed_collisions": int(cmp_last.get("committed_collisions", 0)),
            "interventions_authorized": int(cmp_last.get("interventions_authorized", 0)),
        },
        "p3_recovery_timeline": _extract_recovery_timeline(frames, "P3"),
        "comparator_recovery_timeline": _extract_recovery_timeline(frames, "comparator"),
        "rendered_sha256": rendered_sha256,
    }


def _safe_load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _auto_discover_summary_metrics(anchor_path: Path) -> dict[str, Any]:
    """Discover sibling R5 artifacts (`controls.json`, `benchmarks.json`, `run_manifest.json`, `verdict.md`)."""
    candidates = [anchor_path.parent, anchor_path.parent.parent, anchor_path.parent.parent.parent]
    found_dir: Path | None = None
    for cand in candidates:
        if any(
            (cand / fn).is_file()
            for fn in ("controls.json", "benchmarks.json", "run_manifest.json", "verdict.md", "per_world.csv")
        ):
            found_dir = cand
            break

    if found_dir is None:
        return {
            "discovered_from": None,
            "hardware": "untested",
            "hardware_reason": "no_uno_q_device_attached",
            "software_verdict": "NA",
            "arms_summary": {},
            "contrasts": {},
            "benchmarks": {},
            "verdict_excerpt": "",
        }

    manifest = _safe_load_json(found_dir / "run_manifest.json") or {}
    controls = _safe_load_json(found_dir / "controls.json") or {}
    benchmarks = _safe_load_json(found_dir / "benchmarks.json") or {}

    wh_controls = controls.get("warehouse") if "warehouse" in controls else controls
    contrasts = (wh_controls or {}).get("contrasts") or {}
    arms_summary = dict(contrasts.get("arms_summary") or {})

    # Fallback aggregate from per_world.csv if controls.json lacks arms_summary
    pw_path = found_dir / "per_world.csv"
    if not arms_summary and pw_path.is_file():
        try:
            by_arm: dict[str, list[dict[str, str]]] = {}
            with open(pw_path, "r", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    if row.get("split", "holdout") == "holdout":
                        by_arm.setdefault(str(row["arm"]), []).append(row)
            for arm_k, rows in by_arm.items():
                n = len(rows)
                arms_summary[arm_k] = {
                    "n_worlds": n,
                    "policy": rows[0].get("policy", arm_k),
                    "provenance": rows[0].get("provenance", "NA"),
                    "throughput_mean": sum(float(r["throughput_per_hr"]) for r in rows) / max(1, n),
                    "blocked_ticks_mean": sum(float(r["blocked_ticks_total"]) for r in rows) / max(1, n),
                    "orders_completed": sum(int(r["orders_completed"]) for r in rows),
                    "orders_emitted": sum(int(r["orders_emitted"]) for r in rows),
                    "committed_collisions_total": sum(int(r["committed_collisions"]) for r in rows),
                }
        except Exception:
            pass

    verdict_path = found_dir / "verdict.md"
    verdict_excerpt = ""
    if verdict_path.is_file():
        try:
            verdict_excerpt = verdict_path.read_text(encoding="utf-8")[:4000]
        except Exception:
            verdict_excerpt = ""

    wh_bench = benchmarks.get("warehouse") if "warehouse" in benchmarks else benchmarks
    return {
        "discovered_from": str(found_dir),
        "run_id": manifest.get("run_id"),
        "profile": manifest.get("profile"),
        "hardware": benchmarks.get("hardware", manifest.get("hardware", "untested")),
        "hardware_reason": benchmarks.get("hardware_reason", manifest.get("hardware_reason", "no_uno_q_device_attached")),
        "software_verdict": manifest.get("software_verdict", "NA"),
        "hardware_gate": manifest.get("hardware_gate", "Estado físico pendiente"),
        "comparator_arm": contrasts.get("comparator_arm"),
        "h2": contrasts.get("h2_high_congestion"),
        "guardrail_tp": contrasts.get("guardrail_low_med_throughput"),
        "guardrail_p95": contrasts.get("guardrail_p95_delivery"),
        "secondary_blocked": contrasts.get("secondary_blocked_ticks"),
        "h3": (contrasts.get("h3_rewired_contrast") or {}).get("blocked_reduction"),
        "arms_summary": arms_summary,
        "benchmarks": {
            "p95_at_32_sessions_ms": (wh_bench or {}).get("p95_at_32_sessions_ms"),
            "target_p95_ms": (wh_bench or {}).get("target_p95_ms", 5.0),
            "peak_rss_mib": (wh_bench or {}).get("peak_rss_mib"),
        },
        "verdict_excerpt": verdict_excerpt,
    }


def _resolve_replay_bundle(replay_paths: Mapping[str, Path] | Path) -> dict[str, Path]:
    if isinstance(replay_paths, Mapping):
        if not replay_paths:
            raise ValueError("replay_paths mapping must not be empty")
        return {str(k): Path(v) for k, v in replay_paths.items()}

    single = Path(replay_paths)
    bundle: dict[str, Path] = {}
    stem = single.stem
    bundle[stem] = single
    # Auto-discover sibling standard replays if present in the same directory
    for sibling_name in ("solved_deadlock", "legitimate_wait", "failure_case"):
        sib = single.parent / f"{sibling_name}.jsonl"
        if sib.is_file() and sibling_name not in bundle:
            bundle[sibling_name] = sib
    return bundle


def export_html_viewer(
    replay_paths: Mapping[str, Path] | Path,
    out_html: Path,
    *,
    title: str = "MB-GOVERNOR Warehouse Fleet — Decoupled 2D Comparative Viewer",
    summary_metrics: Mapping[str, Any] | None = None,
) -> Path:
    """Export a 100% offline standalone HTML/CSS/JS split-screen viewer for saved JSONL replays."""
    bundle_paths = _resolve_replay_bundle(replay_paths)
    replays_payload: dict[str, dict[str, Any]] = {}
    anchor_path: Path | None = None

    for key, rpath in bundle_paths.items():
        if anchor_path is None:
            anchor_path = rpath
        frames = load_replay_frames(rpath)
        first = frames[0]
        replays_payload[key] = {
            "key": key,
            "file": rpath.name,
            "replay_kind": str(first.get("replay_kind", key)),
            "world_id": str(first.get("world_id", "unknown")),
            "decision_source": str(first.get("decision_source", "Mac")),
            "grid": first["grid"],
            "scenario_meta": first.get("scenario_meta") or {},
            "frames": [
                {
                    "tick": int(fr["tick"]),
                    "decision_source": str(fr.get("decision_source", "Mac")),
                    "arms": fr["arms"],
                }
                for fr in frames
            ],
            "timelines": {
                "P3": _extract_recovery_timeline(frames, "P3"),
                "comparator": _extract_recovery_timeline(frames, "comparator"),
            },
        }

    assert anchor_path is not None
    summary_obj = dict(summary_metrics) if summary_metrics is not None else _auto_discover_summary_metrics(anchor_path)

    payload_json = json.dumps(
        {
            "title": title,
            "replays": replays_payload,
            "summary": summary_obj,
        },
        separators=(",", ":"),
    ).replace("</", "<\\/")

    safe_title = html.escape(title)
    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{safe_title}</title>
<style>
  :root {{
    --bg: #0f172a;
    --panel: #1e293b;
    --panel-alt: #162032;
    --border: #334155;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --ok: #22c55e;
    --warn: #f59e0b;
    --err: #ef4444;
    --p3: #0ea5e9;
    --cmp: #a78bfa;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 16px;
    font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.4;
  }}
  header {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 12px 16px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    margin-bottom: 14px;
  }}
  h1 {{ font-size: 18px; margin: 0; }}
  .badges {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
  .badge {{
    font-size: 12px;
    font-weight: 600;
    padding: 3px 9px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--panel-alt);
  }}
  .badge-source {{ border-color: var(--accent); color: var(--accent); }}
  .badge-hw {{ border-color: var(--warn); color: var(--warn); }}
  .badge-decoupled {{ border-color: var(--ok); color: var(--ok); }}
  .controls-bar {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
    padding: 10px 14px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    margin-bottom: 14px;
  }}
  button, select {{
    background: var(--panel-alt);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 12px;
    font-size: 13px;
    cursor: pointer;
  }}
  button:hover {{ border-color: var(--accent); }}
  button.primary {{ background: #0369a1; border-color: var(--accent); }}
  .slider-wrap {{ display: flex; align-items: center; gap: 6px; font-size: 13px; color: var(--muted); }}
  input[type="range"] {{ accent-color: var(--accent); }}
  .split-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(380px, 1fr));
    gap: 14px;
    margin-bottom: 14px;
  }}
  .arm-card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px;
  }}
  .arm-header {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    border-bottom: 1px solid var(--border);
    padding-bottom: 8px;
    margin-bottom: 10px;
  }}
  .arm-title {{ font-weight: 700; font-size: 15px; }}
  .arm-title.p3 {{ color: var(--p3); }}
  .arm-title.cmp {{ color: var(--cmp); }}
  .metrics-row {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 6px;
    margin-bottom: 10px;
  }}
  .metric-box {{
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px;
    text-align: center;
  }}
  .metric-val {{ font-size: 15px; font-weight: 700; }}
  .metric-lbl {{ font-size: 11px; color: var(--muted); }}
  canvas.board {{
    display: block;
    width: 100%;
    max-width: 520px;
    height: auto;
    margin: 0 auto 10px auto;
    background: #0b1120;
    border: 1px solid var(--border);
    border-radius: 6px;
    image-rendering: pixelated;
  }}
  .legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    font-size: 11px;
    color: var(--muted);
    margin-bottom: 8px;
  }}
  .dot {{
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 2px;
    margin-right: 4px;
    vertical-align: middle;
  }}
  .sub-panel {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px;
    margin-bottom: 14px;
  }}
  .sub-panel h2 {{ font-size: 15px; margin: 0 0 8px 0; }}
  .timeline-list {{
    max-height: 170px;
    overflow-y: auto;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px;
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 8px;
  }}
  .tl-item {{ padding: 2px 0; border-bottom: 1px dashed #263348; }}
  .tl-state-detected {{ color: var(--warn); }}
  .tl-state-intervention_authorized {{ color: var(--accent); }}
  .tl-state-recovered {{ color: var(--ok); }}
  .tl-state-rejected, .tl-state-unrecovered_replan {{ color: var(--err); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ border: 1px solid var(--border); padding: 6px 8px; text-align: left; }}
  th {{ background: var(--panel-alt); color: var(--muted); }}
  .walkthrough {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 8px;
    margin-top: 8px;
  }}
  .wt-step {{
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 8px;
    font-size: 12px;
  }}
  .wt-step strong {{ color: var(--accent); display: block; margin-bottom: 2px; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>{safe_title}</h1>
    <div id="meta-line" style="font-size:12px;color:var(--muted);">Loading decoupled JSONL replay...</div>
  </div>
  <div class="badges">
    <span class="badge badge-decoupled">Decoupled UI (JSONL only)</span>
    <span id="badge-source" class="badge badge-source">decision_source: Mac</span>
    <span id="badge-hw" class="badge badge-hw">hardware: untested</span>
  </div>
</header>

<div class="controls-bar">
  <label style="font-size:13px;color:var(--muted);">Replay:
    <select id="replay-select"></select>
  </label>
  <button id="btn-play" class="primary">Play</button>
  <button id="btn-back">Step -1</button>
  <button id="btn-fwd">Step +1</button>
  <button id="btn-reset">Reset</button>
  <div class="slider-wrap">
    <span>Tick</span>
    <input id="tick-slider" type="range" min="0" max="0" value="0" />
    <span id="tick-label">0 / 0</span>
  </div>
  <div class="slider-wrap">
    <span>Speed</span>
    <input id="speed-slider" type="range" min="0.5" max="8" step="0.5" value="1" />
    <span id="speed-label">1.0x</span>
  </div>
</div>

<div class="split-grid">
  <div class="arm-card">
    <div class="arm-header">
      <span class="arm-title p3" id="p3-title">P3 — MB-GOVERNOR</span>
      <span id="p3-pol" style="font-size:12px;color:var(--muted);"></span>
    </div>
    <div class="metrics-row" id="p3-metrics"></div>
    <canvas id="canvas-p3" class="board" width="480" height="480"></canvas>
    <div class="legend">
      <span><i class="dot" style="background:#334155"></i>Obstacle</span>
      <span><i class="dot" style="background:#166534"></i>Pickup (P)</span>
      <span><i class="dot" style="background:#1e40af"></i>Drop (D)</span>
      <span><i class="dot" style="background:#78350f"></i>Crossing (+)</span>
      <span><i class="dot" style="background:#dc2626"></i>Blocked Fault</span>
      <span><i class="dot" style="background:#38bdf8"></i>Robot</span>
      <span><i class="dot" style="background:#f59e0b"></i>Priority Bump</span>
      <span><i class="dot" style="background:#a855f7"></i>Defer/Yield</span>
    </div>
    <div class="timeline-list" id="p3-timeline"></div>
  </div>

  <div class="arm-card">
    <div class="arm-header">
      <span class="arm-title cmp" id="cmp-title">Comparator</span>
      <span id="cmp-pol" style="font-size:12px;color:var(--muted);"></span>
    </div>
    <div class="metrics-row" id="cmp-metrics"></div>
    <canvas id="canvas-cmp" class="board" width="480" height="480"></canvas>
    <div class="legend">
      <span>Identical map, order stream, and exogenous faults</span>
    </div>
    <div class="timeline-list" id="cmp-timeline"></div>
  </div>
</div>

<div class="sub-panel">
  <h2>0–90s Demo Narrative &amp; Aggregate Holdout Summary</h2>
  <div class="walkthrough">
    <div class="wt-step"><strong>0–20s Split-Screen Setup</strong>Identical map, orders, and faults between P3 (MB-GOVERNOR) and strongest comparator.</div>
    <div class="wt-step"><strong>20–50s Solved Deadlock</strong>Switch to <code>solved_deadlock</code>: inspect <code>detected -&gt; intervention_authorized -&gt; recovered</code> timeline.</div>
    <div class="wt-step"><strong>50–70s Legitimate Wait</strong>Switch to <code>legitimate_wait</code>: advancing queue respected without false intervention.</div>
    <div class="wt-step"><strong>70–90s Aggregate &amp; Failure</strong>Switch to <code>failure_case</code> and inspect aggregate P0–P5 throughput, blocked ticks, and 95% CIs below.</div>
  </div>
  <div id="aggregate-summary" style="margin-top:12px;"></div>
</div>

<script id="mosca-replay-data" type="application/json">{payload_json}</script>
<script>
(function() {{
  const DATA = JSON.parse(document.getElementById("mosca-replay-data").textContent);
  const replays = DATA.replays || {{}};
  const replayKeys = Object.keys(replays);
  let activeKey = replayKeys[0];
  let tickIdx = 0;
  let playing = false;
  let speed = 1.0;
  let timer = null;

  const sel = document.getElementById("replay-select");
  const btnPlay = document.getElementById("btn-play");
  const btnBack = document.getElementById("btn-back");
  const btnFwd = document.getElementById("btn-fwd");
  const btnReset = document.getElementById("btn-reset");
  const tickSlider = document.getElementById("tick-slider");
  const tickLabel = document.getElementById("tick-label");
  const speedSlider = document.getElementById("speed-slider");
  const speedLabel = document.getElementById("speed-label");

  replayKeys.forEach((k) => {{
    const opt = document.createElement("option");
    opt.value = k;
    opt.textContent = k + " (" + replays[k].world_id + ")";
    sel.appendChild(opt);
  }});

  function currentReplay() {{ return replays[activeKey]; }}

  function drawBoard(canvasId, grid, snap) {{
    const canvas = document.getElementById(canvasId);
    const ctx = canvas.getContext("2d");
    const h = grid.height;
    const w = grid.width;
    const cellPx = Math.max(10, Math.floor(Math.min(480 / Math.max(1, w), 480 / Math.max(1, h))));
    canvas.width = w * cellPx;
    canvas.height = h * cellPx;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const cells = grid.cells || [];
    for (let r = 0; r < h; r++) {{
      for (let c = 0; c < w; c++) {{
        const v = (cells[r] && cells[r][c] !== undefined) ? cells[r][c] : 0;
        let fill = "#0f172a";
        if (v === 1) fill = "#334155";
        else if (v === 2) fill = "#14532d";
        else if (v === 3) fill = "#1e3a8a";
        else if (v === 4) fill = "#1e293b";
        else if (v === 5) fill = "#78350f";
        ctx.fillStyle = fill;
        ctx.fillRect(c * cellPx, r * cellPx, cellPx - 1, cellPx - 1);
      }}
    }}

    (snap.blocked_cells || []).forEach(([br, bc]) => {{
      ctx.fillStyle = "#dc2626";
      ctx.fillRect(bc * cellPx + 2, br * cellPx + 2, cellPx - 5, cellPx - 5);
    }});

    const robots = (snap.robots || []).slice().sort((a, b) => String(a.robot_id).localeCompare(String(b.robot_id)));
    robots.forEach((rb, idx) => {{
      const [rr, cc] = rb.pos || [0, 0];
      if (rb.goal) {{
        const [gr, gc] = rb.goal;
        ctx.strokeStyle = "rgba(56, 189, 248, 0.35)";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo((cc + 0.5) * cellPx, (rr + 0.5) * cellPx);
        ctx.lineTo((gc + 0.5) * cellPx, (gr + 0.5) * cellPx);
        ctx.stroke();
      }}
      let color = "#38bdf8";
      if (rb.bump) color = "#f59e0b";
      else if (rb.defer) color = "#a855f7";
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc((cc + 0.5) * cellPx, (rr + 0.5) * cellPx, Math.max(4, cellPx * 0.36), 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#0b1120";
      ctx.font = "bold " + Math.max(8, Math.floor(cellPx * 0.45)) + "px monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(String(idx), (cc + 0.5) * cellPx, (rr + 0.5) * cellPx);
    }});
  }}

  function renderMetrics(containerId, snap) {{
    const el = document.getElementById(containerId);
    const items = [
      ["Done", (snap.orders_completed || 0) + "/" + (snap.orders_emitted || 0)],
      ["Pending", snap.orders_pending || 0],
      ["Blocked", snap.blocked_ticks_total || 0],
      ["Interv.", snap.interventions_authorized || 0],
      ["Collisions", snap.committed_collisions || 0]
    ];
    el.innerHTML = items.map(([k, v]) =>
      "<div class=\\"metric-box\\"><div class=\\"metric-val\\">" + v + "</div><div class=\\"metric-lbl\\">" + k + "</div></div>"
    ).join("");
  }}

  function renderTimeline(containerId, timeline, curTick) {{
    const el = document.getElementById(containerId);
    const visible = (timeline || []).filter((ev) => ev.tick <= curTick);
    if (!visible.length) {{
      el.innerHTML = "<div class=\\"tl-item\\" style=\\"color:var(--muted);\\">No intervention events up to tick " + curTick + "</div>";
      return;
    }}
    el.innerHTML = visible.map((ev) =>
      "<div class=\\"tl-item tl-state-" + ev.state + "\\">" +
      "t=" + ev.tick + " [" + ev.state + "] " + ev.target_id + " -> " + ev.action +
      " (score=" + (ev.score === null || ev.score === undefined ? "NA" : Number(ev.score).toFixed(3)) + ", " + ev.reason + ")" +
      "</div>"
    ).join("");
  }}

  function renderAggregateSummary() {{
    const s = DATA.summary || {{}};
    const el = document.getElementById("aggregate-summary");
    const hwBadge = document.getElementById("badge-hw");
    hwBadge.textContent = "hardware: " + (s.hardware || "untested") + " (" + (s.hardware_reason || "no_uno_q_device_attached") + ")";

    const arms = s.arms_summary || {{}};
    const armKeys = Object.keys(arms).sort();
    let htmlStr = "<div style=\\"font-size:13px;margin-bottom:8px;\\">";
    if (s.run_id) {{
      htmlStr += "<strong>Run:</strong> <code>" + s.run_id + "</code> (" + (s.profile || "") + ") | ";
    }}
    htmlStr += "<strong>software_verdict:</strong> <code>" + (s.software_verdict || "NA") + "</code> | ";
    htmlStr += "<strong>hardware_gate:</strong> <code>" + (s.hardware_gate || "Estado físico pendiente") + "</code>";
    const fmtNum = (v, d) => (v === null || v === undefined || !Number.isFinite(Number(v))) ? "NA" : Number(v).toFixed(d);
    if (s.benchmarks && s.benchmarks.p95_at_32_sessions_ms !== null && s.benchmarks.p95_at_32_sessions_ms !== undefined) {{
      htmlStr += " | <strong>Mac IPC p95 @32s:</strong> <code>" + fmtNum(s.benchmarks.p95_at_32_sessions_ms, 3) + " ms</code> (target &lt;= " + s.benchmarks.target_p95_ms + " ms)";
    }}
    htmlStr += "</div>";

    if (s.h2 || s.secondary_blocked || s.h3) {{
      const fmtEst = (obj) => {{
        if (!obj) return "NA";
        return fmtNum(obj.estimate, 4) + " [" + fmtNum(obj.ci_low, 4) + ", " + fmtNum(obj.ci_high, 4) + "] (" + (obj.verdict || "NA") + ")";
      }};
      htmlStr += "<div style=\\"font-size:12px;color:var(--muted);margin-bottom:8px;\\">" +
        "H2 High-Congestion Throughput vs " + (s.comparator_arm || "P1/P2") + ": <code>" + fmtEst(s.h2) + "</code> | " +
        "Secondary Blocked Ticks Reduction: <code>" + fmtEst(s.secondary_blocked) + "</code> | " +
        "H3 Rewired Contrast: <code>" + fmtEst(s.h3) + "</code>" +
        "</div>";
    }}

    if (armKeys.length) {{
      htmlStr += "<table><thead><tr><th>Arm</th><th>Policy</th><th>Provenance</th><th>Worlds</th><th>Throughput/hr</th><th>Blocked Ticks</th><th>Completed/Emitted</th><th>Collisions</th></tr></thead><tbody>";
      armKeys.forEach((ak) => {{
        const r = arms[ak];
        htmlStr += "<tr><td><code>" + ak + "</code></td><td><code>" + r.policy + "</code></td><td>" + r.provenance + "</td>" +
          "<td>" + r.n_worlds + "</td><td>" + fmtNum(r.throughput_mean, 2) + "</td><td>" + fmtNum(r.blocked_ticks_mean, 2) + "</td>" +
          "<td>" + r.orders_completed + "/" + r.orders_emitted + "</td><td>" + r.committed_collisions_total + "</td></tr>";
      }});
      htmlStr += "</tbody></table>";
    }}
    el.innerHTML = htmlStr;
  }}

  function renderFrame() {{
    const rep = currentReplay();
    const frames = rep.frames || [];
    if (!frames.length) return;
    tickIdx = Math.max(0, Math.min(tickIdx, frames.length - 1));
    const fr = frames[tickIdx];
    const meta = rep.scenario_meta || {{}};

    tickSlider.max = String(frames.length - 1);
    tickSlider.value = String(tickIdx);
    tickLabel.textContent = fr.tick + " / " + frames[frames.length - 1].tick;

    document.getElementById("meta-line").textContent =
      "world=" + rep.world_id + " | family=" + (meta.family || "?") + " | topology=" + (meta.topology || "?") +
      " | provenance=" + (meta.provenance || "?") + " | graph_hash=" + String(meta.graph_hash || "").slice(0, 12);
    document.getElementById("badge-source").textContent = "decision_source: " + (fr.decision_source || rep.decision_source || "Mac");

    const p3 = fr.arms.P3;
    const cmp = fr.arms.comparator;
    document.getElementById("p3-pol").textContent = p3.policy + " (" + p3.arm + ")";
    document.getElementById("cmp-title").textContent = "Comparator (" + (meta.comparator_arm || cmp.arm) + ")";
    document.getElementById("cmp-pol").textContent = cmp.policy + " (" + cmp.arm + ")";

    renderMetrics("p3-metrics", p3);
    renderMetrics("cmp-metrics", cmp);
    drawBoard("canvas-p3", rep.grid, p3);
    drawBoard("canvas-cmp", rep.grid, cmp);
    renderTimeline("p3-timeline", rep.timelines.P3, fr.tick);
    renderTimeline("cmp-timeline", rep.timelines.comparator, fr.tick);
  }}

  function stopPlay() {{
    playing = false;
    btnPlay.textContent = "Play";
    if (timer !== null) {{
      clearInterval(timer);
      timer = null;
    }}
  }}

  function startPlay() {{
    stopPlay();
    playing = true;
    btnPlay.textContent = "Pause";
    const intervalMs = Math.max(40, Math.round(250 / speed));
    timer = setInterval(() => {{
      const rep = currentReplay();
      if (tickIdx + 1 >= rep.frames.length) {{
        stopPlay();
      }} else {{
        tickIdx += 1;
        renderFrame();
      }}
    }}, intervalMs);
  }}

  sel.addEventListener("change", () => {{
    stopPlay();
    activeKey = sel.value;
    tickIdx = 0;
    renderFrame();
  }});
  btnPlay.addEventListener("click", () => (playing ? stopPlay() : startPlay()));
  btnBack.addEventListener("click", () => {{ stopPlay(); tickIdx = Math.max(0, tickIdx - 1); renderFrame(); }});
  btnFwd.addEventListener("click", () => {{ stopPlay(); tickIdx += 1; renderFrame(); }});
  btnReset.addEventListener("click", () => {{ stopPlay(); tickIdx = 0; renderFrame(); }});
  tickSlider.addEventListener("input", () => {{ stopPlay(); tickIdx = Number(tickSlider.value); renderFrame(); }});
  speedSlider.addEventListener("input", () => {{
    speed = Number(speedSlider.value);
    speedLabel.textContent = speed.toFixed(1) + "x";
    if (playing) startPlay();
  }});

  renderAggregateSummary();
  renderFrame();
}})();
</script>
</body>
</html>
"""
    out_path = Path(out_html)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_doc, encoding="utf-8")
    return out_path


def run_demo_cli(
    args: Any = None,
    *,
    replay: Path | None = None,
    speed: float = 1.0,
    export_html: Path | None = None,
    summary_json: Path | None = None,
    max_frames: int | None = None,
) -> dict[str, Any]:
    """CLI entrypoint called by `mosca warehouse demo --replay ... [--speed X] [--export-html PATH]`."""
    if args is not None and not isinstance(args, Path):
        replay = getattr(args, "replay", replay)
        speed = float(getattr(args, "speed", speed))
        export_html = getattr(args, "export_html", export_html)
        summary_json = getattr(args, "summary_json", summary_json)
        max_frames = getattr(args, "max_frames", max_frames)

    if replay is None:
        raise ValueError("`replay` path is required")
    replay_path = Path(replay)

    summary = play_console_replay(
        replay_path,
        speed=speed,
        max_frames=max_frames,
    )

    if export_html is not None:
        extra_summary = _safe_load_json(Path(summary_json)) if summary_json is not None else None
        exported = export_html_viewer(
            replay_path,
            Path(export_html),
            summary_metrics=extra_summary,
        )
        summary["exported_html"] = str(exported)

    return summary


__all__ = [
    "REPLAY_SCHEMA_VERSION",
    "export_html_viewer",
    "load_replay_frames",
    "play_console_replay",
    "render_ascii_frame",
    "run_demo_cli",
]
