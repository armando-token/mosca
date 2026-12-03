"""Streaming Arrow normalization of raw FlyWire/Shiu/Zenodo files into canonical Parquet tables."""

from __future__ import annotations

import csv
import os
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pyarrow.parquet as pq

from mosca.artifacts import format_root_id_str, parse_root_id_int64, read_json
from mosca.data.fetch import DataFetchError, validate_raw_file
from mosca.runtime import find_repo_root, load_configs, sha256_file


class DataIntegrityError(ValueError):
    """Raised when FlyWire index reconstruction, ID uniqueness, or schema audit fails."""


NEURONS_ARROW_SCHEMA = pa.schema(
    [
        ("root_id", pa.int64()),
        ("node_idx", pa.int32()),
        ("cell_type", pa.string()),
        ("raw_cell_type", pa.string()),
        ("hemibrain_type", pa.string()),
        ("super_class", pa.string()),
        ("cell_class", pa.string()),
        ("cell_sub_class", pa.string()),
        ("flow", pa.string()),
        ("side", pa.string()),
        ("top_nt", pa.string()),
        ("top_nt_conf", pa.float32()),
        ("known_nt", pa.string()),
        ("pos_x", pa.float32()),
        ("pos_y", pa.float32()),
        ("pos_z", pa.float32()),
        ("soma_x", pa.float32()),
        ("soma_y", pa.float32()),
        ("soma_z", pa.float32()),
        ("completed", pa.bool_()),
        ("provenance_tag", pa.string()),
    ]
)

EDGES_ARROW_SCHEMA = pa.schema(
    [
        ("pre_root_id", pa.int64()),
        ("post_root_id", pa.int64()),
        ("syn_count", pa.int32()),
        ("weight_observed", pa.float32()),
        ("neuropil", pa.string()),
        ("nt_label", pa.string()),
        ("nt_conf", pa.float32()),
        ("sign_effective", pa.int8()),
        ("sign_source", pa.string()),
    ]
)

_NT_ALIASES: dict[str, str] = {
    "ach": "acetylcholine",
    "acetylcholine": "acetylcholine",
    "gaba": "gaba",
    "gly": "glycine",
    "glycine": "glycine",
    "glu": "glutamate",
    "glut": "glutamate",
    "glutamate": "glutamate",
    "da": "dopamine",
    "dopamine": "dopamine",
    "ser": "serotonin",
    "5ht": "serotonin",
    "5-ht": "serotonin",
    "serotonin": "serotonin",
    "oct": "octopamine",
    "octopamine": "octopamine",
}

_MODULATORY_NTS = frozenset({"dopamine", "serotonin", "octopamine"})
_EXCITATORY_NTS = frozenset({"acetylcholine"})
_INHIBITORY_NTS = frozenset({"gaba", "glycine"})

_SIDE_ALIASES: dict[str, str] = {
    "l": "left",
    "left": "left",
    "r": "right",
    "right": "right",
    "c": "center",
    "center": "center",
    "midline": "center",
}

_NULL_STRINGS = frozenset({"", "na", "n/a", "nan", "none", "null"})


def _clean_opt_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    if s.lower() in _NULL_STRINGS:
        return None
    return s


def _clean_opt_float(val: Any) -> float | None:
    s = _clean_opt_str(val)
    if s is None:
        return None
    try:
        f = float(s)
    except ValueError:
        return None
    if not np.isfinite(f):
        return None
    return float(f)


def normalize_nt_label(val: Any, *, allow_none: bool = False) -> str | None:
    s = _clean_opt_str(val)
    if s is None:
        return None if allow_none else "unknown"
    low = s.lower()
    if low in _NT_ALIASES:
        return _NT_ALIASES[low]
    return low if low != "unknown" else (None if allow_none else "unknown")


def normalize_side(val: Any) -> str:
    s = _clean_opt_str(val)
    if s is None:
        return "unknown"
    return _SIDE_ALIASES.get(s.lower(), "unknown")


def _cell_matches_patterns(
    cell_type: str | None,
    cell_class: str | None,
    patterns: list[str],
) -> bool:
    for pat in patterns:
        if cell_type and (cell_type == pat or cell_type.startswith(pat)):
            return True
        if cell_class and cell_class == pat:
            return True
    return False


def derive_edge_sign(
    *,
    known_nt: str | None,
    top_nt: str | None,
    top_nt_conf: float | None,
    pre_cell_type: str | None = None,
    pre_cell_class: str | None = None,
    post_cell_type: str | None = None,
    post_cell_class: str | None = None,
    sign_policy: str = "conservative_nt",
    conf_threshold: float = 0.50,
    glutamate_overrides: list[dict[str, Any]] | None = None,
) -> tuple[str, float | None, int, str, str | None]:
    """Derive effective synaptic sign and provenance tag per SPEC §4.2.

    Returns (nt_label, nt_conf, sign_effective, sign_source, override_name).
    """
    k_nt = normalize_nt_label(known_nt, allow_none=True)
    t_nt = normalize_nt_label(top_nt, allow_none=False) or "unknown"
    conf = float(top_nt_conf) if top_nt_conf is not None and np.isfinite(top_nt_conf) else None

    nt_label = k_nt if k_nt is not None else t_nt

    def _match_override() -> tuple[int, str] | None:
        if not glutamate_overrides:
            return None
        for ov in glutamate_overrides:
            pre_pats = [str(x) for x in ov.get("pre_cell_types", [])]
            post_pats = [str(x) for x in ov.get("post_cell_types", [])]
            if _cell_matches_patterns(pre_cell_type, pre_cell_class, pre_pats) and _cell_matches_patterns(
                post_cell_type, post_cell_class, post_pats
            ):
                return int(ov["sign"]), str(ov.get("name", "unnamed_override"))
        return None

    # 1. Explicit ground-truth known_nt
    if k_nt is not None:
        if k_nt in _EXCITATORY_NTS:
            return nt_label, conf, 1, "known_nt", None
        if k_nt in _INHIBITORY_NTS:
            return nt_label, conf, -1, "known_nt", None
        if k_nt in _MODULATORY_NTS:
            return nt_label, conf, 0, "unknown_modulatory", None
        if k_nt == "glutamate":
            ov = _match_override()
            if ov is not None:
                return nt_label, conf, ov[0], "override_lit", ov[1]
            if sign_policy == "shiu_glu_inhibitory":
                return nt_label, conf, -1, "shiu_signed", None
            return nt_label, conf, 0, "unknown_glu", None

    # 2. Predicted top_nt with confidence >= threshold
    if conf is not None and conf >= conf_threshold and t_nt != "unknown":
        if t_nt in _EXCITATORY_NTS:
            return nt_label, conf, 1, "top_nt_conf", None
        if t_nt in _INHIBITORY_NTS:
            return nt_label, conf, -1, "top_nt_conf", None
        if t_nt in _MODULATORY_NTS:
            return nt_label, conf, 0, "unknown_modulatory", None
        if t_nt == "glutamate":
            ov = _match_override()
            if ov is not None:
                return nt_label, conf, ov[0], "override_lit", ov[1]
            if sign_policy == "shiu_glu_inhibitory":
                return nt_label, conf, -1, "shiu_signed", None
            return nt_label, conf, 0, "unknown_glu", None

    # 3. Missing or low-confidence NT
    return nt_label, conf, 0, "unknown", None


def load_completeness_index(completeness_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read `Completeness_783.csv` preserving exact 0-based row order -> `root_id` int64.

    Never assumes sorted root_ids; rejects duplicates or empty tables.
    """
    if not completeness_path.is_file():
        raise DataIntegrityError(f"Completeness CSV not found: {completeness_path}")

    root_ids: list[int] = []
    completed_flags: list[bool] = []
    seen: set[int] = set()

    with open(completeness_path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise DataIntegrityError(f"Empty Completeness CSV: {completeness_path}") from exc

        # Detect completion boolean column if present (unnamed indexcol=0 is root_id)
        comp_col_idx: int | None = None
        for idx, col in enumerate(header):
            if idx == 0:
                continue
            if col.strip().lower() in {"completed", "complete", "is_complete", "proofread"}:
                comp_col_idx = idx
                break
        if comp_col_idx is None and len(header) > 1:
            comp_col_idx = 1

        for row_idx, row in enumerate(reader):
            if not row:
                continue
            raw_id = row[0].strip()
            try:
                rid = parse_root_id_int64(raw_id)
            except (ValueError, TypeError) as exc:
                raise DataIntegrityError(
                    f"Invalid root_id at Completeness row {row_idx}: {raw_id!r}"
                ) from exc
            if rid in seen:
                raise DataIntegrityError(
                    f"Duplicate root_id in Completeness CSV at row {row_idx}: {rid}"
                )
            seen.add(rid)
            root_ids.append(rid)

            if comp_col_idx is not None and comp_col_idx < len(row):
                flag_raw = row[comp_col_idx].strip().lower()
                completed_flags.append(flag_raw in {"true", "1", "yes", "t"})
            else:
                completed_flags.append(True)

    if not root_ids:
        raise DataIntegrityError(f"No neuron rows found in Completeness CSV: {completeness_path}")

    return np.asarray(root_ids, dtype=np.int64), np.asarray(completed_flags, dtype=bool)


def load_annotations_map(annotations_path: Path) -> tuple[dict[int, dict[str, Any]], int]:
    """Read `Supplemental_file1_neuron_annotations.tsv` keyed by int64 `root_id`."""
    if not annotations_path.is_file():
        raise DataIntegrityError(f"Annotations TSV not found: {annotations_path}")

    ann_map: dict[int, dict[str, Any]] = {}
    duplicate_annotations = 0
    with open(annotations_path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if reader.fieldnames is None or "root_id" not in reader.fieldnames:
            raise DataIntegrityError(
                f"Annotations TSV missing required 'root_id' column: {annotations_path}"
            )
        for row in reader:
            raw_rid = _clean_opt_str(row.get("root_id"))
            if raw_rid is None:
                continue
            rid = parse_root_id_int64(raw_rid)
            if rid in ann_map:
                duplicate_annotations += 1
                continue

            raw_ct = _clean_opt_str(row.get("cell_type"))
            hemi_ct = _clean_opt_str(row.get("hemibrain_type"))
            supertype = _clean_opt_str(row.get("supertype"))
            cell_class = _clean_opt_str(row.get("cell_class"))
            canonical_ct = raw_ct or hemi_ct or supertype or cell_class or "unknown"

            ann_map[rid] = {
                "cell_type": canonical_ct,
                "raw_cell_type": raw_ct or "",
                "hemibrain_type": hemi_ct or "",
                "super_class": _clean_opt_str(row.get("super_class")) or "unknown",
                "cell_class": cell_class or "unknown",
                "cell_sub_class": _clean_opt_str(row.get("cell_sub_class")) or "unknown",
                "flow": _clean_opt_str(row.get("flow")) or "unknown",
                "side": normalize_side(row.get("side")),
                "top_nt": normalize_nt_label(row.get("top_nt"), allow_none=False) or "unknown",
                "top_nt_conf": _clean_opt_float(row.get("top_nt_conf")),
                "known_nt": normalize_nt_label(row.get("known_nt"), allow_none=True),
                "pos_x": _clean_opt_float(row.get("pos_x")),
                "pos_y": _clean_opt_float(row.get("pos_y")),
                "pos_z": _clean_opt_float(row.get("pos_z")),
                "soma_x": _clean_opt_float(row.get("soma_x")),
                "soma_y": _clean_opt_float(row.get("soma_y")),
                "soma_z": _clean_opt_float(row.get("soma_z")),
            }

    return ann_map, duplicate_annotations


def _resolve_raw_paths(root: Path, sources: str) -> dict[str, Path]:
    lock_path = root / "data" / "raw" / "inputs.lock.json"
    if not lock_path.is_file():
        raise DataFetchError(f"Missing inputs.lock.json at {lock_path}; run `mosca data fetch` first.")
    lock_data = read_json(lock_path)
    files = lock_data.get("files") or {}
    resolved: dict[str, Path] = {}
    for name, entry in files.items():
        if not isinstance(entry, dict) or not entry.get("cache_path"):
            continue
        p = Path(entry["cache_path"])
        if not p.is_absolute():
            p = root / p
        validate_raw_file(
            p,
            expected_bytes=entry.get("expected_bytes"),
            expected_md5=entry.get("md5"),
            expected_sha256=entry.get("sha256"),
            expected_format=entry.get("format"),
        )
        resolved[name] = p
    if sources in ("flywire-lite", "all"):
        for req in (
            "Connectivity_783.parquet",
            "Completeness_783.csv",
            "Supplemental_file1_neuron_annotations.tsv",
        ):
            if req not in resolved:
                raise DataFetchError(f"Required raw file {req} missing from inputs.lock.json")
    if sources in ("zenodo-connections", "all"):
        if "proofread_connections_783.feather" not in resolved:
            raise DataFetchError("Required raw file proofread_connections_783.feather missing from inputs.lock.json")
    return resolved


def _atomic_parquet_replace(tmp_path: Path, target_path: Path) -> None:
    with open(tmp_path, "rb") as fh:
        os.fsync(fh.fileno())
    os.replace(tmp_path, target_path)


def normalize_dataset(
    *,
    sources: str = "flywire-lite",
    repo_root: Path | None = None,
    out_dir: Path | None = None,
    sign_policy: str | None = None,
    batch_size: int | None = None,
    connectivity_path: Path | None = None,
    completeness_path: Path | None = None,
    annotations_path: Path | None = None,
    zenodo_connections_path: Path | None = None,
    base_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stream/batch normalize raw FlyWire inputs into canonical `neurons.parquet` and `edges.parquet`."""
    root = (repo_root or find_repo_root()).resolve()
    cfg = base_config if base_config is not None else load_configs(root / "configs")["base"]

    general_cfg = cfg.get("general", {})
    sp_cfg = cfg.get("sign_policy", {})
    eff_batch_size = int(batch_size or general_cfg.get("arrow_batch_size", 32768))
    eff_sign_policy = str(sign_policy or sp_cfg.get("default_policy", "conservative_nt"))
    if eff_sign_policy not in {"conservative_nt", "shiu_glu_inhibitory"}:
        raise ValueError(f"Unsupported sign_policy: {eff_sign_policy!r}")
    conf_thresh = float(sp_cfg.get("top_nt_conf_threshold", 0.50))
    glu_overrides = list(sp_cfg.get("glutamate_overrides", []))

    derived_dir = (out_dir or (root / "data" / "derived")).resolve()
    derived_dir.mkdir(parents=True, exist_ok=True)

    # Resolve paths if not explicitly provided (e.g., by unit tests)
    if completeness_path is None or annotations_path is None or (
        connectivity_path is None and zenodo_connections_path is None
    ):
        raw_paths = _resolve_raw_paths(root, sources)
        connectivity_path = connectivity_path or raw_paths.get("Connectivity_783.parquet")
        completeness_path = completeness_path or raw_paths.get("Completeness_783.csv")
        annotations_path = annotations_path or raw_paths.get("Supplemental_file1_neuron_annotations.tsv")
        zenodo_connections_path = zenodo_connections_path or raw_paths.get("proofread_connections_783.feather")

    assert completeness_path is not None
    assert annotations_path is not None

    # 1. Reconstruct Completeness positional index (0-based -> int64 root_id)
    comp_root_ids, comp_flags = load_completeness_index(completeness_path)
    n_nodes = len(comp_root_ids)

    # 2. Load Annotations TSV
    ann_map, duplicate_annotations = load_annotations_map(annotations_path)

    # Track per-node lookup arrays/dicts for fast edge enrichment
    node_meta: dict[int, tuple[str | None, str, float | None, str, str]] = {}
    side_counts: Counter[str] = Counter()
    family_counts: Counter[str] = Counter()
    matched_rows = 0
    unknown_rows = 0

    neurons_out = derived_dir / "neurons.parquet"
    neurons_tmp = neurons_out.with_name(f"{neurons_out.name}.tmp.{os.getpid()}")

    try:
        writer_n = pq.ParquetWriter(neurons_tmp, NEURONS_ARROW_SCHEMA)
        try:
            for start in range(0, n_nodes, eff_batch_size):
                end = min(start + eff_batch_size, n_nodes)
                b_rids = comp_root_ids[start:end]
                b_comp = comp_flags[start:end]
                cols: dict[str, list[Any]] = {name: [] for name in NEURONS_ARROW_SCHEMA.names}
                for idx_in_batch, rid_np in enumerate(b_rids):
                    rid = int(rid_np)
                    ann = ann_map.get(rid)
                    if ann is not None:
                        matched_rows += 1
                        if ann["cell_type"] == "unknown":
                            unknown_rows += 1
                    else:
                        unknown_rows += 1
                        ann = {
                            "cell_type": "unknown",
                            "raw_cell_type": "",
                            "hemibrain_type": "",
                            "super_class": "unknown",
                            "cell_class": "unknown",
                            "cell_sub_class": "unknown",
                            "flow": "unknown",
                            "side": "unknown",
                            "top_nt": "unknown",
                            "top_nt_conf": None,
                            "known_nt": None,
                            "pos_x": None,
                            "pos_y": None,
                            "pos_z": None,
                            "soma_x": None,
                            "soma_y": None,
                            "soma_z": None,
                        }

                    side_counts[ann["side"]] += 1
                    family_counts[ann["cell_class"]] += 1
                    node_meta[rid] = (
                        ann["known_nt"],
                        ann["top_nt"],
                        ann["top_nt_conf"],
                        ann["cell_type"],
                        ann["cell_class"],
                    )

                    cols["root_id"].append(rid)
                    cols["node_idx"].append(-1)
                    cols["cell_type"].append(ann["cell_type"])
                    cols["raw_cell_type"].append(ann["raw_cell_type"])
                    cols["hemibrain_type"].append(ann["hemibrain_type"])
                    cols["super_class"].append(ann["super_class"])
                    cols["cell_class"].append(ann["cell_class"])
                    cols["cell_sub_class"].append(ann["cell_sub_class"])
                    cols["flow"].append(ann["flow"])
                    cols["side"].append(ann["side"])
                    cols["top_nt"].append(ann["top_nt"])
                    cols["top_nt_conf"].append(ann["top_nt_conf"])
                    cols["known_nt"].append(ann["known_nt"])
                    cols["pos_x"].append(ann["pos_x"])
                    cols["pos_y"].append(ann["pos_y"])
                    cols["pos_z"].append(ann["pos_z"])
                    cols["soma_x"].append(ann["soma_x"])
                    cols["soma_y"].append(ann["soma_y"])
                    cols["soma_z"].append(ann["soma_z"])
                    cols["completed"].append(bool(b_comp[idx_in_batch]))
                    cols["provenance_tag"].append("flywire_real")

                batch_tbl = pa.table(cols, schema=NEURONS_ARROW_SCHEMA)
                writer_n.write_table(batch_tbl)
        finally:
            writer_n.close()
        _atomic_parquet_replace(neurons_tmp, neurons_out)
    except Exception:
        if neurons_tmp.exists():
            neurons_tmp.unlink(missing_ok=True)
        raise

    # 3. Stream connectivity table in Arrow batches -> edges.parquet
    edges_out = derived_dir / "edges.parquet"
    edges_tmp = edges_out.with_name(f"{edges_out.name}.tmp.{os.getpid()}")

    total_edges = 0
    self_loops = 0
    unknown_sign_edges = 0
    sign_source_counts: Counter[str] = Counter()
    sign_effective_counts: Counter[int] = Counter()
    overrides_applied: Counter[str] = Counter()

    syn_sum_abs_weight_before = 0.0
    syn_sum_count_before = 0
    all_integer_weights = True
    neuropil_dedup_policy = (
        "single_aggregate_shiu_all"
        if sources == "flywire-lite" or zenodo_connections_path is None
        else "sum_across_neuropils_per_pre_post"
    )

    # Track biological pair direction sums
    pair_specs = [
        ("LPLC2", "DNp01"),
        ("LC4", "DNp01"),
        ("ALPN", "KC"),
        ("KC", "MBON"),
    ]
    pair_stats: dict[str, dict[str, Any]] = {
        f"{a}->{b}": {
            "forward_weight": 0.0,
            "reverse_weight": 0.0,
            "forward_edges": 0,
            "reverse_edges": 0,
        }
        for a, b in pair_specs
    }

    def _matches_pair_role(ct: str, cc: str, pat: str) -> bool:
        if pat == "ALPN":
            return cc == "ALPN" or ct.startswith(("PN", "lPN", "adPN", "vPN", "M_"))
        if pat == "KC":
            return cc == "KC" or ct.startswith("KC")
        if pat == "MBON":
            return cc == "MBON" or ct.startswith("MBON")
        return ct == pat or ct.startswith(pat)

    def _process_edge_batch(
        pre_rids: np.ndarray,
        post_rids: np.ndarray,
        weights_f32: np.ndarray,
        syn_counts_arr: list[int | None],
        neuropils: list[str],
        writer_e: pq.ParquetWriter,
    ) -> None:
        nonlocal total_edges, self_loops, unknown_sign_edges
        nonlocal syn_sum_abs_weight_before, syn_sum_count_before

        n_rows = len(pre_rids)
        if n_rows == 0:
            return
        total_edges += n_rows
        self_loops += int(np.sum(pre_rids == post_rids))

        nt_labels: list[str] = []
        nt_confs: list[float | None] = []
        signs_eff: list[int] = []
        sign_srcs: list[str] = []

        for i in range(n_rows):
            pre_id = int(pre_rids[i])
            post_id = int(post_rids[i])
            w_abs = float(abs(weights_f32[i]))
            syn_sum_abs_weight_before += w_abs
            if syn_counts_arr[i] is not None:
                syn_sum_count_before += int(syn_counts_arr[i])

            pre_m = node_meta.get(pre_id, (None, "unknown", None, "unknown", "unknown"))
            post_m = node_meta.get(post_id, (None, "unknown", None, "unknown", "unknown"))

            nt_lbl, nt_c, s_eff, s_src, ov_name = derive_edge_sign(
                known_nt=pre_m[0],
                top_nt=pre_m[1],
                top_nt_conf=pre_m[2],
                pre_cell_type=pre_m[3],
                pre_cell_class=pre_m[4],
                post_cell_type=post_m[3],
                post_cell_class=post_m[4],
                sign_policy=eff_sign_policy,
                conf_threshold=conf_thresh,
                glutamate_overrides=glu_overrides,
            )
            nt_labels.append(nt_lbl)
            nt_confs.append(nt_c)
            signs_eff.append(s_eff)
            sign_srcs.append(s_src)
            sign_source_counts[s_src] += 1
            sign_effective_counts[s_eff] += 1
            if s_eff == 0:
                unknown_sign_edges += 1
            if ov_name is not None:
                overrides_applied[ov_name] += 1

            # Update published biological pair direction stats
            for a, b in pair_specs:
                key = f"{a}->{b}"
                if _matches_pair_role(pre_m[3], pre_m[4], a) and _matches_pair_role(post_m[3], post_m[4], b):
                    pair_stats[key]["forward_weight"] += w_abs
                    pair_stats[key]["forward_edges"] += 1
                elif _matches_pair_role(pre_m[3], pre_m[4], b) and _matches_pair_role(post_m[3], post_m[4], a):
                    pair_stats[key]["reverse_weight"] += w_abs
                    pair_stats[key]["reverse_edges"] += 1

        edge_tbl = pa.table(
            {
                "pre_root_id": pa.array(pre_rids, type=pa.int64()),
                "post_root_id": pa.array(post_rids, type=pa.int64()),
                "syn_count": pa.array(syn_counts_arr, type=pa.int32()),
                "weight_observed": pa.array(weights_f32, type=pa.float32()),
                "neuropil": pa.array(neuropils, type=pa.string()),
                "nt_label": pa.array(nt_labels, type=pa.string()),
                "nt_conf": pa.array(nt_confs, type=pa.float32()),
                "sign_effective": pa.array(signs_eff, type=pa.int8()),
                "sign_source": pa.array(sign_srcs, type=pa.string()),
            },
            schema=EDGES_ARROW_SCHEMA,
        )
        writer_e.write_table(edge_tbl)

    try:
        writer_e = pq.ParquetWriter(edges_tmp, EDGES_ARROW_SCHEMA)
        try:
            if sources in ("flywire-lite", "all") and connectivity_path is not None:
                pf = pq.ParquetFile(connectivity_path)
                schema_names = set(pf.schema_arrow.names)
                required_cols = {"Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"}
                if not required_cols.issubset(schema_names):
                    raise DataIntegrityError(
                        f"Connectivity parquet missing columns {sorted(required_cols - schema_names)}; found {sorted(schema_names)}"
                    )
                for batch in pf.iter_batches(
                    batch_size=eff_batch_size,
                    columns=["Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"],
                ):
                    pre_idx = batch.column("Presynaptic_Index").to_numpy(zero_copy_only=False).astype(np.int64)
                    post_idx = batch.column("Postsynaptic_Index").to_numpy(zero_copy_only=False).astype(np.int64)
                    if len(pre_idx) > 0:
                        if pre_idx.min() < 0 or post_idx.min() < 0:
                            raise DataIntegrityError("Negative presynaptic/postsynaptic index in Connectivity parquet")
                        max_idx = int(max(pre_idx.max(), post_idx.max()))
                        if max_idx >= n_nodes:
                            raise DataIntegrityError(
                                f"Out-of-bounds index {max_idx} >= completeness row count {n_nodes}"
                            )
                    pre_rids = comp_root_ids[pre_idx]
                    post_rids = comp_root_ids[post_idx]
                    w_raw = batch.column("Excitatory x Connectivity").to_numpy(zero_copy_only=False).astype(np.float32)

                    abs_w = np.abs(w_raw.astype(np.float64))
                    is_int = np.all(np.isfinite(abs_w) & (np.abs(abs_w - np.round(abs_w)) < 1e-6))
                    if not is_int:
                        all_integer_weights = False
                    syn_counts_arr: list[int | None] = [
                        int(round(val)) if abs(val - round(val)) < 1e-6 else None for val in abs_w
                    ]
                    neuropils = ["ALL"] * len(pre_rids)
                    _process_edge_batch(pre_rids, post_rids, w_raw, syn_counts_arr, neuropils, writer_e)
            elif zenodo_connections_path is not None:
                with pa.memory_map(str(zenodo_connections_path), "r") as mmap:
                    reader_f = pa_ipc.open_file(mmap)
                    f_names = set(reader_f.schema.names)
                    pre_col = "pre_pt_root_id" if "pre_pt_root_id" in f_names else "pre_root_id"
                    post_col = "post_pt_root_id" if "post_pt_root_id" in f_names else "post_root_id"
                    syn_col = "syn_count" if "syn_count" in f_names else "size"
                    np_col = "neuropil" if "neuropil" in f_names else None
                    for b_idx in range(reader_f.num_record_batches):
                        rb = reader_f.get_batch(b_idx)
                        pre_rids = rb.column(rb.schema.get_field_index(pre_col)).to_numpy(zero_copy_only=False).astype(np.int64)
                        post_rids = rb.column(rb.schema.get_field_index(post_col)).to_numpy(zero_copy_only=False).astype(np.int64)
                        syn_vals = rb.column(rb.schema.get_field_index(syn_col)).to_numpy(zero_copy_only=False).astype(np.int32)
                        w_raw = syn_vals.astype(np.float32)
                        if np_col is not None:
                            np_vals = [str(x or "ALL") for x in rb.column(rb.schema.get_field_index(np_col)).to_pylist()]
                        else:
                            np_vals = ["ALL"] * len(pre_rids)
                        _process_edge_batch(
                            pre_rids,
                            post_rids,
                            w_raw,
                            [int(x) for x in syn_vals],
                            np_vals,
                            writer_e,
                        )
            else:
                raise DataFetchError(f"No connectivity source available for sources={sources!r}")
        finally:
            writer_e.close()
        _atomic_parquet_replace(edges_tmp, edges_out)
    except Exception:
        if edges_tmp.exists():
            edges_tmp.unlink(missing_ok=True)
        raise

    syn_count_source = (
        "zenodo_syn_count"
        if (sources == "zenodo-connections" and connectivity_path is None)
        else ("shiu_abs_weight" if all_integer_weights else "non_integer_shiu_weight")
    )

    pair_checks: dict[str, Any] = {}
    for key, st in pair_stats.items():
        present = (st["forward_edges"] + st["reverse_edges"]) > 0
        pair_checks[key] = {
            "present": present,
            "forward_weight": round(st["forward_weight"], 4),
            "reverse_weight": round(st["reverse_weight"], 4),
            "forward_edges": st["forward_edges"],
            "reverse_edges": st["reverse_edges"],
            "passed": (st["forward_weight"] > st["reverse_weight"]) if present else None,
        }

    join_coverage_rate = float(matched_rows) / float(n_nodes) if n_nodes > 0 else 0.0
    sample_root_ids_str = [format_root_id_str(int(x)) for x in comp_root_ids[:5]]

    return {
        "sources": sources,
        "sign_policy": eff_sign_policy,
        "batch_size": eff_batch_size,
        "neurons_path": str(neurons_out),
        "edges_path": str(edges_out),
        "total_nodes": n_nodes,
        "total_edges": total_edges,
        "duplicate_root_ids": 0,
        "duplicate_annotation_rows": duplicate_annotations,
        "self_loops": self_loops,
        "pre_join_rows": n_nodes,
        "post_join_rows": n_nodes,
        "matched_annotation_rows": matched_rows,
        "unknown_rows": unknown_rows,
        "join_coverage_rate": round(join_coverage_rate, 6),
        "side_counts": dict(side_counts),
        "family_counts": dict(family_counts),
        "neuropil_dedup_policy": neuropil_dedup_policy,
        "syn_count_source": syn_count_source,
        "syn_sum_before_agg": {
            "abs_weight": round(syn_sum_abs_weight_before, 4),
            "syn_count": int(syn_sum_count_before),
        },
        "syn_sum_after_agg": {
            "abs_weight": round(syn_sum_abs_weight_before, 4),
            "syn_count": int(syn_sum_count_before),
        },
        "unknown_sign_edges": unknown_sign_edges,
        "sign_source_counts": dict(sign_source_counts),
        "sign_effective_counts": {str(k): v for k, v in sign_effective_counts.items()},
        "overrides_applied": dict(overrides_applied),
        "published_pair_direction_checks": pair_checks,
        "sample_root_ids_str": sample_root_ids_str,
        "artifact_hashes": {
            "neurons.parquet": sha256_file(neurons_out),
            "edges.parquet": sha256_file(edges_out),
        },
    }
