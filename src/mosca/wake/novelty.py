"""Mushroom Body (PN -> KC, APL, KC -> MBON) novelty & habituation policies and controls."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

import numpy as np
from scipy import sparse

import mosca.data.extract  # noqa: F401  # Ensure data package initializes before mosca.graphs
from mosca.artifacts import ControlChecks
from mosca.graphs.controls import ablate_edges, rewire_directed_stratified
from mosca.graphs.csr import CSRGraph, build_csr_from_edges
from mosca.graphs.schema import GraphBundle
from mosca.seeds import rng_from_seed


class NoveltyPolicy(Protocol):
    """Unified interface shared by MB policies and all controls (identical PN input)."""

    name: str
    provenance: str
    seed: str

    def reset_session(self) -> None: ...

    def step(self, pn_vec: np.ndarray) -> tuple[float, dict[str, Any]]: ...

    def confirm_novel_exposure(self) -> None: ...


def build_mb_csr(
    bundle: GraphBundle,
    *,
    mbon_target_patterns: Sequence[str] = ("MBON-a'3", "MBON09", "MBON17"),
) -> tuple[CSRGraph, dict[str, Any]]:
    """Convert an extracted MB GraphBundle to CSRGraph, resolving KC cholinergic output signs.

    In FlyWire v783 conservative_nt, Kenyon Cells co-express acetylcholine and sNPF,
    yielding `sign_effective == 0` (`unknown_modulatory`). We explicitly resolve
    `KC -> MBON / APL` cholinergic edges to `+1` (Barnstedt et al. 2016) and
    `APL -> KC` edges to `-1` (Lin et al. 2014), logging counts in the audit dict.
    """
    n_nodes = bundle.nodes.num_rows
    root_ids_py = [int(x) for x in bundle.nodes.column("root_id").to_pylist()]
    rid_to_idx = {rid: idx for idx, rid in enumerate(root_ids_py)}
    node_types = [str(x) for x in bundle.nodes.column("cell_type").to_pylist()]
    node_classes = [str(x) for x in bundle.nodes.column("cell_class").to_pylist()]
    node_sides = [str(x) for x in bundle.nodes.column("side").to_pylist()]
    node_roles = list(bundle.node_roles)

    pre_col = bundle.edges.column("pre_root_id").to_pylist()
    post_col = bundle.edges.column("post_root_id").to_pylist()
    w_col = bundle.edges.column("weight_observed").to_pylist()
    s_col = bundle.edges.column("sign_effective").to_pylist()
    nt_col = bundle.edges.column("nt_label").to_pylist()

    kc_cholinergic_resolved = 0
    apl_inh_resolved = 0
    edge_tuples: list[tuple[int, int, float, int]] = []
    pathway_counts: Counter[str] = Counter()

    for pre_rid, post_rid, w_obs, sign_eff, nt_lbl in zip(pre_col, post_col, w_col, s_col, nt_col):
        u = rid_to_idx.get(int(pre_rid))
        v = rid_to_idx.get(int(post_rid))
        if u is None or v is None or u == v:
            continue
        ur = node_roles[u]
        vr = node_roles[v]
        s = int(sign_eff)
        nt_str = str(nt_lbl or "").lower()

        if s == 0:
            if ur == "kc" and vr in {"mbon", "apl", "kc"} and ("acetylcholine" in nt_str or nt_str in {"", "unknown"}):
                s = 1
                kc_cholinergic_resolved += 1
            elif ur == "apl" and vr == "kc":
                s = -1
                apl_inh_resolved += 1

        if s == 0:
            continue

        edge_tuples.append((u, v, float(abs(w_obs)), s))
        pathway_counts[f"{ur}->{vr}"] += 1

    # Identify target MBON indices (prioritizing mbon_target_patterns)
    mbon_indices = [i for i, r in enumerate(node_roles) if r == "mbon"]
    target_mbons = [
        i
        for i in mbon_indices
        if any(pat.lower() in node_types[i].lower() for pat in mbon_target_patterns)
    ]
    if not target_mbons:
        target_mbons = list(mbon_indices)

    csr = build_csr_from_edges(
        name=bundle.name,
        n_nodes=n_nodes,
        edges=edge_tuples,
        root_ids=np.asarray(root_ids_py, dtype=np.int64),
        node_roles=node_roles,
        node_types=node_types,
        input_nodes=bundle.input_node_indices,
        output_nodes=target_mbons if target_mbons else bundle.output_node_indices,
        drop_zero_sign=True,
        deduplicate=True,
    )

    role_counts = Counter(node_roles)
    side_counts = Counter(node_sides)
    pn_classes = Counter(node_classes[i] for i, r in enumerate(node_roles) if r == "pn")
    kc_classes = Counter(node_classes[i] for i, r in enumerate(node_roles) if r == "kc")

    audit = {
        "subgraph_name": bundle.name,
        "provenance": bundle.provenance.get("provenance", "synthetic_surrogate"),
        "bundle_hash": bundle.bundle_hash(),
        "side_counts": dict(side_counts),
        "primary_side": bundle.metadata.get("primary_side", "right"),
        "role_counts": dict(role_counts),
        "pn_classes": dict(pn_classes),
        "kc_classes": dict(kc_classes),
        "mbon_total": len(mbon_indices),
        "mbon_target_patterns": list(mbon_target_patterns),
        "mbon_target_matched_count": len(target_mbons),
        "mbon_target_matched_types": sorted({node_types[i] for i in target_mbons}),
        "compartments_verified": bool(any("a'3" in node_types[i].lower() for i in target_mbons)),
        "pathway_counts": dict(pathway_counts),
        "kc_cholinergic_edges_resolved": kc_cholinergic_resolved,
        "apl_inh_edges_resolved": apl_inh_resolved,
        "sign_overrides": {
            "kc_cholinergic_output": {
                "count": kc_cholinergic_resolved,
                "citation": "Barnstedt et al. 2016, Neuron 89(6):1237-1247",
            },
            "apl_feedback_inhibition": {
                "count": apl_inh_resolved,
                "citation": "Lin et al. 2014, Nat Neurosci 17(4):559-568",
            },
        },
        "apl_biological_note": (
            "Top-k activity gating modulated by APL->KC edge weights is an engineering "
            "approximation; localized compartmental APL inhibition is not claimed."
        ),
    }
    return csr, audit


def build_random_sparse_mb_csr(
    orig_csr: CSRGraph,
    seed: int,
    *,
    name: str = "random_sparse_mb",
) -> CSRGraph:
    """Construct a matched-budget random sparse MB graph preserving role counts and edge budget."""
    rng = rng_from_seed(seed)
    pn_idx = [i for i, r in enumerate(orig_csr.node_roles) if r == "pn"]
    kc_idx = [i for i, r in enumerate(orig_csr.node_roles) if r == "kc"]
    apl_idx = [i for i, r in enumerate(orig_csr.node_roles) if r == "apl"]
    mbon_idx = [int(x) for x in orig_csr.output_nodes] or [
        i for i, r in enumerate(orig_csr.node_roles) if r == "mbon"
    ]

    orig_edges = orig_csr.edge_list()
    pn_kc_weights = [w for u, v, w, s in orig_edges if orig_csr.node_roles[u] == "pn" and orig_csr.node_roles[v] == "kc" and s > 0]
    kc_mbon_weights = [w for u, v, w, s in orig_edges if orig_csr.node_roles[u] == "kc" and orig_csr.node_roles[v] == "mbon" and s > 0]
    apl_kc_weights = [w for u, v, w, s in orig_edges if orig_csr.node_roles[u] == "apl" and orig_csr.node_roles[v] == "kc" and s < 0]

    edges: list[tuple[int, int, float, int]] = []
    # Match PN -> KC edge budget
    n_pn_kc = len(pn_kc_weights)
    if pn_idx and kc_idx and n_pn_kc > 0:
        fan_in = max(1, min(len(pn_idx), int(round(n_pn_kc / len(kc_idx)))))
        w_pool = np.asarray(pn_kc_weights, dtype=np.float64)
        ptr = 0
        for kc in kc_idx:
            chosen_pns = rng.choice(pn_idx, size=fan_in, replace=False)
            for pn in chosen_pns:
                w = float(w_pool[ptr % len(w_pool)])
                ptr += 1
                edges.append((int(pn), int(kc), w, 1))

    # Match APL -> KC inhibitory edges
    if apl_idx and kc_idx:
        w_apl = float(np.median(apl_kc_weights)) if apl_kc_weights else 10.0
        for kc in kc_idx:
            apl = int(apl_idx[0])
            edges.append((apl, int(kc), w_apl, -1))
            edges.append((int(kc), apl, 1.0, 1))

    # Match KC -> MBON edges
    if kc_idx and mbon_idx:
        w_pool_m = np.asarray(kc_mbon_weights, dtype=np.float64) if kc_mbon_weights else np.asarray([5.0])
        n_target = max(len(kc_idx), len(kc_mbon_weights))
        per_kc = max(1, min(len(mbon_idx), int(round(n_target / len(kc_idx)))))
        ptr = 0
        for kc in kc_idx:
            chosen_m = rng.choice(mbon_idx, size=per_kc, replace=False)
            for m in chosen_m:
                w = float(w_pool_m[ptr % len(w_pool_m)])
                ptr += 1
                edges.append((int(kc), int(m), w, 1))

    return build_csr_from_edges(
        name=name,
        n_nodes=orig_csr.n_nodes,
        edges=edges,
        root_ids=orig_csr.root_ids,
        node_roles=orig_csr.node_roles,
        node_types=orig_csr.node_types,
        input_nodes=orig_csr.input_nodes,
        output_nodes=orig_csr.output_nodes,
        drop_zero_sign=True,
        deduplicate=True,
    )


def rewire_mb_by_degree(
    orig_csr: CSRGraph,
    seed: int,
    *,
    control_name: str = "rewired_by_degree",
) -> tuple[CSRGraph, ControlChecks]:
    """Perform degree-, sign-, and layer-preserving double-edge-swap rewiring on MB CSR."""
    return rewire_directed_stratified(
        orig_csr,
        seed=seed,
        strata_labels=orig_csr.node_roles,
        stratify_by_sign=True,
        stratify_by_layer=True,
        swaps_per_edge=6.0,
        max_attempts_per_edge=30.0,
        control_name=control_name,
    )


def ablate_mb_apl(orig_csr: CSRGraph) -> tuple[CSRGraph, ControlChecks]:
    """Ablate APL inhibitory connections in the MB CSR."""
    return ablate_edges(
        orig_csr,
        ablate_src_roles={"apl"},
        control_name="no_apl",
    )


@dataclass
class MBNoveltyPolicy:
    """Mushroom Body `PN -> KC -> MBON-a'3` novelty & synaptic habituation gate.

    References:
      - Hattori et al. 2017, Cell 169(5):956-969 (MBON-a'3 novelty/familiarity suppression)
      - Amin et al. 2020 (KC-MBON plasticity & familiarity coding)
      - Lin et al. 2014, Nat Neurosci 17(4):559-568 (APL sparse coding inhibition)
    """

    csr: CSRGraph
    name: str = "mb_flywire"
    provenance: str = "flywire_real"
    seed: str = "0"
    active_fraction: float = 0.08
    gamma: float = 0.50
    rho: float = 0.01
    h_min: float = 0.10
    use_apl: bool = True
    use_habituation: bool = True

    def __post_init__(self) -> None:
        roles = self.csr.node_roles
        self.pn_indices = np.asarray([i for i, r in enumerate(roles) if r == "pn"], dtype=np.int64)
        self.kc_indices = np.asarray([i for i, r in enumerate(roles) if r == "kc"], dtype=np.int64)
        self.apl_indices = np.asarray([i for i, r in enumerate(roles) if r == "apl"], dtype=np.int64)
        out_set = set(int(x) for x in self.csr.output_nodes)
        self.mbon_indices = np.asarray(
            [i for i, r in enumerate(roles) if r == "mbon" and (not out_set or i in out_set)],
            dtype=np.int64,
        )
        if self.mbon_indices.size == 0:
            self.mbon_indices = np.asarray([i for i, r in enumerate(roles) if r == "mbon"], dtype=np.int64)

        self.n_pn = int(self.pn_indices.size)
        self.n_kc = int(self.kc_indices.size)
        self.n_mbon = int(self.mbon_indices.size)
        if self.n_pn == 0 or self.n_kc == 0 or self.n_mbon == 0:
            raise ValueError(
                f"MBNoveltyPolicy requires non-empty PN/KC/MBON layers, got PN={self.n_pn}, KC={self.n_kc}, MBON={self.n_mbon}"
            )

        pn_pos = {int(g): idx for idx, g in enumerate(self.pn_indices)}
        kc_pos = {int(g): idx for idx, g in enumerate(self.kc_indices)}
        mbon_pos = {int(g): idx for idx, g in enumerate(self.mbon_indices)}

        # Extract PN -> KC sparse matrix (n_pn, n_kc)
        pn_rows: list[int] = []
        pn_cols: list[int] = []
        pn_vals: list[float] = []

        # Extract KC -> MBON sparse matrix (n_kc, n_mbon)
        km_rows: list[int] = []
        km_cols: list[int] = []
        km_vals: list[float] = []

        # Extract APL -> KC inhibitory weights (n_kc,)
        apl_weights = np.zeros((self.n_kc,), dtype=np.float64)

        for u, v, w, s in self.csr.edge_list():
            if u in pn_pos and v in kc_pos and s > 0:
                pn_rows.append(pn_pos[u])
                pn_cols.append(kc_pos[v])
                pn_vals.append(float(w))
            elif u in kc_pos and v in mbon_pos and s > 0:
                km_rows.append(kc_pos[u])
                km_cols.append(mbon_pos[v])
                km_vals.append(float(w))
            elif roles[u] == "apl" and v in kc_pos and s < 0:
                apl_weights[kc_pos[v]] += float(w)

        w_pk = sparse.csr_matrix(
            (pn_vals, (pn_rows, pn_cols)),
            shape=(self.n_pn, self.n_kc),
            dtype=np.float64,
        )
        # Global normalization by median KC L2 norm so drives are O(1) while preserving weight heterogeneity
        col_norms = np.sqrt(np.asarray(w_pk.power(2).sum(axis=0)).ravel())
        nz_norms = col_norms[col_norms > 1e-8]
        scale_pk = float(np.median(nz_norms)) if nz_norms.size > 0 else 1.0
        self.w_pn_kc = (w_pk / max(scale_pk, 1e-8)).tocsc()

        w_km = sparse.csr_matrix(
            (km_vals, (km_rows, km_cols)),
            shape=(self.n_kc, self.n_mbon),
            dtype=np.float64,
        )
        km_sum = float(w_km.sum())
        self.w_kc_mbon = (w_km / max(km_sum / max(1, self.n_kc), 1e-8)).tocsr()

        if np.any(apl_weights > 0.0):
            med_apl = float(np.median(apl_weights[apl_weights > 0.0]))
            self.apl_gain = np.clip(apl_weights / max(med_apl, 1e-8), 0.5, 2.0)
        else:
            self.apl_gain = np.ones((self.n_kc,), dtype=np.float64)

        self.h = np.ones((self.n_kc,), dtype=np.float64)
        self._last_active_mask: np.ndarray | None = None
        self._last_active_fraction: float = 0.0

    def reset_session(self) -> None:
        self.h.fill(1.0)
        self._last_active_mask = None
        self._last_active_fraction = 0.0

    def step(self, pn_vec: np.ndarray) -> tuple[float, dict[str, Any]]:
        pn = np.asarray(pn_vec, dtype=np.float64).ravel()
        if pn.size != self.n_pn:
            raise ValueError(f"Expected PN vector length {self.n_pn}, got {pn.size}")

        kc_drive = np.asarray(pn @ self.w_pn_kc, dtype=np.float64).ravel()
        kc_drive = np.maximum(0.0, kc_drive)

        if float(np.max(kc_drive)) <= 1e-12:
            self._last_active_mask = np.zeros((self.n_kc,), dtype=bool)
            self._last_active_fraction = 0.0
            return 0.0, {"active_kcs": 0, "active_fraction": 0.0, "mean_h": float(np.mean(self.h))}

        if self.use_apl:
            k = max(1, min(self.n_kc, int(round(self.active_fraction * self.n_kc))))
            eff = kc_drive / self.apl_gain
            if k < self.n_kc:
                kth_val = float(np.partition(eff, self.n_kc - k)[self.n_kc - k])
                # Subtract APL feedback threshold scaled by each KC's APL gain
                theta = kth_val * 0.995 * self.apl_gain
                kc_act = np.maximum(0.0, kc_drive - theta)
            else:
                kc_act = kc_drive.copy()
        else:
            # No APL inhibition: fixed low resting threshold yields broad non-sparse KC activity
            pos = kc_drive[kc_drive > 0.0]
            low_thresh = 0.20 * float(np.mean(pos)) if pos.size > 0 else 0.0
            kc_act = np.maximum(0.0, kc_drive - low_thresh)

        active_mask = kc_act > 1e-12
        active_cnt = int(np.sum(active_mask))
        self._last_active_mask = active_mask
        self._last_active_fraction = float(active_cnt / max(1, self.n_kc))

        raw_mbon = np.asarray(kc_act @ self.w_kc_mbon, dtype=np.float64).ravel()
        hab_mbon = np.asarray((kc_act * self.h) @ self.w_kc_mbon, dtype=np.float64).ravel()
        denom = float(np.sum(raw_mbon))
        if denom > 1e-12:
            score = float(np.clip(np.sum(hab_mbon) / denom, 0.0, 1.0))
        else:
            score = 0.0

        # Slow recovery toward 1.0 on inactive KCs
        if self.use_habituation and self.rho > 0.0:
            inactive = ~active_mask
            self.h[inactive] = np.minimum(1.0, self.h[inactive] + self.rho * (1.0 - self.h[inactive]))

        return score, {
            "active_kcs": active_cnt,
            "active_fraction": self._last_active_fraction,
            "mean_h": float(np.mean(self.h)),
            "mbon_raw_sum": denom,
        }

    def confirm_novel_exposure(self) -> None:
        """Apply synaptic depression (gamma) to active KCs on confirmed novel exposure."""
        if not self.use_habituation or self._last_active_mask is None:
            return
        active = self._last_active_mask
        if np.any(active):
            self.h[active] = np.maximum(self.h_min, self.h[active] * (1.0 - self.gamma))


@dataclass
class CosineMemoryPolicy:
    """Bounded FIFO cosine-distance baseline receiving identical PN vectors."""

    fifo_size: int = 32
    name: str = "cosine_memory"
    provenance: str = "synthetic_surrogate"
    seed: str = "0"
    _memory: deque[np.ndarray] = field(init=False, repr=False)
    _last_vec: np.ndarray | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        self._memory = deque(maxlen=max(1, int(self.fifo_size)))
        self._last_vec = None

    def reset_session(self) -> None:
        self._memory.clear()
        self._last_vec = None

    def step(self, pn_vec: np.ndarray) -> tuple[float, dict[str, Any]]:
        v = np.asarray(pn_vec, dtype=np.float64).ravel()
        vn = float(np.linalg.norm(v))
        if vn > 1e-12:
            v = v / vn
        self._last_vec = v

        if not self._memory:
            return 1.0, {"fifo_len": 0, "max_cosine": 0.0}

        mat = np.vstack(list(self._memory))
        sims = mat @ v
        max_cos = float(np.clip(np.max(sims), -1.0, 1.0))
        score = float(np.clip(1.0 - max(0.0, max_cos), 0.0, 1.0))
        return score, {"fifo_len": len(self._memory), "max_cosine": max_cos}

    def confirm_novel_exposure(self) -> None:
        if self._last_vec is not None:
            self._memory.append(self._last_vec.copy())


@dataclass
class PeriodicPolicy:
    """Periodic cadence baseline firing every `period_frames` steps."""

    period_frames: int = 10
    name: str = "periodic"
    provenance: str = "synthetic_surrogate"
    seed: str = "0"
    _step_idx: int = field(init=False, default=0)

    def reset_session(self) -> None:
        self._step_idx = 0

    def step(self, pn_vec: np.ndarray) -> tuple[float, dict[str, Any]]:
        _ = pn_vec
        fire = (self._step_idx % max(1, int(self.period_frames))) == 0
        self._step_idx += 1
        return (1.0 if fire else 0.0), {"step_idx": self._step_idx - 1, "period": self.period_frames}

    def confirm_novel_exposure(self) -> None:
        pass


@dataclass
class AlwaysOnPolicy:
    """Upper-bound call-cost baseline requesting VLM on every frame."""

    name: str = "always_on"
    provenance: str = "synthetic_surrogate"
    seed: str = "0"

    def reset_session(self) -> None:
        pass

    def step(self, pn_vec: np.ndarray) -> tuple[float, dict[str, Any]]:
        _ = pn_vec
        return 1.0, {"always_on": True}

    def confirm_novel_exposure(self) -> None:
        pass
