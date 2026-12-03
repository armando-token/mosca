"""Central Complex (EPG, PEN_a/PEN_b, Delta7) ring-attractor orientation benchmark (W06)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

import mosca.data.extract  # noqa: F401
from mosca.graphs.csr import CSRGraph, build_csr_from_edges
from mosca.graphs.schema import GraphBundle, build_cx_fixture_graph
from mosca.seeds import derive_seed, rng_from_seed


def wrap_angle_rad(theta: np.ndarray | float) -> np.ndarray | float:
    """Wrap angle(s) in radians to `[-pi, pi)`."""
    return (np.asarray(theta) + math.pi) % (2.0 * math.pi) - math.pi


def circular_abs_error_deg(pred_rad: np.ndarray, true_rad: np.ndarray) -> np.ndarray:
    """Compute circular absolute angular error in degrees in `[0, 180]`."""
    diff = wrap_angle_rad(np.asarray(pred_rad, dtype=np.float64) - np.asarray(true_rad, dtype=np.float64))
    return np.abs(np.rad2deg(diff))


@dataclass
class CXTrajectory:
    traj_id: str
    family: str
    seed: str
    dt_s: float
    theta_true_rad: np.ndarray  # (T,)
    gyro_obs_rad_s: np.ndarray  # (T,)
    vis_obs_rad: np.ndarray  # (T,) NaN when occluded
    vis_visible: np.ndarray  # (T,) bool
    imu_dropout_mask: np.ndarray  # (T,) bool
    occlusion_start_idx: int
    occlusion_end_idx: int


CX_TRAJECTORY_FAMILIES: tuple[str, ...] = (
    "multi_turn_wrap",
    "occlusion_relocalize",
    "imu_dropout_drift",
    "high_bias_jitter",
)


def generate_cx_trajectories(
    n_trajectories: int,
    *,
    master_seed: int = 20261203,
    dt_s: float = 0.02,
    duration_s: float = 30.0,
) -> list[CXTrajectory]:
    """Generate deterministic 30s @ 50Hz CX trajectories with ±180° wraps, gyro bias/noise, IMU dropout, and visual occlusion."""
    n_steps = max(50, int(round(float(duration_s) / float(dt_s))))
    trajs: list[CXTrajectory] = []

    for idx in range(n_trajectories):
        fam = CX_TRAJECTORY_FAMILIES[idx % len(CX_TRAJECTORY_FAMILIES)]
        seed = derive_seed(master_seed, "wake_cx_compass", "eval", f"traj_{idx:03d}", fam)
        rng = rng_from_seed(seed)

        t_arr = np.arange(n_steps, dtype=np.float64) * dt_s
        # Multi-turn true angular velocity crossing ±180° several times
        freq1 = float(rng.uniform(0.18, 0.38))
        freq2 = float(rng.uniform(0.07, 0.16))
        amp1 = float(rng.uniform(1.6, 2.8))
        amp2 = float(rng.uniform(0.6, 1.3))
        if fam == "multi_turn_wrap":
            amp1 *= 1.35
        omega_true = amp1 * np.sin(2.0 * math.pi * freq1 * t_arr + float(rng.uniform(0.0, 2.0 * math.pi))) + amp2 * np.cos(
            2.0 * math.pi * freq2 * t_arr
        )
        # Constant turning bias in multi_turn_wrap to guarantee repeated ±180° wraps
        if fam == "multi_turn_wrap":
            omega_true = omega_true + float(rng.choice([-1.0, 1.0])) * 0.9

        theta0 = float(rng.uniform(-math.pi, math.pi))
        theta_true = np.zeros((n_steps,), dtype=np.float64)
        theta_true[0] = theta0
        for t in range(1, n_steps):
            theta_true[t] = float(wrap_angle_rad(theta_true[t - 1] + omega_true[t] * dt_s))

        # Gyroscope observation with bias and white noise
        bias_deg_s = float(rng.uniform(3.0, 7.0)) * float(rng.choice([-1.0, 1.0]))
        if fam == "high_bias_jitter":
            bias_deg_s *= 1.6
        noise_std_rad_s = math.radians(float(rng.uniform(4.0, 8.0)))
        gyro_obs = omega_true + math.radians(bias_deg_s) + rng.normal(0.0, noise_std_rad_s, size=n_steps)

        # Scheduled IMU dropout window
        imu_drop = np.zeros((n_steps,), dtype=bool)
        if fam in {"imu_dropout_drift", "high_bias_jitter"}:
            d0 = int(round(0.18 * n_steps))
            d1 = int(round(0.28 * n_steps))
            imu_drop[d0:d1] = True
            gyro_obs[d0:d1] = 0.0

        # Scheduled visual landmark occlusion window followed by relocalization
        occ0 = int(round(0.35 * n_steps))
        occ1 = int(round(0.60 * n_steps))
        if fam == "occlusion_relocalize":
            occ0 = int(round(0.30 * n_steps))
            occ1 = int(round(0.65 * n_steps))

        vis_visible = np.ones((n_steps,), dtype=bool)
        vis_visible[occ0:occ1] = False
        vis_noise_rad = math.radians(float(rng.uniform(1.5, 3.0)))
        vis_obs = np.where(
            vis_visible,
            wrap_angle_rad(theta_true + rng.normal(0.0, vis_noise_rad, size=n_steps)),
            np.nan,
        )

        trajs.append(
            CXTrajectory(
                traj_id=f"cx_traj_{idx:03d}_{fam}",
                family=fam,
                seed=str(seed),
                dt_s=float(dt_s),
                theta_true_rad=theta_true,
                gyro_obs_rad_s=gyro_obs,
                vis_obs_rad=vis_obs,
                vis_visible=vis_visible,
                imu_dropout_mask=imu_drop,
                occlusion_start_idx=occ0,
                occlusion_end_idx=occ1,
            )
        )
    return trajs


def _extract_cx_csr_with_d7_signs(bundle: GraphBundle) -> tuple[CSRGraph, dict[str, Any]]:
    """Build CSRGraph for CX bundle, resolving Delta7 glutamatergic inhibitory signs if unmarked."""
    n_nodes = bundle.nodes.num_rows
    root_ids = [int(x) for x in bundle.nodes.column("root_id").to_pylist()]
    rid_to_idx = {rid: i for i, rid in enumerate(root_ids)}
    node_types = [str(x) for x in bundle.nodes.column("cell_type").to_pylist()]
    node_roles = list(bundle.node_roles)

    pre_col = bundle.edges.column("pre_root_id").to_pylist()
    post_col = bundle.edges.column("post_root_id").to_pylist()
    w_col = bundle.edges.column("weight_observed").to_pylist()
    s_col = bundle.edges.column("sign_effective").to_pylist()

    d7_resolved = 0
    edges: list[tuple[int, int, float, int]] = []
    for u_r, v_r, w, s in zip(pre_col, post_col, w_col, s_col):
        u = rid_to_idx.get(int(u_r))
        v = rid_to_idx.get(int(v_r))
        if u is None or v is None or u == v:
            continue
        si = int(s)
        if si == 0:
            if node_roles[u] == "delta7":
                si = -1
                d7_resolved += 1
            elif node_roles[u] == "pen":
                si = 1
        if si == 0:
            continue
        edges.append((u, v, float(abs(w)), si))

    csr = build_csr_from_edges(
        name=bundle.name,
        n_nodes=n_nodes,
        edges=edges,
        root_ids=np.asarray(root_ids, dtype=np.int64),
        node_roles=node_roles,
        node_types=node_types,
        input_nodes=bundle.input_node_indices,
        output_nodes=bundle.output_node_indices,
        drop_zero_sign=True,
        deduplicate=True,
    )
    explicit_wedge = bool(bundle.metadata.get("explicit_wedge_mapping", bundle.name == "constructed_ring"))
    info = {
        "name": bundle.name,
        "provenance": bundle.provenance.get("provenance", "synthetic_surrogate"),
        "n_nodes": n_nodes,
        "n_edges": csr.n_edges,
        "explicit_wedge_mapping": explicit_wedge,
        "connectomic_claims_valid": bool(explicit_wedge and bundle.provenance.get("provenance") == "flywire_real"),
        "delta7_inhibitory_edges_resolved": d7_resolved,
    }
    return csr, info


@dataclass
class RingAttractorModel:
    """8-wedge EPG / PEN_a / PEN_b / Delta7 circular ring attractor."""

    name: str
    n_wedges: int = 8
    w_shift_cw: np.ndarray | None = None
    w_shift_ccw: np.ndarray | None = None
    w_d7_inh: np.ndarray | None = None
    connectomic_claims_valid: bool = False
    provenance: str = "synthetic_surrogate"

    @classmethod
    def from_cx_csr(cls, csr: CSRGraph, *, info: dict[str, Any], n_wedges: int = 8) -> "RingAttractorModel":
        """Map CX CSR neurons onto `n_wedges` wedges using explicit labels if present, else deterministic partition."""
        wedge_of_node = np.zeros((csr.n_nodes,), dtype=np.int64)
        explicit = bool(info.get("explicit_wedge_mapping", False))

        role_counters: dict[str, int] = {"epg": 0, "pen": 0, "delta7": 0}
        pen_sub: list[str] = ["pen_a"] * csr.n_nodes

        for idx in range(csr.n_nodes):
            ct = csr.node_types[idx]
            role = csr.node_roles[idx]
            if "PEN_b" in ct or "PENb" in ct:
                pen_sub[idx] = "pen_b"
            elif "PEN_a" in ct or "PENa" in ct:
                pen_sub[idx] = "pen_a"
            else:
                pen_sub[idx] = "pen_a" if (idx % 2 == 0) else "pen_b"

            assigned = None
            if explicit:
                for w in range(n_wedges):
                    if ct.endswith(f"_{w}"):
                        assigned = w
                        break
            if assigned is None:
                c = role_counters.get(role, 0)
                assigned = c % n_wedges
                role_counters[role] = c + 1
            wedge_of_node[idx] = assigned

        # Aggregate wedge-level effective coupling from CSR edges
        w_cw = np.zeros((n_wedges, n_wedges), dtype=np.float64)
        w_ccw = np.zeros((n_wedges, n_wedges), dtype=np.float64)
        w_inh = np.zeros((n_wedges, n_wedges), dtype=np.float64)

        for u, v, w, s in csr.edge_list():
            wu = int(wedge_of_node[u])
            wv = int(wedge_of_node[v])
            ru = csr.node_roles[u]
            rv = csr.node_roles[v]
            if ru == "pen" and rv == "epg" and s > 0:
                if pen_sub[u] == "pen_a":
                    w_cw[wu, wv] += float(w)
                else:
                    w_ccw[wu, wv] += float(w)
            elif ru == "delta7" and rv == "epg" and s < 0:
                w_inh[wu, wv] += float(w)

        # Normalize matrices; if a non-explicit FlyWire partition lacks directional asymmetry,
        # blend with canonical ±1 PEN shift template (explicitly marked approximate / non-connectomic).
        eye = np.eye(n_wedges, dtype=np.float64)
        canon_cw = np.roll(eye, shift=1, axis=1)
        canon_ccw = np.roll(eye, shift=-1, axis=1)
        canon_inh = (np.ones((n_wedges, n_wedges)) - eye) / max(1, n_wedges - 1)

        if float(np.sum(w_cw)) > 0.0 and explicit:
            w_cw = w_cw / max(float(np.mean(np.sum(w_cw, axis=1))), 1e-6)
        elif float(np.sum(w_cw)) > 0.0:
            w_cw = 0.25 * (w_cw / max(float(np.mean(np.sum(w_cw, axis=1))), 1e-6)) + 0.75 * canon_cw
        else:
            w_cw = canon_cw

        if float(np.sum(w_ccw)) > 0.0 and explicit:
            w_ccw = w_ccw / max(float(np.mean(np.sum(w_ccw, axis=1))), 1e-6)
        elif float(np.sum(w_ccw)) > 0.0:
            w_ccw = 0.25 * (w_ccw / max(float(np.mean(np.sum(w_ccw, axis=1))), 1e-6)) + 0.75 * canon_ccw
        else:
            w_ccw = canon_ccw

        if float(np.sum(w_inh)) > 0.0:
            w_inh = w_inh / max(float(np.mean(np.sum(w_inh, axis=1))), 1e-6)
        else:
            w_inh = canon_inh

        return cls(
            name=info["name"],
            n_wedges=n_wedges,
            w_shift_cw=w_cw,
            w_shift_ccw=w_ccw,
            w_d7_inh=w_inh,
            connectomic_claims_valid=bool(info.get("connectomic_claims_valid", False)),
            provenance=str(info.get("provenance", "synthetic_surrogate")),
        )

    def simulate_trajectory(self, traj: CXTrajectory) -> np.ndarray:
        """Run 8-wedge ring attractor over `traj`, returning predicted headings (T,) in radians."""
        T = len(traj.theta_true_rad)
        n = self.n_wedges
        d_theta = 2.0 * math.pi / float(n)
        wedge_angles = np.asarray([-math.pi + (w + 0.5) * d_theta for w in range(n)], dtype=np.float64)
        cos_w = np.cos(wedge_angles)
        sin_w = np.sin(wedge_angles)

        # Initialize bump at t=0 visual landmark (or true start if initially visible)
        init_ang = float(traj.vis_obs_rad[0]) if traj.vis_visible[0] else float(traj.theta_true_rad[0])
        epg = np.exp(3.0 * np.cos(wedge_angles - init_ang))
        epg /= np.sum(epg)

        assert self.w_shift_cw is not None and self.w_shift_ccw is not None and self.w_d7_inh is not None
        preds = np.zeros((T,), dtype=np.float64)
        preds[0] = float(math.atan2(float(np.sum(epg * sin_w)), float(np.sum(epg * cos_w))))

        # Smooth cosine attractor kernel preserves unimodal bump width without collapsing to 1 wedge
        cos_diff = np.cos(wedge_angles[:, None] - wedge_angles[None, :])
        rec_kernel = np.maximum(0.0, cos_diff)
        rec_kernel /= np.maximum(np.sum(rec_kernel, axis=1, keepdims=True), 1e-8)

        dt = traj.dt_s
        for t in range(1, T):
            omega = float(traj.gyro_obs_rad_s[t])
            # Angular step in wedge units (PEN_a shifts CW, PEN_b shifts CCW)
            step_wedges = (omega * dt) / d_theta
            if step_wedges >= 0.0:
                adv_drive = (epg @ self.w_shift_cw) * min(0.95, step_wedges)
            else:
                adv_drive = (epg @ self.w_shift_ccw) * min(0.95, -step_wedges)

            # Mild Delta7 lateral inhibition + recurrent cosine coupling keeps bump smooth & unimodal
            inh = (epg @ self.w_d7_inh) * 0.015
            epg_rot = np.maximum(
                0.0,
                epg * (1.0 - min(0.95, abs(step_wedges))) + adv_drive - inh + 0.02 * (epg @ rec_kernel),
            )

            # Visual landmark cue injection pulls bump onto landmark when visible
            if traj.vis_visible[t] and math.isfinite(float(traj.vis_obs_rad[t])):
                vis_ang = float(traj.vis_obs_rad[t])
                vis_bump = np.exp(3.0 * np.cos(wedge_angles - vis_ang))
                vis_bump /= np.sum(vis_bump)
                epg_next = 0.70 * epg_rot + 0.30 * vis_bump
            else:
                epg_next = epg_rot

            s = float(np.sum(epg_next))
            epg = epg_next / s if s > 1e-12 else np.full((n,), 1.0 / n)
            preds[t] = float(math.atan2(float(np.sum(epg * sin_w)), float(np.sum(epg * cos_w))))

        return preds


def run_raw_gyro_integrator(traj: CXTrajectory) -> np.ndarray:
    T = len(traj.theta_true_rad)
    preds = np.zeros((T,), dtype=np.float64)
    preds[0] = float(traj.vis_obs_rad[0]) if traj.vis_visible[0] else float(traj.theta_true_rad[0])
    for t in range(1, T):
        preds[t] = float(wrap_angle_rad(preds[t - 1] + traj.gyro_obs_rad_s[t] * traj.dt_s))
    return preds


def run_circular_complementary_filter(traj: CXTrajectory, *, alpha_vis: float = 0.25) -> np.ndarray:
    T = len(traj.theta_true_rad)
    preds = np.zeros((T,), dtype=np.float64)
    preds[0] = float(traj.vis_obs_rad[0]) if traj.vis_visible[0] else float(traj.theta_true_rad[0])
    for t in range(1, T):
        pred = float(wrap_angle_rad(preds[t - 1] + traj.gyro_obs_rad_s[t] * traj.dt_s))
        if traj.vis_visible[t] and math.isfinite(float(traj.vis_obs_rad[t])):
            err = float(wrap_angle_rad(float(traj.vis_obs_rad[t]) - pred))
            preds[t] = float(wrap_angle_rad(pred + alpha_vis * err))
        else:
            preds[t] = pred
    return preds


def _evaluate_predictions_on_trajectory(
    traj: CXTrajectory,
    pred_rad: np.ndarray,
    *,
    relocalize_thresh_deg: float = 10.0,
) -> dict[str, Any]:
    err_deg = circular_abs_error_deg(pred_rad, traj.theta_true_rad)
    mae_deg = float(np.mean(err_deg))
    p95_deg = float(np.percentile(err_deg, 95))

    occ_slice = err_deg[traj.occlusion_start_idx : traj.occlusion_end_idx]
    occ_drift_deg = float(np.max(occ_slice)) if occ_slice.size > 0 else 0.0

    post_occ = err_deg[traj.occlusion_end_idx :]
    reloc_time_s: float | None = None
    relocalized = False
    if post_occ.size >= 5:
        for k in range(post_occ.size - 4):
            if np.all(post_occ[k : k + 5] <= relocalize_thresh_deg):
                reloc_time_s = float(k * traj.dt_s)
                relocalized = True
                break
    if reloc_time_s is None:
        reloc_time_s = float(post_occ.size * traj.dt_s)

    return {
        "traj_id": traj.traj_id,
        "family": traj.family,
        "circular_mae_deg": round(mae_deg, 4),
        "angular_p95_deg": round(p95_deg, 4),
        "occlusion_drift_deg": round(occ_drift_deg, 4),
        "relocalization_time_s": round(reloc_time_s, 4),
        "relocalized": relocalized,
    }


def run_compass_benchmark(
    *,
    cx_bundle: GraphBundle | None = None,
    n_trajectories: int = 36,
    master_seed: int = 20261203,
    dt_s: float = 0.02,
    duration_s: float = 30.0,
    n_wedges: int = 8,
    relocalize_thresh_deg: float = 10.0,
    mae_threshold_deg: float = 10.0,
    reloc_threshold_s: float = 2.0,
) -> dict[str, Any]:
    """Run full W06 CX orientation benchmark comparing ring attractors vs raw_gyro and complementary filter."""
    constructed_bundle = build_cx_fixture_graph(seed=master_seed, n_wedges=n_wedges)
    constructed_csr, constructed_info = _extract_cx_csr_with_d7_signs(constructed_bundle)
    constructed_ring = RingAttractorModel.from_cx_csr(
        constructed_csr, info=constructed_info, n_wedges=n_wedges
    )

    models_meta: dict[str, Any] = {
        "constructed_ring": constructed_info,
    }
    estimators: list[tuple[str, Any]] = [
        ("raw_gyro", run_raw_gyro_integrator),
        ("circular_complementary_filter", run_circular_complementary_filter),
        ("ring_attractor_constructed", constructed_ring.simulate_trajectory),
    ]

    if cx_bundle is not None and cx_bundle.name != "constructed_ring":
        flywire_csr, flywire_info = _extract_cx_csr_with_d7_signs(cx_bundle)
        flywire_ring = RingAttractorModel.from_cx_csr(
            flywire_csr, info=flywire_info, n_wedges=n_wedges
        )
        models_meta["flywire_cx"] = flywire_info
        estimators.append(("ring_attractor_flywire", flywire_ring.simulate_trajectory))

    trajs = generate_cx_trajectories(
        n_trajectories=n_trajectories,
        master_seed=master_seed,
        dt_s=dt_s,
        duration_s=duration_s,
    )

    per_policy: dict[str, Any] = {}
    for est_name, est_fn in estimators:
        rows = [
            _evaluate_predictions_on_trajectory(
                tr, est_fn(tr), relocalize_thresh_deg=relocalize_thresh_deg
            )
            for tr in trajs
        ]
        by_fam: dict[str, dict[str, float]] = {}
        for fam in sorted({r["family"] for r in rows}):
            sub = [r for r in rows if r["family"] == fam]
            by_fam[fam] = {
                "n": len(sub),
                "circular_mae_deg": round(float(np.mean([r["circular_mae_deg"] for r in sub])), 4),
                "angular_p95_deg": round(float(np.mean([r["angular_p95_deg"] for r in sub])), 4),
                "occlusion_drift_deg": round(float(np.mean([r["occlusion_drift_deg"] for r in sub])), 4),
                "relocalization_time_s": round(float(np.mean([r["relocalization_time_s"] for r in sub])), 4),
                "relocalization_rate": round(float(np.mean([1.0 if r["relocalized"] else 0.0 for r in sub])), 4),
            }

        mean_mae = float(np.mean([r["circular_mae_deg"] for r in rows]))
        mean_p95 = float(np.mean([r["angular_p95_deg"] for r in rows]))
        mean_occ = float(np.mean([r["occlusion_drift_deg"] for r in rows]))
        mean_reloc = float(np.mean([r["relocalization_time_s"] for r in rows]))
        reloc_rate = float(np.mean([1.0 if r["relocalized"] else 0.0 for r in rows]))

        per_policy[est_name] = {
            "n_trajectories": len(rows),
            "circular_mae_deg": round(mean_mae, 4),
            "angular_p95_deg": round(mean_p95, 4),
            "occlusion_drift_deg": round(mean_occ, 4),
            "relocalization_time_s": round(mean_reloc, 4),
            "relocalization_rate": round(reloc_rate, 4),
            "passes_w06": bool(mean_mae <= mae_threshold_deg and mean_reloc <= reloc_threshold_s),
            "by_family": by_fam,
        }

    fly_meta = models_meta.get("flywire_cx", {})
    connectomic_valid = bool(fly_meta.get("connectomic_claims_valid", False))
    ring_ok = bool(per_policy["ring_attractor_constructed"]["passes_w06"])

    return {
        "n_trajectories": len(trajs),
        "dt_s": dt_s,
        "duration_s": duration_s,
        "n_wedges": n_wedges,
        "relocalize_thresh_deg": relocalize_thresh_deg,
        "thresholds": {
            "w06_circular_mae_max_deg": mae_threshold_deg,
            "w06_relocalization_max_s": reloc_threshold_s,
        },
        "models_metadata": models_meta,
        "connectomic_claims_valid": connectomic_valid,
        "wedge_mapping_note": (
            "Explicit wedge mapping verified"
            if connectomic_valid
            else "Wedge mapping is approximate/synthetic; connectomic claims for W06 are explicitly unmarked."
        ),
        "policies": per_policy,
        "w06_verdict": "passes" if ring_ok else "fails",
    }
