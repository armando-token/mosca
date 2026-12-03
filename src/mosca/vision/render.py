"""Deterministic Level A (analytical flow) and Level B (streaming 96x96 clips) generators."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Iterator

import numpy as np

from mosca.artifacts import CaseRecord, LabelRecord
from mosca.seeds import derive_seed, format_seed_fields, rng_from_seed

LEVEL_A_POSITIVE_FAMILIES: tuple[str, ...] = (
    "looming",
    "speed_matched_looming",
    "eccentric_looming",
    "occluded_looming",
    "jitter_flicker_looming",
)

LEVEL_A_NEGATIVE_FAMILIES: tuple[str, ...] = (
    "receding_contraction",
    "translation",
    "rotation",
    "static_noise",
    "speed_matched_translation",
)

LEVEL_A_FAMILIES: tuple[str, ...] = LEVEL_A_POSITIVE_FAMILIES + LEVEL_A_NEGATIVE_FAMILIES

LEVEL_B_POSITIVE_FAMILIES: tuple[str, ...] = (
    "looming",
    "camera_pan_looming",
    "clutter_occluded_looming",
)

LEVEL_B_NEGATIVE_FAMILIES: tuple[str, ...] = (
    "receding",
    "translating_distractor",
    "rotating_windmill",
    "lighting_flicker",
    "sensor_noise_block",
)

LEVEL_B_FAMILIES: tuple[str, ...] = LEVEL_B_POSITIVE_FAMILIES + LEVEL_B_NEGATIVE_FAMILIES


def _seed_int(case_spec: dict[str, Any] | CaseRecord) -> int:
    if isinstance(case_spec, CaseRecord):
        raw = case_spec.seed
    else:
        raw = case_spec.get("seed", 0)
    return int(raw, 10) if isinstance(raw, str) else int(raw)


def _extract_meta(case_spec: dict[str, Any] | CaseRecord) -> tuple[str, int, dict[str, Any]]:
    if isinstance(case_spec, CaseRecord):
        return case_spec.family, _seed_int(case_spec), dict(case_spec.metadata or {})
    family = str(case_spec["family"])
    meta = dict(case_spec.get("metadata") or {})
    for k, v in case_spec.items():
        if k not in {"case_id", "session_id", "split", "family", "template_id", "seed", "asset_hash", "metadata"}:
            meta.setdefault(k, v)
    return family, _seed_int(case_spec), meta


def is_looming_family(family: str) -> bool:
    return family in LEVEL_A_POSITIVE_FAMILIES or family in LEVEL_B_POSITIVE_FAMILIES


# ---------------------------------------------------------------------------
# Level A: Analytical Flow Fields (T, H, W, 2)
# ---------------------------------------------------------------------------


def generate_analytical_flow(
    case_spec: dict[str, Any] | CaseRecord,
    *,
    t_steps: int | None = None,
    height: int | None = None,
    width: int | None = None,
) -> np.ndarray:
    """Generate deterministic analytical optical flow tensor `(T, H, W, 2)` float32."""
    family, seed, meta = _extract_meta(case_spec)
    if family not in LEVEL_A_FAMILIES:
        raise ValueError(f"Unknown Level A family: {family!r}")

    T = int(t_steps if t_steps is not None else meta.get("t_steps", 20))
    H = int(height if height is not None else meta.get("height", 32))
    W = int(width if width is not None else meta.get("width", 32))
    rng = rng_from_seed(seed)

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cx_base = float(meta.get("cx", (W - 1) * 0.5 + float(rng.uniform(-1.5, 1.5))))
    cy_base = float(meta.get("cy", (H - 1) * 0.5 + float(rng.uniform(-1.5, 1.5))))
    if family == "eccentric_looming":
        angle = float(meta.get("ecc_angle", rng.uniform(0.0, 2.0 * math.pi)))
        ecc_r = float(meta.get("ecc_radius", min(H, W) * 0.22))
        cx_base = (W - 1) * 0.5 + ecc_r * math.cos(angle)
        cy_base = (H - 1) * 0.5 + ecc_r * math.sin(angle)

    dx = xx - cx_base
    dy = yy - cy_base
    dist = np.sqrt(dx * dx + dy * dy)
    safe_dist = np.maximum(dist, 1e-4)
    r_hat_x = dx / safe_dist
    r_hat_y = dy / safe_dist
    # Tangential unit vector (-ry, rx)
    t_hat_x = -r_hat_y
    t_hat_y = r_hat_x

    max_dim = float(max(H, W))
    base_speed = float(meta.get("speed", rng.uniform(1.4, 2.6)))
    onset_t = int(meta.get("onset_step", max(1, T // 5)))
    flow = np.zeros((T, H, W, 2), dtype=np.float32)

    if family in {"speed_matched_looming", "speed_matched_translation"}:
        # Identical per-pixel speed field across time & space; only vector orientation differs.
        sm_cx = (W - 1) * 0.5
        sm_cy = (H - 1) * 0.5
        sm_dx = xx - sm_cx
        sm_dy = yy - sm_cy
        sm_dist = np.sqrt(sm_dx * sm_dx + sm_dy * sm_dy)
        sm_safe = np.maximum(sm_dist, 1e-4)
        sm_rx = sm_dx / sm_safe
        sm_ry = sm_dy / sm_safe
        trans_theta = float(meta.get("trans_angle", rng.uniform(0.0, 2.0 * math.pi)))
        ux, uy = math.cos(trans_theta), math.sin(trans_theta)

        for t in range(T):
            tau = max(0.0, (t - onset_t + 1) / max(1.0, float(T - onset_t)))
            ring_r = (0.15 + 0.35 * tau) * max_dim
            sigma_r = max(2.5, 0.16 * max_dim)
            mag = (base_speed * (0.5 + 0.8 * tau)) * np.exp(
                -0.5 * ((sm_dist - ring_r) / sigma_r) ** 2
            )
            mag = np.where(sm_dist < 0.75, 0.0, mag).astype(np.float32)
            if family == "speed_matched_looming":
                flow[t, :, :, 0] = mag * sm_rx
                flow[t, :, :, 1] = mag * sm_ry
            else:
                flow[t, :, :, 0] = mag * ux
                flow[t, :, :, 1] = mag * uy
        return flow

    if family in {"looming", "eccentric_looming", "occluded_looming", "jitter_flicker_looming"}:
        occ_axis = str(meta.get("occ_axis", "x" if rng.random() < 0.5 else "y"))
        occ_start = int(meta.get("occ_start", rng.integers(W // 5, W // 2)))
        occ_width = int(meta.get("occ_width", max(4, W // 4)))
        trans_theta = float(meta.get("trans_angle", rng.uniform(0.0, 2.0 * math.pi)))
        for t in range(T):
            if t < onset_t:
                # Mild ambient drift before looming onset
                noise_t = rng.normal(0.0, 0.08, size=(H, W, 2)).astype(np.float32)
                flow[t] = noise_t
                continue
            tau = (t - onset_t + 1) / max(1.0, float(T - onset_t))
            ring_r = (0.12 + 0.38 * tau) * max_dim
            sigma_r = max(2.5, 0.20 * max_dim)
            if family == "jitter_flicker_looming":
                jx = float(rng.uniform(-1.5, 1.5))
                jy = float(rng.uniform(-1.5, 1.5))
                flicker = float(rng.uniform(0.65, 1.35))
                jdx = xx - (cx_base + jx)
                jdy = yy - (cy_base + jy)
                jdist = np.sqrt(jdx * jdx + jdy * jdy)
                jsafe = np.maximum(jdist, 1e-4)
                rx_t, ry_t = jdx / jsafe, jdy / jsafe
                mag = flicker * base_speed * (0.5 + tau) * np.exp(-0.5 * ((jdist - ring_r) / sigma_r) ** 2)
                mag = np.where(jdist < 0.75, 0.0, mag)
                fx = mag * rx_t + 0.15 * math.cos(trans_theta)
                fy = mag * ry_t + 0.15 * math.sin(trans_theta)
            else:
                mag = base_speed * (0.5 + tau) * np.exp(-0.5 * ((dist - ring_r) / sigma_r) ** 2)
                mag = np.where(dist < 0.75, 0.0, mag)
                fx = mag * r_hat_x
                fy = mag * r_hat_y

            if family == "occluded_looming":
                if occ_axis == "x":
                    mask = (xx >= occ_start) & (xx < occ_start + occ_width)
                else:
                    mask = (yy >= occ_start) & (yy < occ_start + occ_width)
                fx = np.where(mask, 0.0, fx)
                fy = np.where(mask, 0.0, fy)

            flow[t, :, :, 0] = fx + rng.normal(0.0, 0.05, size=(H, W)).astype(np.float32)
            flow[t, :, :, 1] = fy + rng.normal(0.0, 0.05, size=(H, W)).astype(np.float32)
        return flow

    if family == "receding_contraction":
        for t in range(T):
            tau = t / max(1.0, float(T - 1))
            ring_r = (0.45 - 0.30 * tau) * max_dim
            sigma_r = max(2.5, 0.20 * max_dim)
            mag = base_speed * (1.2 - 0.5 * tau) * np.exp(-0.5 * ((dist - ring_r) / sigma_r) ** 2)
            mag = np.where(dist < 0.75, 0.0, mag)
            flow[t, :, :, 0] = -mag * r_hat_x + rng.normal(0.0, 0.05, size=(H, W)).astype(np.float32)
            flow[t, :, :, 1] = -mag * r_hat_y + rng.normal(0.0, 0.05, size=(H, W)).astype(np.float32)
        return flow

    if family == "translation":
        theta = float(meta.get("trans_angle", rng.uniform(0.0, 2.0 * math.pi)))
        ux, uy = math.cos(theta), math.sin(theta)
        for t in range(T):
            tau = t / max(1.0, float(T - 1))
            mag = base_speed * (0.7 + 0.5 * tau)
            flow[t, :, :, 0] = mag * ux + rng.normal(0.0, 0.06, size=(H, W)).astype(np.float32)
            flow[t, :, :, 1] = mag * uy + rng.normal(0.0, 0.06, size=(H, W)).astype(np.float32)
        return flow

    if family == "rotation":
        sign_rot = float(meta.get("rot_sign", 1.0 if rng.random() < 0.5 else -1.0))
        for t in range(T):
            mag = sign_rot * base_speed * np.minimum(1.2, dist / (0.35 * max_dim))
            flow[t, :, :, 0] = mag * t_hat_x + rng.normal(0.0, 0.05, size=(H, W)).astype(np.float32)
            flow[t, :, :, 1] = mag * t_hat_y + rng.normal(0.0, 0.05, size=(H, W)).astype(np.float32)
        return flow

    # static_noise
    noise_std = float(meta.get("noise_std", rng.uniform(0.35, 0.85)))
    flow = rng.normal(0.0, noise_std, size=(T, H, W, 2)).astype(np.float32)
    return flow


# ---------------------------------------------------------------------------
# Level B: Streaming 96x96 uint8 Grayscale Clips
# ---------------------------------------------------------------------------


def _make_background_texture(H: int, W: int, rng: np.random.Generator, contrast: float = 10.0) -> np.ndarray:
    """Create a smooth low-contrast textured background (2D float32)."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    phase1 = float(rng.uniform(0.0, 2.0 * math.pi))
    phase2 = float(rng.uniform(0.0, 2.0 * math.pi))
    freq1 = float(rng.uniform(0.18, 0.30))
    freq2 = float(rng.uniform(0.16, 0.28))
    tex = np.sin(xx * freq1 + phase1) * np.cos(yy * freq2 + phase2)
    # Add fine static grain so optical flow tracks background motion cleanly
    grain = rng.normal(0.0, 0.45, size=(H, W)).astype(np.float32)
    return 182.0 + contrast * (0.7 * tex + grain)


def _object_texture(dx: np.ndarray, dy: np.ndarray, dist: np.ndarray, phase: float) -> np.ndarray:
    """High-contrast radial/angular texture inside moving discs so Farneback tracks expansion."""
    ang = np.arctan2(dy, dx)
    rings = np.sin(dist * 0.55 + phase)
    spokes = np.cos(ang * 4.0 + phase * 0.5)
    return 58.0 + 36.0 * (0.65 * rings + 0.35 * spokes)


def _draw_textured_disc(
    canvas: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    phase: float,
    *,
    polygon_sides: int = 0,
    rot_angle: float = 0.0,
) -> None:
    dx = xx - cx
    dy = yy - cy
    dist = np.sqrt(dx * dx + dy * dy)
    if polygon_sides >= 3:
        ang = np.arctan2(dy, dx) - rot_angle
        sector = 2.0 * math.pi / float(polygon_sides)
        local_ang = np.mod(ang, sector) - 0.5 * sector
        eff_r = radius * math.cos(0.5 * sector) / np.maximum(np.cos(local_ang), 0.25)
    else:
        eff_r = np.full_like(dist, radius)
    # Smooth 1.5-px anti-aliased boundary
    alpha = np.clip(0.5 + (eff_r - dist) / 1.5, 0.0, 1.0).astype(np.float32)
    tex = _object_texture(dx, dy, dist, phase)
    canvas[:] = (1.0 - alpha) * canvas + alpha * tex


def iter_clip_frames(
    case_spec: dict[str, Any] | CaseRecord,
    *,
    t_steps: int | None = None,
    height: int | None = None,
    width: int | None = None,
) -> Iterator[np.ndarray]:
    """Stream deterministic `(H, W)` uint8 grayscale frames one at a time (never buffers full dataset)."""
    family, seed, meta = _extract_meta(case_spec)
    if family not in LEVEL_B_FAMILIES:
        raise ValueError(f"Unknown Level B family: {family!r}")

    T = int(t_steps if t_steps is not None else meta.get("t_steps", 30))
    H = int(height if height is not None else meta.get("height", 96))
    W = int(width if width is not None else meta.get("width", 96))
    rng = rng_from_seed(seed)

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    bg_contrast = float(meta.get("bg_contrast", rng.uniform(7.0, 12.0)))
    bg_base = _make_background_texture(H, W, rng, contrast=bg_contrast)
    tex_phase = float(rng.uniform(0.0, 2.0 * math.pi))
    poly_sides = int(meta.get("polygon_sides", 0 if rng.random() < 0.6 else int(rng.choice([5, 6, 8]))))
    poly_rot = float(rng.uniform(0.0, 2.0 * math.pi))

    cx0 = float(meta.get("cx", W * 0.5 + float(rng.uniform(-7.0, 7.0))))
    cy0 = float(meta.get("cy", H * 0.5 + float(rng.uniform(-7.0, 7.0))))

    if family in {"looming", "camera_pan_looming", "clutter_occluded_looming"}:
        r_start = float(meta.get("r_start", rng.uniform(6.0, 9.5)))
        r_end = float(meta.get("r_end", rng.uniform(32.0, 41.0)))
        pan_vx = float(meta.get("pan_vx", rng.uniform(-1.4, 1.4))) if family == "camera_pan_looming" else 0.0
        pan_vy = float(meta.get("pan_vy", rng.uniform(-1.0, 1.0))) if family == "camera_pan_looming" else 0.0
        if family == "camera_pan_looming" and abs(pan_vx) + abs(pan_vy) < 0.8:
            pan_vx = 1.2 if pan_vx >= 0 else -1.2

        # Clutter distractors + occluder bar for clutter_occluded_looming
        n_clutter = 2 if family == "clutter_occluded_looming" else 0
        clutter_specs = [
            (
                float(rng.uniform(12.0, W - 12.0)),
                float(rng.uniform(12.0, H - 12.0)),
                float(rng.uniform(-0.8, 0.8)),
                float(rng.uniform(-0.8, 0.8)),
                float(rng.uniform(5.0, 7.5)),
            )
            for _ in range(n_clutter)
        ]
        occ_x0 = int(rng.integers(14, W - 26))
        occ_w = int(rng.integers(10, 16))

        for t in range(T):
            tau = t / max(1.0, float(T - 1))
            if family == "camera_pan_looming":
                sx = int(round(pan_vx * t))
                sy = int(round(pan_vy * t))
                frame = np.roll(bg_base, shift=(sy, sx), axis=(0, 1)).copy()
                # Camera pan shifts stationary background and mildly shifts apparent target center
                cur_cx = cx0 + 0.35 * pan_vx * t
                cur_cy = cy0 + 0.35 * pan_vy * t
            else:
                frame = bg_base.copy()
                cur_cx, cur_cy = cx0, cy0

            # Accelerating radial expansion mimicking constant approach velocity (TTC)
            r_t = r_start + (r_end - r_start) * (0.35 * tau + 0.65 * (tau ** 1.4))
            _draw_textured_disc(
                frame, xx, yy, cur_cx, cur_cy, r_t, tex_phase, polygon_sides=poly_sides, rot_angle=poly_rot
            )

            for clx, cly, cvx, cvy, clr in clutter_specs:
                _draw_textured_disc(
                    frame, xx, yy, clx + cvx * t, cly + cvy * t, clr, tex_phase + 1.1, polygon_sides=0
                )
            if family == "clutter_occluded_looming":
                frame[:, occ_x0 : occ_x0 + occ_w] = 138.0 + 3.0 * np.sin(yy[:, occ_x0 : occ_x0 + occ_w] * 0.25)

            frame += rng.normal(0.0, 1.5, size=(H, W)).astype(np.float32)
            yield np.clip(frame, 0, 255).astype(np.uint8)
        return

    if family == "receding":
        r_start = float(meta.get("r_start", rng.uniform(33.0, 41.0)))
        r_end = float(meta.get("r_end", rng.uniform(6.0, 9.5)))
        for t in range(T):
            tau = t / max(1.0, float(T - 1))
            frame = bg_base.copy()
            r_t = r_start - (r_start - r_end) * tau
            _draw_textured_disc(
                frame, xx, yy, cx0, cy0, r_t, tex_phase, polygon_sides=poly_sides, rot_angle=poly_rot
            )
            frame += rng.normal(0.0, 1.5, size=(H, W)).astype(np.float32)
            yield np.clip(frame, 0, 255).astype(np.uint8)
        return

    if family == "translating_distractor":
        theta = float(meta.get("trans_angle", rng.uniform(0.0, 2.0 * math.pi)))
        speed = float(meta.get("speed", rng.uniform(1.8, 2.8)))
        radius = float(meta.get("radius", rng.uniform(15.0, 21.0)))
        # Start offset behind center so it traverses cleanly across the frame
        start_x = (W * 0.5) - 0.45 * T * speed * math.cos(theta)
        start_y = (H * 0.5) - 0.45 * T * speed * math.sin(theta)
        for t in range(T):
            frame = bg_base.copy()
            cur_x = start_x + speed * t * math.cos(theta)
            cur_y = start_y + speed * t * math.sin(theta)
            _draw_textured_disc(
                frame, xx, yy, cur_x, cur_y, radius, tex_phase, polygon_sides=poly_sides, rot_angle=poly_rot
            )
            frame += rng.normal(0.0, 1.5, size=(H, W)).astype(np.float32)
            yield np.clip(frame, 0, 255).astype(np.uint8)
        return

    if family == "rotating_windmill":
        n_blades = int(meta.get("n_blades", rng.choice([4, 5, 6])))
        omega = float(meta.get("omega_rad", rng.uniform(0.11, 0.17) * (1.0 if rng.random() < 0.5 else -1.0)))
        outer_r = float(meta.get("outer_r", rng.uniform(30.0, 38.0)))
        dx = xx - cx0
        dy = yy - cy0
        dist = np.sqrt(dx * dx + dy * dy)
        ang0 = np.arctan2(dy, dx)
        for t in range(T):
            frame = bg_base.copy()
            blades = np.sin(n_blades * (ang0 - omega * t))
            in_wheel = (dist <= outer_r) & (dist >= 3.0) & (blades > 0.15)
            tex = 62.0 + 38.0 * np.sin(dist * 0.4 + tex_phase) * np.cos((ang0 - omega * t) * n_blades)
            frame = np.where(in_wheel, tex, frame)
            frame += rng.normal(0.0, 1.5, size=(H, W)).astype(np.float32)
            yield np.clip(frame, 0, 255).astype(np.uint8)
        return

    if family == "lighting_flicker":
        # Static textured scene with strong global illumination ramp/flicker
        static_scene = bg_base.copy()
        static_r = float(meta.get("radius", rng.uniform(16.0, 24.0)))
        _draw_textured_disc(static_scene, xx, yy, cx0, cy0, static_r, tex_phase, polygon_sides=poly_sides)
        flicker_freq = float(meta.get("flicker_freq", rng.uniform(0.35, 0.75)))
        for t in range(T):
            gain = 0.72 + 0.32 * math.sin(2.0 * math.pi * flicker_freq * t / max(1, T) * 3.0)
            offset = float(rng.uniform(-18.0, 18.0))
            frame = static_scene * gain + offset + rng.normal(0.0, 2.0, size=(H, W)).astype(np.float32)
            yield np.clip(frame, 0, 255).astype(np.uint8)
        return

    # sensor_noise_block: static scene + heavy sensor noise + 8x8 JPEG-like block quantization
    static_scene = bg_base.copy()
    static_r = float(meta.get("radius", rng.uniform(14.0, 22.0)))
    _draw_textured_disc(static_scene, xx, yy, cx0, cy0, static_r, tex_phase, polygon_sides=poly_sides)
    q_step = float(meta.get("quant_step", rng.uniform(14.0, 24.0)))
    noise_sigma = float(meta.get("noise_sigma", rng.uniform(6.0, 11.0)))
    for t in range(T):
        noisy = static_scene + rng.normal(0.0, noise_sigma, size=(H, W)).astype(np.float32)
        # 8x8 block averaging + coarse quantization mimicking JPEG block artifacts
        bh, bw = H // 8, W // 8
        trimmed = noisy[: bh * 8, : bw * 8].reshape(bh, 8, bw, 8)
        block_means = trimmed.mean(axis=(1, 3), keepdims=True)
        blended = 0.55 * trimmed + 0.45 * block_means
        quantized = np.round(blended / q_step) * q_step
        out = noisy.copy()
        out[: bh * 8, : bw * 8] = quantized.reshape(bh * 8, bw * 8)
        yield np.clip(out, 0, 255).astype(np.uint8)


def render_clip_frames(
    case_spec: dict[str, Any] | CaseRecord,
    *,
    t_steps: int | None = None,
    height: int | None = None,
    width: int | None = None,
) -> np.ndarray:
    """Materialize a single Level B clip `(T, H, W)` uint8 (for unit tests / single-clip ops)."""
    frames = list(iter_clip_frames(case_spec, t_steps=t_steps, height=height, width=width))
    return np.stack(frames, axis=0)


# ---------------------------------------------------------------------------
# Deterministic Split Manifests (Zero Cross-Split Leakage)
# ---------------------------------------------------------------------------


def _asset_hash(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


def _build_manifest(
    *,
    suite: str,
    families: tuple[str, ...],
    positive_families: tuple[str, ...],
    split_counts: dict[str, int],
    master_seed: int,
    t_steps: int,
    height: int,
    width: int,
    fps: int = 20,
    templates_per_family_per_split: int = 6,
) -> tuple[list[CaseRecord], list[LabelRecord]]:
    cases: list[CaseRecord] = []
    labels: list[LabelRecord] = []
    pos_set = frozenset(positive_families)

    for split_idx, (split, total_n) in enumerate(split_counts.items()):
        if total_n <= 0:
            continue
        n_fam = len(families)
        # Distribute evenly across families so every family has balanced counts
        for idx in range(total_n):
            family = families[idx % n_fam]
            fam_rep = idx // n_fam
            tpl_slot = fam_rep % max(1, templates_per_family_per_split)
            # Split-disjoint template_id ensures 0 cross-split template/near-dup overlaps.
            template_id = f"{suite}_{split}_{family}_tpl{tpl_slot}"
            case_id = f"{suite}_{split}_{idx:04d}_{family}"
            session_id = f"{suite}_{split}_grp_{family}_tpl{tpl_slot}"
            seed = derive_seed(master_seed, suite, split, case_id, family)
            seed_fields = format_seed_fields(seed)

            # Split-offset parameter perturbations so scene params are also distinct across splits.
            rng = rng_from_seed(seed)
            split_offset = 0.13 * split_idx
            meta = {
                "suite": suite,
                "t_steps": int(t_steps),
                "height": int(height),
                "width": int(width),
                "fps": int(fps),
                "split_slot": int(split_idx),
                "speed": round(float(rng.uniform(1.5, 2.5)) + split_offset, 4),
                "trans_angle": round(float(rng.uniform(0.0, 2.0 * math.pi)), 4),
                "cx": round(float((width - 1) * 0.5 + rng.uniform(-3.0, 3.0) + split_offset), 4),
                "cy": round(float((height - 1) * 0.5 + rng.uniform(-3.0, 3.0) - split_offset), 4),
                "seed_hex": seed_fields["seed_hex"],
                "seed_u32": seed_fields["seed_u32"],
            }
            ah = _asset_hash(
                {
                    "suite": suite,
                    "split": split,
                    "case_id": case_id,
                    "family": family,
                    "template_id": template_id,
                    "seed": seed_fields["seed_str"],
                    "meta": meta,
                }
            )
            cases.append(
                CaseRecord(
                    case_id=case_id,
                    session_id=session_id,
                    split=split,
                    family=family,
                    template_id=template_id,
                    seed=seed_fields["seed_str"],
                    asset_hash=ah,
                    metadata=meta,
                )
            )
            is_pos = 1 if family in pos_set else 0
            onset_ns = int((max(1, t_steps // 5) / max(1, fps)) * 1e9) if is_pos else None
            offset_ns = int((t_steps / max(1, fps)) * 1e9) if is_pos else None
            labels.append(
                LabelRecord(
                    case_id=case_id,
                    label_class=is_pos,
                    event_onset_ns=onset_ns,
                    event_offset_ns=offset_ns,
                    truth_episode_id=f"ep_{case_id}" if is_pos else None,
                )
            )

    return cases, labels


def build_level_a_manifest(
    *,
    master_seed: int = 20261203,
    dev_n: int = 12,
    cal_n: int = 18,
    holdout_n: int = 24,
    stress_n: int = 0,
    t_steps: int = 20,
    height: int = 32,
    width: int = 32,
    fps: int = 20,
    templates_per_family_per_split: int = 6,
) -> tuple[list[CaseRecord], list[LabelRecord]]:
    """Build deterministic leak-free Level A manifests across dev/calibration/holdout/(stress)."""
    split_counts = {
        "dev": int(dev_n),
        "calibration": int(cal_n),
        "holdout": int(holdout_n),
    }
    if stress_n > 0:
        split_counts["stress"] = int(stress_n)
    return _build_manifest(
        suite="factory_level_a",
        families=LEVEL_A_FAMILIES,
        positive_families=LEVEL_A_POSITIVE_FAMILIES,
        split_counts=split_counts,
        master_seed=master_seed,
        t_steps=t_steps,
        height=height,
        width=width,
        fps=fps,
        templates_per_family_per_split=templates_per_family_per_split,
    )


def build_level_b_manifest(
    *,
    master_seed: int = 20261203,
    cal_n: int = 12,
    holdout_n: int = 24,
    stress_n: int = 12,
    dev_n: int = 0,
    t_steps: int = 30,
    height: int = 96,
    width: int = 96,
    fps: int = 20,
    templates_per_family_per_split: int = 6,
) -> tuple[list[CaseRecord], list[LabelRecord]]:
    """Build deterministic leak-free Level B manifests across calibration/holdout/stress."""
    split_counts: dict[str, int] = {}
    if dev_n > 0:
        split_counts["dev"] = int(dev_n)
    split_counts["calibration"] = int(cal_n)
    split_counts["holdout"] = int(holdout_n)
    split_counts["stress"] = int(stress_n)
    return _build_manifest(
        suite="factory_level_b",
        families=LEVEL_B_FAMILIES,
        positive_families=LEVEL_B_POSITIVE_FAMILIES,
        split_counts=split_counts,
        master_seed=master_seed,
        t_steps=t_steps,
        height=height,
        width=width,
        fps=fps,
        templates_per_family_per_split=templates_per_family_per_split,
    )
