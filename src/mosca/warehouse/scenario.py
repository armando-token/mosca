"""Warehouse maps, Moving AI parser, deterministic order/fault generators, and config loader."""

from __future__ import annotations

import hashlib
import json
import tomllib
from collections import deque
from dataclasses import asdict, dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import AbstractSet, Any, Mapping, Sequence

import numpy as np

from mosca.runtime import find_repo_root
from mosca.seeds import derive_seed, rng_from_seed

Coord = tuple[int, int]  # (row, col)

CARDINAL_DELTAS: tuple[Coord, ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))


class CellType(IntEnum):
    FREE = 0
    OBSTACLE = 1
    STATION_PICKUP = 2
    STATION_DROP = 3
    CORRIDOR = 4
    CROSSING = 5


FREE = int(CellType.FREE)
OBSTACLE = int(CellType.OBSTACLE)
STATION_PICKUP = int(CellType.STATION_PICKUP)
STATION_DROP = int(CellType.STATION_DROP)
CORRIDOR = int(CellType.CORRIDOR)
CROSSING = int(CellType.CROSSING)

CELL_TYPE_NAMES: dict[int, str] = {
    FREE: "FREE",
    OBSTACLE: "OBSTACLE",
    STATION_PICKUP: "STATION_PICKUP",
    STATION_DROP: "STATION_DROP",
    CORRIDOR: "CORRIDOR",
    CROSSING: "CROSSING",
}

WAREHOUSE_TOPOLOGIES: tuple[str, ...] = ("crossing_hub", "corridor_aisles", "burst_depot")
ANALYTICAL_MICRO_MAPS: tuple[str, ...] = (
    "two_robot_crossing",
    "productive_queue",
    "invalid_swap",
    "blocked_recovery",
    "no_route",
)
WAREHOUSE_FAMILIES: tuple[str, ...] = (
    "two_robot_crossing",
    "productive_queue",
    "single_lane_corridor",
    "burst_bottleneck",
    "blocked_cell_or_robot",
    "degraded_comms",
    "low_load",
)

_DEFAULT_WAREHOUSE_CONFIG: dict[str, Any] = {
    "world": {
        "grid_sizes": [16, 32, 48, 64],
        "robot_counts": [8, 16, 32, 64],
        "tick_duration_s": 1.0,
        "allow_follow_released_cell": False,
        "station_service_mode": "occupy_station",
        "warmup_ticks": 20,
    },
    "planner": {
        "reservation_horizon_H": 12,
        "replan_period_ticks": 4,
        "node_expansion_budget": 2000,
        "aging_weight": 0.05,
        "p1_stall_ticks_threshold": 4,
        "p1_cycle_k": 4,
        "p1_recovery_cooldown_ticks": 4,
    },
    "intervention": {
        "cooldown_ticks": 4,
        "zone_cooldown_ticks": 3,
        "alert_ttl_ticks": 3,
        "max_concurrent_priority_bumps_per_zone": 1,
        "max_replans_per_window": 3,
        "replan_window_ticks": 12,
        "defer_hold_ticks": 2,
        "priority_bump_delta": 10.0,
        "priority_bump_ttl_ticks": 6,
    },
    "oracle": {
        "cycle_k": 4,
        "oscillation_min_recurrences": 2,
        "queue_advance_grace_ticks": 4,
        "alert_deadline_ticks": 6,
        "recovery_window_ticks": 8,
    },
    "governor_qualify": {
        "smoke": {"cal_count": 16, "holdout_count": 24, "stress_count": 12, "rewire_seeds": 5, "bootstrap_resamples": 2000},
        "standard": {"cal_count": 120, "holdout_count": 360, "stress_count": 80, "rewire_seeds": 10, "bootstrap_resamples": 2000},
        "extended": {"cal_count": 180, "holdout_count": 480, "stress_count": 120, "rewire_seeds": 10, "bootstrap_resamples": 2000},
    },
    "profiles": {
        "smoke": {"horizon_ticks": 80, "workers": 1, "robots": [4, 6, 8], "fixtures": 5, "bootstrap_resamples": 200},
        "standard": {
            "horizon_ticks": 240,
            "workers": 1,
            "cal_worlds": 18,
            "holdout_worlds": 36,
            "high_congestion_min": 12,
            "robots": [8, 16, 32],
            "rewire_seeds": 10,
            "bootstrap_resamples": 2000,
        },
        "extended": {
            "horizon_ticks": 360,
            "workers": 1,
            "min_ram_gb_for_2_workers": 16,
            "worlds": 60,
            "robots": [32, 64],
            "rewire_seeds": 10,
            "bootstrap_resamples": 2000,
        },
    },
    "thresholds": {
        "h2_throughput_improvement_min": 0.05,
        "h2_ci_lower_min": 0.0,
        "non_inferiority_throughput_margin": -0.03,
        "non_inferiority_p95_ratio_max": 1.05,
        "secondary_blocked_ticks_reduction_min": 0.20,
        "h3_blocked_ticks_reduction_min": 0.03,
        "h3_ci_lower_min": 0.0,
        "h3_throughput_margin": -0.03,
        "latency_p95_max_ms": 5.0,
        "latency_sessions_target": 32,
        "detection_recall_min": 0.90,
        "detection_false_intervention_max": 0.05,
    },
}


def load_warehouse_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load standalone `configs/warehouse.toml` with deterministic fallback defaults."""
    if config_path is None:
        candidate = find_repo_root() / "configs" / "warehouse.toml"
        if candidate.is_file():
            config_path = candidate
    if config_path is not None:
        with open(Path(config_path), "rb") as fh:
            loaded = tomllib.load(fh)
        return loaded
    return json.loads(json.dumps(_DEFAULT_WAREHOUSE_CONFIG))


@dataclass(frozen=True)
class GridMap:
    """2D grid warehouse map with cell types, zone IDs, and connectivity validation."""

    name: str
    version: str
    width: int
    height: int
    cells: np.ndarray  # int8 shape (height, width)
    zone_grid: np.ndarray  # int32 shape (height, width)
    zone_names: tuple[str, ...]
    pickup_cells: tuple[Coord, ...]
    drop_cells: tuple[Coord, ...]
    crossing_cells: tuple[Coord, ...]
    corridor_cells: tuple[Coord, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.cells.shape != (self.height, self.width):
            raise ValueError(f"cells shape {self.cells.shape} != ({self.height}, {self.width})")
        if self.zone_grid.shape != (self.height, self.width):
            raise ValueError(f"zone_grid shape {self.zone_grid.shape} != ({self.height}, {self.width})")

    def in_bounds(self, pos: Coord) -> bool:
        r, c = pos
        return 0 <= r < self.height and 0 <= c < self.width

    def cell_type(self, pos: Coord) -> int:
        r, c = pos
        return int(self.cells[r, c])

    def is_traversable(self, pos: Coord, blocked_cells: AbstractSet[Coord] = frozenset()) -> bool:
        if not self.in_bounds(pos):
            return False
        if pos in blocked_cells:
            return False
        return int(self.cells[pos[0], pos[1]]) != OBSTACLE

    def zone_at(self, pos: Coord) -> str:
        if not self.in_bounds(pos):
            return "out_of_bounds"
        zid = int(self.zone_grid[pos[0], pos[1]])
        if 0 <= zid < len(self.zone_names):
            return self.zone_names[zid]
        return f"zone_{zid}"

    def neighbors(self, pos: Coord, blocked_cells: AbstractSet[Coord] = frozenset()) -> list[Coord]:
        r, c = pos
        out: list[Coord] = []
        for dr, dc in CARDINAL_DELTAS:
            nxt = (r + dr, c + dc)
            if self.is_traversable(nxt, blocked_cells):
                out.append(nxt)
        return out

    def traversable_cells(self, blocked_cells: AbstractSet[Coord] = frozenset()) -> list[Coord]:
        pts = np.argwhere(self.cells != OBSTACLE)
        out: list[Coord] = []
        for r, c in pts:
            coord = (int(r), int(c))
            if coord not in blocked_cells:
                out.append(coord)
        return out

    def bfs_reachable(self, start: Coord, blocked_cells: AbstractSet[Coord] = frozenset()) -> set[Coord]:
        if not self.is_traversable(start, blocked_cells):
            return set()
        seen: set[Coord] = {start}
        q: deque[Coord] = deque([start])
        while q:
            cur = q.popleft()
            for nxt in self.neighbors(cur, blocked_cells):
                if nxt not in seen:
                    seen.add(nxt)
                    q.append(nxt)
        return seen

    def validate_connectivity(
        self,
        blocked_cells: AbstractSet[Coord] = frozenset(),
        *,
        require_all_traversable_connected: bool = False,
    ) -> tuple[bool, list[str]]:
        """Validate all (pickup, drop) pairs are mutually reachable outside blocked_cells."""
        errors: list[str] = []
        if not self.pickup_cells:
            errors.append("no_pickup_cells")
        if not self.drop_cells:
            errors.append("no_drop_cells")
        if errors:
            return False, errors

        for p in self.pickup_cells:
            if not self.is_traversable(p, blocked_cells):
                errors.append(f"pickup_blocked:{p}")
        for d in self.drop_cells:
            if not self.is_traversable(d, blocked_cells):
                errors.append(f"drop_blocked:{d}")
        if errors:
            return False, errors

        # Check all pickups can reach all drops
        # (Also if connected component covers all pickups & drops on undirected grid, mutual reachability holds.)
        reach_from_first = self.bfs_reachable(self.pickup_cells[0], blocked_cells)
        for p in self.pickup_cells:
            if p not in reach_from_first:
                errors.append(f"pickup_disconnected:{p}")
        for d in self.drop_cells:
            if d not in reach_from_first:
                errors.append(f"drop_unreachable:{d}")

        if require_all_traversable_connected:
            all_trav = set(self.traversable_cells(blocked_cells))
            if all_trav != reach_from_first:
                errors.append(f"disconnected_traversable_cells:{len(all_trav - reach_from_first)}")

        return len(errors) == 0, errors

    def grid_hash(self) -> str:
        h = hashlib.sha256()
        h.update(f"{self.name}|{self.version}|{self.height}x{self.width}|".encode("utf-8"))
        h.update(self.cells.tobytes())
        h.update(self.zone_grid.tobytes())
        h.update(("|".join(self.zone_names)).encode("utf-8"))
        return h.hexdigest()


def _assign_quadrant_zones(height: int, width: int, *, cells: np.ndarray | None = None) -> tuple[np.ndarray, tuple[str, ...]]:
    """Assign deterministic quadrant/hub zone IDs across a 2D map."""
    zg = np.zeros((height, width), dtype=np.int32)
    mid_r = height // 2
    mid_c = width // 2
    # Zone 0..3: NW, NE, SW, SE; Zone 4: central hub around middle if size >= 8
    names = ("zone_nw", "zone_ne", "zone_sw", "zone_se", "zone_hub")
    for r in range(height):
        for c in range(width):
            if height >= 8 and width >= 8 and abs(r - mid_r) <= max(1, height // 8) and abs(c - mid_c) <= max(1, width // 8):
                zg[r, c] = 4
            elif r < mid_r and c < mid_c:
                zg[r, c] = 0
            elif r < mid_r:
                zg[r, c] = 1
            elif c < mid_c:
                zg[r, c] = 2
            else:
                zg[r, c] = 3
    if cells is not None:
        # Ensure crossing cells near center belong to zone_hub if not already
        cross_pts = np.argwhere(cells == CROSSING)
        for r, c in cross_pts:
            if abs(int(r) - mid_r) <= max(2, height // 6) and abs(int(c) - mid_c) <= max(2, width // 6):
                zg[int(r), int(c)] = 4
    return zg, names


def _build_gridmap(
    *,
    name: str,
    version: str,
    cells: np.ndarray,
    zone_grid: np.ndarray | None = None,
    zone_names: tuple[str, ...] | None = None,
    metadata: dict[str, Any] | None = None,
) -> GridMap:
    h, w = cells.shape
    if zone_grid is None or zone_names is None:
        zone_grid, zone_names = _assign_quadrant_zones(h, w, cells=cells)
    pickups = tuple((int(r), int(c)) for r, c in np.argwhere(cells == STATION_PICKUP))
    drops = tuple((int(r), int(c)) for r, c in np.argwhere(cells == STATION_DROP))
    crossings = tuple((int(r), int(c)) for r, c in np.argwhere(cells == CROSSING))
    corridors = tuple((int(r), int(c)) for r, c in np.argwhere(cells == CORRIDOR))
    return GridMap(
        name=name,
        version=version,
        width=w,
        height=h,
        cells=cells.astype(np.int8),
        zone_grid=zone_grid.astype(np.int32),
        zone_names=tuple(zone_names),
        pickup_cells=pickups,
        drop_cells=drops,
        crossing_cells=crossings,
        corridor_cells=corridors,
        metadata=dict(metadata or {}),
    )


def build_topology_map(topology: str, size: int = 16) -> GridMap:
    """Build one of the built-in versioned warehouse topologies (`crossing_hub`, `corridor_aisles`, `burst_depot`)."""
    if size < 8:
        raise ValueError(f"size must be >= 8, got {size}")
    cells = np.full((size, size), FREE, dtype=np.int8)
    mid = size // 2

    if topology == "crossing_hub":
        # Central 4-way crossing corridors with shelf islands in quadrants
        for r in range(2, size - 2):
            for c in range(2, size - 2):
                if r in (mid - 1, mid) or c in (mid - 1, mid):
                    continue
                # Create 2x2 shelf blocks separated by 1-2 cell aisles
                if (r % 3 == 0 or r % 3 == 1) and (c % 3 == 0 or c % 3 == 1):
                    # Keep outer ring free for circulation
                    if 3 <= r < size - 3 and 3 <= c < size - 3:
                        cells[r, c] = OBSTACLE
        # Mark central crossing & main arteries
        for r in range(size):
            if cells[r, mid - 1] != OBSTACLE:
                cells[r, mid - 1] = CORRIDOR
            if cells[r, mid] != OBSTACLE:
                cells[r, mid] = CORRIDOR
        for c in range(size):
            if cells[mid - 1, c] != OBSTACLE:
                cells[mid - 1, c] = CORRIDOR
            if cells[mid, c] != OBSTACLE:
                cells[mid, c] = CORRIDOR
        for r in (mid - 1, mid):
            for c in (mid - 1, mid):
                cells[r, c] = CROSSING
        # Pickups on left/top perimeter bays, Drops on right/bottom perimeter bays
        step = max(2, (size - 4) // 4)
        for r in range(2, size - 2, step):
            cells[r, 0] = STATION_PICKUP
            cells[r, size - 1] = STATION_DROP
        for c in range(2, size - 2, step):
            cells[0, c] = STATION_PICKUP
            cells[size - 1, c] = STATION_DROP

    elif topology == "corridor_aisles":
        # Narrow single-lane horizontal/vertical shelf aisles with passing cross-alleys
        for r in range(2, size - 2):
            if r % 4 in (1, 2):
                for c in range(2, size - 2):
                    # Leave vertical cross-alleys at edges, center, and every 6 cols
                    if c in (mid - 1, mid) or c % 6 == 0:
                        continue
                    cells[r, c] = OBSTACLE
        # Mark single-lane corridors between shelves
        for r in range(2, size - 2):
            if r % 4 in (0, 3):
                for c in range(2, size - 2):
                    if cells[r, c] == FREE:
                        cells[r, c] = CORRIDOR
        for c in (mid - 1, mid):
            for r in range(1, size - 1):
                if cells[r, c] != OBSTACLE:
                    cells[r, c] = CROSSING if (r % 4 in (0, 3)) else CORRIDOR
        step = max(2, (size - 4) // 4)
        for r in range(2, size - 2, step):
            cells[r, 0] = STATION_PICKUP
            cells[r, size - 1] = STATION_DROP

    elif topology == "burst_depot":
        # High-contention central bottleneck funneling north/south zones into depot stations
        wall_r = mid
        for c in range(size):
            if abs(c - mid) > 1:
                cells[wall_r, c] = OBSTACLE
        # Side bypass doors near walls so faults don't permanently brick if needed, or narrow 2-cell choke + 1-cell side doors
        cells[wall_r, 1] = CORRIDOR
        cells[wall_r, size - 2] = CORRIDOR
        for c in (mid - 1, mid, mid + 1):
            cells[wall_r, c] = CROSSING
            if wall_r - 1 >= 0:
                cells[wall_r - 1, c] = CROSSING
            if wall_r + 1 < size:
                cells[wall_r + 1, c] = CROSSING
        # Internal shelf obstacles on upper & lower halves
        for r in range(3, wall_r - 2):
            for c in range(3, size - 3):
                if r % 3 == 0 and c % 3 != 0:
                    cells[r, c] = OBSTACLE
        for r in range(wall_r + 3, size - 3):
            for c in range(3, size - 3):
                if r % 3 == 0 and c % 3 != 0:
                    cells[r, c] = OBSTACLE
        # Clustered pickup stations at top-center, clustered drop stations at bottom-center
        depot_cols = [c for c in range(max(2, mid - 3), min(size - 2, mid + 4)) if c % 2 == 0]
        if not depot_cols:
            depot_cols = [mid - 1, mid]
        for c in depot_cols:
            cells[0, c] = STATION_PICKUP
            cells[size - 1, c] = STATION_DROP
    else:
        raise ValueError(f"Unknown warehouse topology: {topology!r}")

    gmap = _build_gridmap(
        name=f"{topology}_{size}x{size}",
        version="v1",
        cells=cells,
        metadata={"topology": topology, "size": size},
    )
    ok, errs = gmap.validate_connectivity()
    if not ok:
        raise RuntimeError(f"Built-in topology {topology} ({size}x{size}) failed connectivity: {errs}")
    return gmap


def build_analytical_map(name: str) -> tuple[GridMap, tuple[RobotInit, ...], tuple[OrderSpec, ...], tuple[FaultSpec, ...]]:
    """Build deterministic analytical micro-maps for E04-E07 unit & smoke validation."""
    if name == "two_robot_crossing":
        # 7x7 cross intersection with 1-cell corridors
        cells = np.full((7, 7), OBSTACLE, dtype=np.int8)
        for i in range(7):
            cells[3, i] = CORRIDOR
            cells[i, 3] = CORRIDOR
        cells[3, 3] = CROSSING
        cells[3, 0] = STATION_PICKUP
        cells[3, 6] = STATION_DROP
        cells[0, 3] = STATION_PICKUP
        cells[6, 3] = STATION_DROP
        # Add 1 passing alcove near center so planner can resolve if needed
        cells[2, 2] = FREE
        cells[2, 3] = CROSSING
        cells[3, 2] = CROSSING
        gmap = _build_gridmap(name="two_robot_crossing", version="v1", cells=cells, metadata={"analytical": True})
        robots = (
            RobotInit(robot_id="r0", start_pos=(3, 1), base_priority=1.0),
            RobotInit(robot_id="r1", start_pos=(1, 3), base_priority=0.0),
        )
        orders = (
            OrderSpec(order_id="ord_0", release_tick=0, pickup_cell=(3, 0), drop_cell=(3, 6), pickup_ticks=1, drop_ticks=1, priority=1.0),
            OrderSpec(order_id="ord_1", release_tick=0, pickup_cell=(0, 3), drop_cell=(6, 3), pickup_ticks=1, drop_ticks=1, priority=1.0),
        )
        return gmap, robots, orders, ()

    if name == "productive_queue":
        # 5x9 corridor where 3 robots queue sequentially toward pickup (2,5) -> drop (2,7),
        # with exit bays at (1,7) and (3,7) so idle robots vacate the drop station cleanly.
        cells = np.full((5, 9), OBSTACLE, dtype=np.int8)
        for c in range(1, 8):
            cells[2, c] = CORRIDOR
        cells[1, 7] = FREE
        cells[3, 7] = FREE
        cells[1, 6] = FREE
        cells[2, 5] = STATION_PICKUP
        cells[2, 7] = STATION_DROP
        gmap = _build_gridmap(name="productive_queue", version="v1", cells=cells, metadata={"analytical": True})
        robots = (
            RobotInit(robot_id="r0", start_pos=(2, 4), base_priority=2.0),
            RobotInit(robot_id="r1", start_pos=(2, 3), base_priority=1.0),
            RobotInit(robot_id="r2", start_pos=(2, 2), base_priority=0.0),
        )
        orders = (
            OrderSpec(order_id="ord_0", release_tick=0, pickup_cell=(2, 5), drop_cell=(2, 7), pickup_ticks=2, drop_ticks=2, priority=2.0),
            OrderSpec(order_id="ord_1", release_tick=0, pickup_cell=(2, 5), drop_cell=(2, 7), pickup_ticks=2, drop_ticks=2, priority=1.0),
            OrderSpec(order_id="ord_2", release_tick=0, pickup_cell=(2, 5), drop_cell=(2, 7), pickup_ticks=2, drop_ticks=2, priority=0.0),
        )
        return gmap, robots, orders, ()

    if name == "invalid_swap":
        # 5x7 corridor with a single passing siding at (1,3)
        cells = np.full((5, 7), OBSTACLE, dtype=np.int8)
        for c in range(1, 6):
            cells[2, c] = CORRIDOR
        cells[1, 3] = FREE
        cells[2, 1] = STATION_PICKUP
        cells[2, 5] = STATION_DROP
        gmap = _build_gridmap(name="invalid_swap", version="v1", cells=cells, metadata={"analytical": True})
        robots = (
            RobotInit(robot_id="r0", start_pos=(2, 2), base_priority=2.0),
            RobotInit(robot_id="r1", start_pos=(2, 4), base_priority=0.0),
        )
        orders = (
            OrderSpec(order_id="ord_0", release_tick=0, pickup_cell=(2, 1), drop_cell=(2, 5), pickup_ticks=1, drop_ticks=1, priority=1.0),
            OrderSpec(order_id="ord_1", release_tick=0, pickup_cell=(2, 5), drop_cell=(2, 1), pickup_ticks=1, drop_ticks=1, priority=1.0),
        )
        # Note: ord_1 has pickup at (2,5) and drop at (2,1) so let's keep standard pickups/drops valid
        cells[2, 5] = STATION_DROP
        return gmap, robots, orders, ()

    if name == "blocked_recovery":
        # 7x9 map with upper main route (row 2) and lower bypass route (row 4)
        cells = np.full((7, 9), OBSTACLE, dtype=np.int8)
        for c in range(1, 8):
            cells[2, c] = CORRIDOR
            cells[4, c] = CORRIDOR
        cells[3, 1] = CORRIDOR
        cells[3, 7] = CORRIDOR
        cells[2, 1] = STATION_PICKUP
        cells[2, 7] = STATION_DROP
        gmap = _build_gridmap(name="blocked_recovery", version="v1", cells=cells, metadata={"analytical": True})
        robots = (
            RobotInit(robot_id="r0", start_pos=(2, 2), base_priority=1.0),
        )
        orders = (
            OrderSpec(order_id="ord_0", release_tick=0, pickup_cell=(2, 1), drop_cell=(2, 7), pickup_ticks=1, drop_ticks=1, priority=1.0),
        )
        faults = (
            FaultSpec(fault_id="f_block_main", fault_type="cell_block", start_tick=1, end_tick=40, target_cell=(2, 4)),
        )
        return gmap, robots, orders, faults

    if name == "no_route":
        # 5x7 map where blocking (2,3) severs left pickup from right drop completely
        cells = np.full((5, 7), OBSTACLE, dtype=np.int8)
        for c in range(1, 6):
            cells[2, c] = CORRIDOR
        cells[2, 1] = STATION_PICKUP
        cells[2, 5] = STATION_DROP
        gmap = _build_gridmap(name="no_route", version="v1", cells=cells, metadata={"analytical": True})
        robots = (
            RobotInit(robot_id="r0", start_pos=(2, 2), base_priority=1.0),
        )
        orders = (
            OrderSpec(order_id="ord_0", release_tick=0, pickup_cell=(2, 1), drop_cell=(2, 5), pickup_ticks=1, drop_ticks=1, priority=1.0),
        )
        faults = (
            FaultSpec(fault_id="f_sever", fault_type="cell_block", start_tick=1, end_tick=80, target_cell=(2, 3)),
        )
        return gmap, robots, orders, faults

    raise ValueError(f"Unknown analytical micro-map: {name!r}")


def parse_moving_ai_map(
    text: str,
    source_meta: Mapping[str, Any] | None = None,
    *,
    n_pickups: int = 4,
    n_drops: int = 4,
) -> GridMap:
    """Parse an offline Moving AI `.map` text fixture into a validated `GridMap`."""
    lines = [ln.rstrip("\r\n") for ln in text.splitlines() if ln.strip()]
    header: dict[str, str] = {}
    map_idx = None
    for idx, ln in enumerate(lines):
        low = ln.strip().lower()
        if low == "map":
            map_idx = idx + 1
            break
        parts = low.split(None, 1)
        if len(parts) == 2:
            header[parts[0]] = parts[1].strip()

    if map_idx is None:
        raise ValueError("Invalid Moving AI .map: missing 'map' header line")
    height = int(header["height"])
    width = int(header["width"])
    grid_lines = lines[map_idx : map_idx + height]
    if len(grid_lines) != height:
        raise ValueError(f"Expected {height} map rows, got {len(grid_lines)}")

    cells = np.full((height, width), OBSTACLE, dtype=np.int8)
    passable_chars = {".", "G", "S"}
    for r, row_str in enumerate(grid_lines):
        if len(row_str) < width:
            raise ValueError(f"Row {r} length {len(row_str)} < width {width}")
        for c in range(width):
            if row_str[c] in passable_chars:
                cells[r, c] = FREE

    # Identify largest connected component of traversable cells so stations are guaranteed connected
    trav = [(int(r), int(c)) for r, c in np.argwhere(cells == FREE)]
    if not trav:
        raise ValueError("Moving AI map contains no traversable cells")

    visited: set[Coord] = set()
    best_comp: list[Coord] = []
    for start in trav:
        if start in visited:
            continue
        comp: list[Coord] = []
        q: deque[Coord] = deque([start])
        visited.add(start)
        while q:
            cur = q.popleft()
            comp.append(cur)
            for dr, dc in CARDINAL_DELTAS:
                nr, nc = cur[0] + dr, cur[1] + dc
                if 0 <= nr < height and 0 <= nc < width and cells[nr, nc] == FREE and (nr, nc) not in visited:
                    visited.add((nr, nc))
                    q.append((nr, nc))
        if len(comp) > len(best_comp):
            best_comp = comp

    best_comp.sort(key=lambda rc: (rc[1], rc[0]))
    np_p = min(max(1, n_pickups), max(1, len(best_comp) // 4))
    np_d = min(max(1, n_drops), max(1, len(best_comp) // 4))
    pickups = best_comp[:np_p]
    drops = best_comp[-np_d:]
    for r, c in pickups:
        cells[r, c] = STATION_PICKUP
    for r, c in drops:
        if cells[r, c] == FREE:
            cells[r, c] = STATION_DROP

    meta = dict(source_meta or {})
    meta.setdefault("format", "moving_ai_map")
    name = str(meta.get("name", f"moving_ai_{height}x{width}"))
    gmap = _build_gridmap(name=name, version="moving_ai_v1", cells=cells, metadata=meta)
    ok, errs = gmap.validate_connectivity()
    if not ok:
        raise ValueError(f"Parsed Moving AI map failed connectivity: {errs}")
    return gmap


@dataclass(frozen=True)
class OrderSpec:
    order_id: str
    release_tick: int
    pickup_cell: Coord
    drop_cell: Coord
    pickup_ticks: int = 2
    drop_ticks: int = 2
    priority: float = 1.0
    cancel_at_tick: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "release_tick": int(self.release_tick),
            "pickup_cell": list(self.pickup_cell),
            "drop_cell": list(self.drop_cell),
            "pickup_ticks": int(self.pickup_ticks),
            "drop_ticks": int(self.drop_ticks),
            "priority": float(self.priority),
            "cancel_at_tick": self.cancel_at_tick,
        }


@dataclass(frozen=True)
class FaultSpec:
    fault_id: str
    fault_type: str  # "cell_block" | "robot_stall" | "comms_degraded"
    start_tick: int
    end_tick: int
    target_cell: Coord | None = None
    target_robot: str | None = None
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "fault_id": self.fault_id,
            "fault_type": self.fault_type,
            "start_tick": int(self.start_tick),
            "end_tick": int(self.end_tick),
            "target_cell": list(self.target_cell) if self.target_cell is not None else None,
            "target_robot": self.target_robot,
            "params": dict(self.params),
        }


@dataclass(frozen=True)
class RobotInit:
    robot_id: str
    start_pos: Coord
    base_priority: float = 0.0
    allowed_zones: tuple[str, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "robot_id": self.robot_id,
            "start_pos": list(self.start_pos),
            "base_priority": float(self.base_priority),
            "allowed_zones": list(self.allowed_zones) if self.allowed_zones is not None else None,
        }


@dataclass(frozen=True)
class WarehouseScenario:
    world_id: str
    split: str
    family: str
    topology: str
    load_tier: str
    grid_map: GridMap
    robots: tuple[RobotInit, ...]
    orders: tuple[OrderSpec, ...]
    faults: tuple[FaultSpec, ...]
    horizon_ticks: int
    warmup_ticks: int
    seed: int
    scenario_hash: str

    def summary_dict(self) -> dict[str, Any]:
        return {
            "world_id": self.world_id,
            "split": self.split,
            "family": self.family,
            "topology": self.topology,
            "load_tier": self.load_tier,
            "n_robots": len(self.robots),
            "grid_size": self.grid_map.height,
            "horizon_ticks": self.horizon_ticks,
            "seed": str(self.seed),
            "orders_emitted": len(self.orders),
            "faults_count": len(self.faults),
            "scenario_hash": self.scenario_hash,
        }


def compute_scenario_hash(
    grid_map: GridMap,
    robots: Sequence[RobotInit],
    orders: Sequence[OrderSpec],
    faults: Sequence[FaultSpec],
    horizon_ticks: int,
    warmup_ticks: int,
    seed: int,
) -> str:
    payload = {
        "grid_hash": grid_map.grid_hash(),
        "robots": [r.to_dict() for r in robots],
        "orders": [o.to_dict() for o in orders],
        "faults": [f.to_dict() for f in faults],
        "horizon_ticks": int(horizon_ticks),
        "warmup_ticks": int(warmup_ticks),
        "seed": str(seed),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _select_spawn_cells(grid_map: GridMap, n_robots: int, rng: np.random.Generator) -> tuple[RobotInit, ...]:
    candidates = [
        c
        for c in grid_map.traversable_cells()
        if grid_map.cell_type(c) in (FREE, CORRIDOR, CROSSING)
    ]
    if len(candidates) < n_robots:
        candidates = grid_map.traversable_cells()
    if len(candidates) < n_robots:
        raise ValueError(f"Map {grid_map.name} only has {len(candidates)} traversable cells for {n_robots} robots")
    idx = rng.choice(len(candidates), size=n_robots, replace=False)
    robots: list[RobotInit] = []
    for i, c_idx in enumerate(sorted(idx.tolist())):
        robots.append(
            RobotInit(
                robot_id=f"r{i:02d}",
                start_pos=candidates[c_idx],
                base_priority=float((i % 4) * 0.25),
            )
        )
    return tuple(robots)


def generate_warehouse_scenario(
    *,
    world_id: str,
    split: str,
    family: str,
    topology: str,
    load_tier: str,
    grid_size: int,
    n_robots: int,
    horizon_ticks: int,
    warmup_ticks: int,
    master_seed: int,
) -> WarehouseScenario:
    """Deterministically generate one `WarehouseScenario` identical across all arms P0-P5."""
    if family not in WAREHOUSE_FAMILIES:
        raise ValueError(f"Unknown warehouse family: {family!r}")
    seed = derive_seed(master_seed, "warehouse", split, world_id, f"{family}|{topology}|{load_tier}")
    rng = rng_from_seed(seed)

    gmap = build_topology_map(topology, size=grid_size)
    robots = _select_spawn_cells(gmap, n_robots, rng)
    pickups = list(gmap.pickup_cells)
    drops = list(gmap.drop_cells)

    # Load tier controls order arrival rate and burstiness relative to fleet capacity
    if load_tier == "low":
        orders_per_wave = max(1, n_robots // 4)
        wave_period = 18
        service_ticks = 2
    elif load_tier == "medium":
        orders_per_wave = max(2, n_robots // 3)
        wave_period = 12
        service_ticks = 2
    elif load_tier == "high":
        orders_per_wave = max(3, n_robots // 2)
        wave_period = 10
        service_ticks = 3
    else:
        raise ValueError(f"Unknown load_tier: {load_tier!r}")

    orders: list[OrderSpec] = []
    faults: list[FaultSpec] = []
    ord_idx = 0

    if family == "two_robot_crossing":
        # Concentrate pickup/drop pairs across opposite quadrants through central crossing
        for t in range(0, max(1, horizon_ticks - 12), wave_period):
            for _ in range(orders_per_wave):
                p = pickups[int(rng.integers(0, len(pickups)))]
                d = drops[int(rng.integers(0, len(drops)))]
                orders.append(
                    OrderSpec(
                        order_id=f"{world_id}_ord_{ord_idx:04d}",
                        release_tick=t,
                        pickup_cell=p,
                        drop_cell=d,
                        pickup_ticks=service_ticks,
                        drop_ticks=service_ticks,
                        priority=float(1.0 + int(rng.integers(0, 3)) * 0.5),
                    )
                )
                ord_idx += 1

    elif family == "productive_queue":
        # Funnel orders sequentially into a shared subset of pickups & drops
        shared_p = pickups[0]
        shared_d = drops[0]
        for t in range(0, max(1, horizon_ticks - 12), max(4, wave_period)):
            for j in range(max(2, orders_per_wave // 2)):
                p = shared_p if j % 2 == 0 else pickups[j % len(pickups)]
                d = shared_d if j % 2 == 0 else drops[j % len(drops)]
                orders.append(
                    OrderSpec(
                        order_id=f"{world_id}_ord_{ord_idx:04d}",
                        release_tick=t,
                        pickup_cell=p,
                        drop_cell=d,
                        pickup_ticks=2,
                        drop_ticks=2,
                        priority=float(1.0),
                    )
                )
                ord_idx += 1

    elif family == "single_lane_corridor":
        # Cross-aisle opposing pickup/drop demand in narrow corridors
        for t in range(0, max(1, horizon_ticks - 12), wave_period):
            for j in range(orders_per_wave):
                p = pickups[j % len(pickups)]
                d = drops[(len(drops) - 1 - (j % len(drops))) % len(drops)]
                orders.append(
                    OrderSpec(
                        order_id=f"{world_id}_ord_{ord_idx:04d}",
                        release_tick=t,
                        pickup_cell=p,
                        drop_cell=d,
                        pickup_ticks=service_ticks,
                        drop_ticks=service_ticks,
                        priority=float(1.0 + (j % 3) * 0.5),
                    )
                )
                ord_idx += 1

    elif family == "burst_bottleneck":
        # Concentrated bursts on specific stations every 20 ticks
        burst_interval = 20 if horizon_ticks >= 60 else 12
        for t in range(0, max(1, horizon_ticks - 10), burst_interval):
            burst_sz = max(3, (n_robots * 3) // 4 if load_tier == "high" else max(2, n_robots // 2))
            hot_p = pickups[int(rng.integers(0, len(pickups)))]
            hot_d = drops[int(rng.integers(0, len(drops)))]
            for j in range(burst_sz):
                p = hot_p if j % 2 == 0 else pickups[int(rng.integers(0, len(pickups)))]
                d = hot_d if j % 2 == 0 else drops[int(rng.integers(0, len(drops)))]
                orders.append(
                    OrderSpec(
                        order_id=f"{world_id}_ord_{ord_idx:04d}",
                        release_tick=t,
                        pickup_cell=p,
                        drop_cell=d,
                        pickup_ticks=service_ticks,
                        drop_ticks=service_ticks,
                        priority=float(1.0 + (j % 4) * 0.5),
                    )
                )
                ord_idx += 1

    elif family == "blocked_cell_or_robot":
        for t in range(0, max(1, horizon_ticks - 12), wave_period):
            for _ in range(orders_per_wave):
                p = pickups[int(rng.integers(0, len(pickups)))]
                d = drops[int(rng.integers(0, len(drops)))]
                orders.append(
                    OrderSpec(
                        order_id=f"{world_id}_ord_{ord_idx:04d}",
                        release_tick=t,
                        pickup_cell=p,
                        drop_cell=d,
                        pickup_ticks=service_ticks,
                        drop_ticks=service_ticks,
                        priority=1.0,
                    )
                )
                ord_idx += 1
        # Add 1-2 corridor/crossing cell blocks that keep map connected + 1 transient robot stall
        corridor_opts = [
            c
            for c in (gmap.corridor_cells or gmap.traversable_cells())
            if c not in {r.start_pos for r in robots}
            and c not in set(pickups)
            and c not in set(drops)
        ]
        if corridor_opts:
            for k in range(min(3, len(corridor_opts))):
                cand = corridor_opts[int(rng.integers(0, len(corridor_opts)))]
                ok, _ = gmap.validate_connectivity({cand})
                if ok:
                    f_start = max(5, min(horizon_ticks - 20, 15 + k * 20))
                    faults.append(
                        FaultSpec(
                            fault_id=f"{world_id}_cblk_{k}",
                            fault_type="cell_block",
                            start_tick=f_start,
                            end_tick=min(horizon_ticks - 2, f_start + 16),
                            target_cell=cand,
                        )
                    )
                    break
        if robots:
            st_r = robots[int(rng.integers(0, len(robots)))].robot_id
            s_t = min(max(4, horizon_ticks // 3), max(4, horizon_ticks - 10))
            faults.append(
                FaultSpec(
                    fault_id=f"{world_id}_rstall_0",
                    fault_type="robot_stall",
                    start_tick=s_t,
                    end_tick=min(horizon_ticks - 1, s_t + 5),
                    target_robot=st_r,
                )
            )

    elif family == "degraded_comms":
        for t in range(0, max(1, horizon_ticks - 12), wave_period):
            for _ in range(orders_per_wave):
                p = pickups[int(rng.integers(0, len(pickups)))]
                d = drops[int(rng.integers(0, len(drops)))]
                orders.append(
                    OrderSpec(
                        order_id=f"{world_id}_ord_{ord_idx:04d}",
                        release_tick=t,
                        pickup_cell=p,
                        drop_cell=d,
                        pickup_ticks=service_ticks,
                        drop_ticks=service_ticks,
                        priority=1.0,
                    )
                )
                ord_idx += 1
        faults.append(
            FaultSpec(
                fault_id=f"{world_id}_comms_0",
                fault_type="comms_degraded",
                start_tick=max(5, warmup_ticks // 2),
                end_tick=max(10, horizon_ticks - 5),
                params={
                    "delay_ticks": 1,
                    "reorder_prob": 0.20,
                    "drop_prob": 0.15,
                    "duplicate_prob": 0.10,
                    "ttl_ticks": 3,
                    "seed": int(seed & 0xFFFFFFFF),
                },
            )
        )

    elif family == "low_load":
        low_period = max(16, wave_period * 2)
        for t in range(0, max(1, horizon_ticks - 12), low_period):
            for _ in range(max(1, n_robots // 4)):
                p = pickups[int(rng.integers(0, len(pickups)))]
                d = drops[int(rng.integers(0, len(drops)))]
                orders.append(
                    OrderSpec(
                        order_id=f"{world_id}_ord_{ord_idx:04d}",
                        release_tick=t,
                        pickup_cell=p,
                        drop_cell=d,
                        pickup_ticks=2,
                        drop_ticks=2,
                        priority=1.0,
                    )
                )
                ord_idx += 1

    # Ensure at least one order exists
    if not orders:
        orders.append(
            OrderSpec(
                order_id=f"{world_id}_ord_0000",
                release_tick=0,
                pickup_cell=pickups[0],
                drop_cell=drops[0],
                pickup_ticks=2,
                drop_ticks=2,
                priority=1.0,
            )
        )

    orders_t = tuple(orders)
    faults_t = tuple(faults)
    sc_hash = compute_scenario_hash(gmap, robots, orders_t, faults_t, horizon_ticks, warmup_ticks, seed)
    return WarehouseScenario(
        world_id=world_id,
        split=split,
        family=family,
        topology=topology,
        load_tier=load_tier,
        grid_map=gmap,
        robots=robots,
        orders=orders_t,
        faults=faults_t,
        horizon_ticks=horizon_ticks,
        warmup_ticks=warmup_ticks,
        seed=seed,
        scenario_hash=sc_hash,
    )


def generate_profile_scenarios(
    profile: str,
    master_seed: int,
    config: Mapping[str, Any] | None = None,
) -> list[WarehouseScenario]:
    """Generate stratified calibration/holdout/extended worlds for `smoke`, `standard`, or `extended`."""
    cfg = dict(config or load_warehouse_config())
    world_cfg = cfg["world"]
    prof_cfg = cfg["profiles"][profile]
    warmup = int(world_cfg.get("warmup_ticks", 20))
    horizon = int(prof_cfg["horizon_ticks"])

    scenarios: list[WarehouseScenario] = []
    if profile == "smoke":
        # 5 deterministic fixtures covering analytical & warehouse families with 4-8 robots
        specs = [
            ("smoke_w00", "holdout", "two_robot_crossing", "crossing_hub", "medium", 16, 4),
            ("smoke_w01", "holdout", "productive_queue", "corridor_aisles", "low", 16, 4),
            ("smoke_w02", "holdout", "single_lane_corridor", "corridor_aisles", "high", 16, 6),
            ("smoke_w03", "holdout", "burst_bottleneck", "burst_depot", "high", 16, 8),
            ("smoke_w04", "holdout", "blocked_cell_or_robot", "crossing_hub", "medium", 16, 6),
        ]
        for wid, sp, fam, topo, tier, gsz, nrob in specs:
            scenarios.append(
                generate_warehouse_scenario(
                    world_id=wid,
                    split=sp,
                    family=fam,
                    topology=topo,
                    load_tier=tier,
                    grid_size=gsz,
                    n_robots=nrob,
                    horizon_ticks=horizon,
                    warmup_ticks=min(warmup, 10),
                    master_seed=master_seed,
                )
            )
        return scenarios

    if profile == "standard":
        cal_n = int(prof_cfg.get("cal_worlds", 18))
        hold_n = int(prof_cfg.get("holdout_worlds", 36))
        robot_opts = [int(x) for x in prof_cfg.get("robots", [8, 16, 32])]
        size_opts = [16, 32, 48]
        # Stratified across all 7 families, 3 topologies, and low/medium/high tiers
        # Holdout guarantees >= 12 high-congestion worlds (1/3rd+)
        tiers_cycle = ("low", "medium", "high")
        for split_name, count in (("calibration", cal_n), ("holdout", hold_n)):
            for i in range(count):
                fam = WAREHOUSE_FAMILIES[i % len(WAREHOUSE_FAMILIES)]
                topo = WAREHOUSE_TOPOLOGIES[i % len(WAREHOUSE_TOPOLOGIES)]
                tier = tiers_cycle[i % 3]
                if fam == "low_load":
                    tier = "low"
                elif fam in ("burst_bottleneck", "single_lane_corridor") and i % 2 == 0:
                    tier = "high"
                nrob = robot_opts[i % len(robot_opts)]
                gsz = size_opts[i % len(size_opts)]
                if gsz == 16 and nrob > 16:
                    gsz = 32
                scenarios.append(
                    generate_warehouse_scenario(
                        world_id=f"std_{split_name[:3]}_{i:02d}",
                        split=split_name,
                        family=fam,
                        topology=topo,
                        load_tier=tier,
                        grid_size=gsz,
                        n_robots=nrob,
                        horizon_ticks=horizon,
                        warmup_ticks=warmup,
                        master_seed=master_seed,
                    )
                )
        return scenarios

    if profile == "extended":
        n_worlds = int(prof_cfg.get("worlds", 60))
        robot_opts = [int(x) for x in prof_cfg.get("robots", [32, 64])]
        size_opts = [32, 48, 64]
        tiers_cycle = ("medium", "high", "high")
        for i in range(n_worlds):
            fam = WAREHOUSE_FAMILIES[i % len(WAREHOUSE_FAMILIES)]
            topo = WAREHOUSE_TOPOLOGIES[(i + 1) % len(WAREHOUSE_TOPOLOGIES)]
            tier = "low" if fam == "low_load" else tiers_cycle[i % 3]
            nrob = robot_opts[i % len(robot_opts)]
            gsz = size_opts[i % len(size_opts)]
            if nrob >= 64 and gsz < 48:
                gsz = 48
            scenarios.append(
                generate_warehouse_scenario(
                    world_id=f"ext_hold_{i:02d}",
                    split="holdout",
                    family=fam,
                    topology=topo,
                    load_tier=tier,
                    grid_size=gsz,
                    n_robots=nrob,
                    horizon_ticks=horizon,
                    warmup_ticks=warmup,
                    master_seed=master_seed,
                )
            )
        return scenarios

    raise ValueError(f"Unknown warehouse profile: {profile!r}")
