"""Warehouse simulator core, planner, telemetry, intervention, and operational oracle (lazy exports)."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORT_MAP: dict[str, str] = {
    # engine
    "ORDER_STATES": "mosca.warehouse.engine",
    "ArbitrationResult": "mosca.warehouse.engine",
    "MovementArbiter": "mosca.warehouse.engine",
    "OrderRuntime": "mosca.warehouse.engine",
    "RejectedProposal": "mosca.warehouse.engine",
    "RobotRuntime": "mosca.warehouse.engine",
    "SimulationInvariantError": "mosca.warehouse.engine",
    "SimulationResult": "mosca.warehouse.engine",
    "WarehouseSimulator": "mosca.warehouse.engine",
    # intervention
    "INTERVENTION_ACTIONS": "mosca.warehouse.intervention",
    "INTERVENTION_LOG_STATES": "mosca.warehouse.intervention",
    "InterventionController": "mosca.warehouse.intervention",
    "InterventionDirective": "mosca.warehouse.intervention",
    "PolicyRecommendation": "mosca.warehouse.intervention",
    # oracle
    "ORACLE_LABELS": "mosca.warehouse.oracle",
    "ORACLE_VERSION": "mosca.warehouse.oracle",
    "OperationalOracle": "mosca.warehouse.oracle",
    "OracleIncident": "mosca.warehouse.oracle",
    # planner
    "ConventionalFleetRecovery": "mosca.warehouse.planner",
    "PlanResult": "mosca.warehouse.planner",
    "RobotPlanInput": "mosca.warehouse.planner",
    "SpaceTimePlanner": "mosca.warehouse.planner",
    "SpaceTimeReservationTable": "mosca.warehouse.planner",
    "StaticDistanceCache": "mosca.warehouse.planner",
    "calibrate_p1_params": "mosca.warehouse.planner",
    # scenario
    "ANALYTICAL_MICRO_MAPS": "mosca.warehouse.scenario",
    "CORRIDOR": "mosca.warehouse.scenario",
    "CROSSING": "mosca.warehouse.scenario",
    "FREE": "mosca.warehouse.scenario",
    "OBSTACLE": "mosca.warehouse.scenario",
    "STATION_DROP": "mosca.warehouse.scenario",
    "STATION_PICKUP": "mosca.warehouse.scenario",
    "WAREHOUSE_FAMILIES": "mosca.warehouse.scenario",
    "WAREHOUSE_TOPOLOGIES": "mosca.warehouse.scenario",
    "CellType": "mosca.warehouse.scenario",
    "Coord": "mosca.warehouse.scenario",
    "FaultSpec": "mosca.warehouse.scenario",
    "GridMap": "mosca.warehouse.scenario",
    "OrderSpec": "mosca.warehouse.scenario",
    "RobotInit": "mosca.warehouse.scenario",
    "WarehouseScenario": "mosca.warehouse.scenario",
    "build_analytical_map": "mosca.warehouse.scenario",
    "build_topology_map": "mosca.warehouse.scenario",
    "compute_scenario_hash": "mosca.warehouse.scenario",
    "generate_profile_scenarios": "mosca.warehouse.scenario",
    "generate_warehouse_scenario": "mosca.warehouse.scenario",
    "load_warehouse_config": "mosca.warehouse.scenario",
    "parse_moving_ai_map": "mosca.warehouse.scenario",
    # telemetry
    "WAREHOUSE_ACTION_TYPES": "mosca.warehouse.telemetry",
    "DegradedCommsChannel": "mosca.warehouse.telemetry",
    "WarehouseObservation": "mosca.warehouse.telemetry",
    "ZoneObservation": "mosca.warehouse.telemetry",
    "observation_to_action_event": "mosca.warehouse.telemetry",
    "zone_observation_to_action_event": "mosca.warehouse.telemetry",
}

__all__ = sorted(_EXPORT_MAP.keys())


def __getattr__(name: str) -> Any:
    mod_name = _EXPORT_MAP.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(mod_name)
    val = getattr(mod, name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
