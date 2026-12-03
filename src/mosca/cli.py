"""Command-line interface for Mosca_Loca (`mosca` and `python -m mosca`)."""

from __future__ import annotations

from mosca.runtime import configure_threads

# Ensure thread pinning before importing any downstream compute libraries.
configure_threads(1)

import argparse
import importlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NoReturn, Sequence

from mosca.artifacts import write_json
from mosca.doctor import run_doctor
from mosca.runner import (
    STAGE_REGISTRY,
    StageContext,
    compute_dataset_lock_hash,
    compute_upstream_hashes,
    run_pipeline,
)
from mosca.runtime import (
    compute_config_hash,
    find_repo_root,
    get_code_fingerprint,
    load_configs,
)

CLI_EXAMPLES = """Examples:
  mosca doctor --profile smoke
  mosca data fetch --sources flywire-lite
  mosca data inspect --sources flywire-lite
  mosca run --sequence factory,wake,governor,compare --profile smoke --run-id smoke-01
  mosca run --sequence factory,wake,governor,compare --profile standard --run-id std-01 --resume
  mosca compare --run-id std-01
"""


class _MoscaArgumentParser(argparse.ArgumentParser):
    """ArgumentParser returning exit code 1 on invalid CLI arguments per SPEC §5.2."""

    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(1, f"{self.prog}: error: {message}\n")


def _default_run_id() -> str:
    return "macmini-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def build_parser() -> argparse.ArgumentParser:
    parser = _MoscaArgumentParser(
        prog="mosca",
        description="Mosca_Loca connectome prototype evaluation CLI",
        epilog=CLI_EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # mosca doctor
    p_doc = sub.add_parser(
        "doctor",
        help="Probe Mac Mini environment, toolchain, cache, and run determinism check",
    )
    p_doc.add_argument(
        "--profile",
        choices=("smoke", "standard", "extended"),
        default="smoke",
        help="Target evaluation profile (default: smoke)",
    )
    p_doc.add_argument(
        "--offline",
        action="store_true",
        help="Skip network probe and verify offline cache state only",
    )
    p_doc.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output path to write env.json",
    )

    # mosca data
    p_data = sub.add_parser("data", help="Fetch and inspect pinned FlyWire/Zenodo datasets")
    data_sub = p_data.add_subparsers(dest="data_command", required=True)

    p_fetch = data_sub.add_parser("fetch", help="Download pinned raw datasets into content-addressed cache")
    p_fetch.add_argument(
        "--sources",
        choices=("flywire-lite", "zenodo-connections", "all"),
        default="flywire-lite",
        help="Dataset sources to fetch or verify",
    )
    p_fetch.add_argument(
        "--offline",
        action="store_true",
        help="Verify local cache without performing network downloads",
    )

    p_inspect = data_sub.add_parser("inspect", help="Build and audit canonical derived Parquet tables")
    p_inspect.add_argument(
        "--sources",
        choices=("flywire-lite", "zenodo-connections", "all"),
        default="flywire-lite",
        help="Dataset sources to inspect",
    )
    p_inspect.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output path for audit JSON report",
    )

    # mosca run
    p_run = sub.add_parser("run", help="Run sequential evaluation pipeline")
    p_run.add_argument(
        "--sequence",
        default="factory,wake,governor,compare",
        help="Comma-separated stage sequence (factory,wake,governor,compare)",
    )
    p_run.add_argument(
        "--profile",
        choices=("smoke", "standard", "extended"),
        default="smoke",
        help="Runtime sizing profile (default: smoke)",
    )
    p_run.add_argument(
        "--run-id",
        default=None,
        help="Run identifier under runs/<run_id>/ (default: timestamped macmini-<UTC>)",
    )
    p_run.add_argument(
        "--resume",
        action="store_true",
        help="Validate stage checkpoints and resume from first invalid/incomplete stage",
    )
    p_run.add_argument(
        "--offline",
        action="store_true",
        help="Disable automatic data fetch and network checks",
    )
    p_run.add_argument(
        "--enable-local-vlm",
        action="store_true",
        help="Enable guarded local MLX-VLM evaluation in WAKE",
    )
    p_run.add_argument(
        "--inject-fault",
        choices=("factory", "wake", "governor", "compare"),
        default=None,
        help="Simulate a deterministic stage fault for diagnostics/continuation testing",
    )

    # mosca compare
    p_cmp = sub.add_parser("compare", help="Generate final comparative decision report for a run")
    p_cmp.add_argument(
        "--run-id",
        required=True,
        help="Existing run identifier under runs/<run_id>/",
    )
    p_cmp.add_argument(
        "--profile",
        choices=("smoke", "standard", "extended"),
        default=None,
        help="Optional profile override (inferred from pipeline_status.json if present)",
    )

    return parser


def _cmd_doctor(args: argparse.Namespace) -> int:
    report = run_doctor(
        profile=args.profile,
        offline=args.offline,
        out_path=args.out,
    )
    print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.determinism_check_passed else 2


def _cmd_data_fetch(args: argparse.Namespace) -> int:
    try:
        mod = importlib.import_module("mosca.data.fetch")
    except ModuleNotFoundError:
        payload = {
            "execution_status": "blocked",
            "reason": "missing_stage_implementation",
            "module": "mosca.data.fetch",
        }
        print(json.dumps(payload, indent=2))
        return 2

    fn = getattr(mod, "fetch_sources", None) or getattr(mod, "run_fetch", None)
    if not callable(fn):
        payload = {
            "execution_status": "blocked",
            "reason": "missing_stage_implementation",
            "module": "mosca.data.fetch",
        }
        print(json.dumps(payload, indent=2))
        return 2

    result = fn(sources=args.sources, offline=args.offline)
    if isinstance(result, dict):
        print(json.dumps(result, indent=2))
        status = result.get("execution_status", "complete")
        return 0 if status == "complete" else 2
    return 0


def _cmd_data_inspect(args: argparse.Namespace) -> int:
    try:
        mod = importlib.import_module("mosca.data.inspect")
    except ModuleNotFoundError:
        payload = {
            "execution_status": "blocked",
            "reason": "missing_stage_implementation",
            "module": "mosca.data.inspect",
        }
        print(json.dumps(payload, indent=2))
        return 2

    fn = getattr(mod, "inspect_sources", None) or getattr(mod, "run_inspect", None)
    if not callable(fn):
        payload = {
            "execution_status": "blocked",
            "reason": "missing_stage_implementation",
            "module": "mosca.data.inspect",
        }
        print(json.dumps(payload, indent=2))
        return 2

    result = fn(sources=args.sources, out_path=args.out)
    if isinstance(result, dict):
        if args.out is not None and not Path(args.out).exists():
            write_json(args.out, result)
        print(json.dumps(result, indent=2))
        status = result.get("execution_status", "complete")
        return 0 if status == "complete" else 2
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    run_id = args.run_id or _default_run_id()
    exit_code, status = run_pipeline(
        sequence=args.sequence,
        profile=args.profile,
        run_id=run_id,
        resume=args.resume,
        offline=args.offline,
        enable_local_vlm=args.enable_local_vlm,
        inject_fault=args.inject_fault,
    )
    print(json.dumps(status.to_dict(), indent=2))
    return exit_code


def _cmd_compare(args: argparse.Namespace) -> int:
    root = find_repo_root()
    run_dir = root / "runs" / args.run_id
    if not run_dir.is_dir():
        print(
            json.dumps({"error": f"Run directory not found: {run_dir}"}, indent=2),
            file=sys.stderr,
        )
        return 1

    profile = args.profile or "standard"
    ps_path = run_dir / "pipeline_status.json"
    if args.profile is None and ps_path.is_file():
        try:
            ps_data = json.loads(ps_path.read_text(encoding="utf-8"))
            profile = str(ps_data.get("profile", profile))
        except Exception:
            pass

    module_name, folder_name = STAGE_REGISTRY["compare"]
    try:
        mod = importlib.import_module(module_name)
    except ModuleNotFoundError:
        payload = {
            "execution_status": "blocked",
            "reason": "missing_stage_implementation",
            "module": module_name,
        }
        print(json.dumps(payload, indent=2))
        return 2

    run_stage_fn = getattr(mod, "run_stage", None)
    if not callable(run_stage_fn):
        payload = {
            "execution_status": "blocked",
            "reason": "missing_stage_implementation",
            "module": module_name,
        }
        print(json.dumps(payload, indent=2))
        return 2

    configs = load_configs(root / "configs")
    profile_cfg = configs["base"]["profiles"][profile]
    stage_dir = run_dir / folder_name
    stage_dir.mkdir(parents=True, exist_ok=True)
    ctx = StageContext(
        run_id=args.run_id,
        profile=profile,
        stage="compare",
        run_dir=run_dir,
        stage_dir=stage_dir,
        env_dir=run_dir / "00_env",
        repo_root=root,
        configs=configs,
        profile_config=profile_cfg,
        code_sha=get_code_fingerprint(root),
        config_hash=compute_config_hash(configs, profile=profile),
        dataset_lock_hash=compute_dataset_lock_hash(root),
        upstream_hashes=compute_upstream_hashes(run_dir, "compare"),
        master_seed=int(configs["base"]["general"]["master_seed"]),
    )
    res: Any = run_stage_fn(ctx)
    out_dict = res.to_dict() if hasattr(res, "to_dict") else dict(res)
    write_json(stage_dir / "stage.json", out_dict)
    print(json.dumps(out_dict, indent=2))
    return 0 if out_dict.get("execution_status") == "complete" else 2


def main(argv: Sequence[str] | None = None) -> int:
    configure_threads(1)
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "doctor":
        return _cmd_doctor(args)
    if args.command == "data":
        if args.data_command == "fetch":
            return _cmd_data_fetch(args)
        if args.data_command == "inspect":
            return _cmd_data_inspect(args)
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "compare":
        return _cmd_compare(args)

    parser.print_help(sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
