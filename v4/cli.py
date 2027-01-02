"""Unified cross-platform CLI entrypoint for Brotato AI."""

from __future__ import annotations

import argparse
import os
import sys


def _run_module(module_name: str, args: list[str]) -> int:
    import importlib

    module = importlib.import_module(module_name)
    main_func = getattr(module, "main", None)
    if not callable(main_func):
        print(f"[brotato-ai] Error: module {module_name} does not define main()", file=sys.stderr)
        return 1
    previous_args = sys.argv
    sys.argv = [module_name] + args
    try:
        result = main_func()
        return int(result) if result is not None else 0
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    finally:
        sys.argv = previous_args


COMMANDS = {
    "hall": ("v4.hall", "Train or benchmark a shared movement policy in the Rust arena"),
    "install-mod": ("v4.install_mod", "Install the Godot RL bridge mod into Brotato"),
    "record-human": (
        "v4.record_human_demo",
        "Record manual human gameplay demonstrations with F9 bookmarks",
    ),
    "validate-demo": (
        "v4.validate_human_demo",
        "Validate human demonstration dataset SQLite files",
    ),
    "report-demo": (
        "v4.report_human_demo_quality",
        "Generate demonstration dataset quality report",
    ),
    "train-bc": ("v4.train_event_human_bc", "Train event-based behavioral cloning human model"),
    "train-rl": ("v4.train", "Train PPO reinforcement learning agent"),
    "run-frozen": ("v4.run_frozen", "Run frozen policy evaluation (model, bc, semantic, teacher)"),
    "run-shadow": ("v4.run_frozen", "Alias for run-frozen with shadow human logging"),
    "evaluate-full-run": (
        "v4.evaluate_full_run",
        "Evaluate complete runs with validated outcomes and experiment provenance",
    ),
    "dagger": ("v4.dagger_corrective", "Run offline DAgger review and corrective labeling"),
    "report-shadow": ("v4.report_shadow", "Summarize and compare frozen/shadow evaluation results"),
    "diagnose": ("v4.diagnose_bridge", "Run bridge connectivity diagnostics"),
    "practice": ("v4.practice.train", "Train independent boss and horde policies"),
    "attempt": ("v4.practice.evaluate", "Evaluate one fresh Danger 5 game without retries"),
}
COMMAND_MAP = {name: spec[0] for name, spec in COMMANDS.items()}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="brotato-ai",
        description="Brotato AI V4 unified command-line tool",
    )
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    for name, (_, description) in COMMANDS.items():
        subparsers.add_parser(name, help=description)
    return parser


def main(argv: list[str] | None = None) -> int:
    raw_args = sys.argv[1:] if argv is None else argv
    if not raw_args:
        build_parser().print_help()
        return 0

    command = raw_args[0]
    if command in {"-h", "--help"}:
        build_parser().print_help()
        return 0

    if command not in COMMAND_MAP:
        print(
            f"[brotato-ai] Unknown command: {command!r}. Use --help to list available commands.",
            file=sys.stderr,
        )
        return 1

    module_name = COMMAND_MAP[command]
    if command == "run-shadow":
        previous_mode = os.environ.get("BROTATO_V4_POLICY_MODE")
        os.environ["BROTATO_V4_POLICY_MODE"] = "SHADOW_HUMAN"
        try:
            return _run_module(module_name, raw_args[1:])
        finally:
            if previous_mode is None:
                os.environ.pop("BROTATO_V4_POLICY_MODE", None)
            else:
                os.environ["BROTATO_V4_POLICY_MODE"] = previous_mode
    return _run_module(module_name, raw_args[1:])


if __name__ == "__main__":
    raise SystemExit(main())
