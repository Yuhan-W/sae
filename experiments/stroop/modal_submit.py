"""Spawn deployed Q2 Stroop Modal functions and inspect recorded calls."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re

import modal

from experiments.stroop.modal_app import APP_NAME, build_stage

DEFAULT_LEDGER = Path(".agent_work/junqi/modal_calls.jsonl")
FUNCTIONS = ("run_stage", "prepare_data", "prefetch", "env_check")


def parse_env(entries: list[str]) -> dict[str, str]:
    """Parse environment entries before stage-specific validation."""
    env = {}
    for entry in entries:
        key, separator, value = entry.partition("=")
        if not separator or "=" in value or not re.fullmatch(r"[A-Z0-9_]+", key):
            raise ValueError(f"Expected KEY=VALUE with an uppercase key: {entry!r}")
        env[key] = value
    return env


def _status(ledger: Path):
    for line in ledger.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        call_id = entry["call_id"]
        try:
            result = modal.FunctionCall.from_id(call_id).get(timeout=0)
        except (TimeoutError, modal.exception.TimeoutError):
            status = "running"
        except Exception as error:
            first_line = str(error).partition("\n")[0]
            status = f"failed {type(error).__name__}: {first_line}"
        else:
            returncode = result.get("returncode", 0) if isinstance(result, dict) else 0
            status = f"ok {returncode}"
        print(f"{call_id} {status}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    spawn = commands.add_parser("spawn")
    spawn.add_argument("function", choices=FUNCTIONS)
    spawn.add_argument("--stage")
    spawn.add_argument("--env", action="extend", nargs="+", default=[], metavar="KEY=VALUE")
    status = commands.add_parser("status")
    for command in (spawn, status):
        command.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    args = parser.parse_args()

    if args.command == "status":
        if not args.ledger.is_file():
            parser.error(f"Ledger does not exist: {args.ledger}")
        _status(args.ledger)
        return

    try:
        env = parse_env(args.env)
        if args.function == "run_stage":
            if args.stage is None:
                raise ValueError("run_stage requires --stage")
            build_stage(args.stage, env)
        elif args.stage is not None or env:
            raise ValueError("--stage and --env apply only to run_stage")
    except ValueError as error:
        parser.error(str(error))

    args.ledger.parent.mkdir(parents=True, exist_ok=True)
    with args.ledger.open("a", encoding="utf-8") as ledger:
        function = modal.Function.from_name(APP_NAME, args.function)
        call = function.spawn(args.stage, env) if args.function == "run_stage" else function.spawn()
        print(call.object_id, flush=True)
        ledger.write(json.dumps({"time": datetime.now(timezone.utc).isoformat(),
                                 "function": args.function, "stage": args.stage,
                                 "env": env, "call_id": call.object_id}) + "\n")


if __name__ == "__main__":
    main()
