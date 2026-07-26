#!/usr/bin/env python3
"""CLI entrypoint for the OR elicitation prototype."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running without install when repo root is on PYTHONPATH
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from elicitation.harness import (
    DEFAULT_TRANSCRIPT_DIR,
    result_to_json,
    run_episode,
    verify_ground_truth,
    write_episode_transcript,
)
from elicitation.instance_loader import DEFAULT_DATA_ROOT, list_instances, load_instance
from elicitation.schema import FaultType, Persona


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a multi-agent OR elicitation episode"
    )
    parser.add_argument(
        "--instance",
        default="knapsack_01",
        help="Instance id under data/instances/",
    )
    parser.add_argument(
        "--fault",
        default=None,
        choices=[f.value for f in FaultType],
        help="DRIFT cooperative-breakdown fault (default: instance meta)",
    )
    parser.add_argument(
        "--persona",
        default=None,
        choices=[p.value for p in Persona],
        help="User-simulator persona (default: instance meta)",
    )
    parser.add_argument(
        "--eliciting-agent",
        default="eliciting_agents.reference_agent:ReferenceAgent",
        help="Eliciting agent class as module.path:ClassName",
    )
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Path to instances directory",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Load instance and verify ground-truth CP-SAT model; no LLM calls",
    )
    parser.add_argument(
        "--list-instances",
        action="store_true",
        help="List available instance ids and exit",
    )
    parser.add_argument(
        "--transcript-dir",
        type=Path,
        default=DEFAULT_TRANSCRIPT_DIR,
        help="Directory for episode transcript JSON (default: data/transcripts)",
    )
    parser.add_argument(
        "--no-transcript",
        action="store_true",
        help="Do not write episode transcript JSON to disk",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_instances:
        for instance_id in list_instances(args.data_root):
            print(instance_id)
        return 0

    instance = load_instance(args.instance, data_root=args.data_root)
    if args.verify_only:
        verify_ground_truth(instance)
        print(
            f"OK {instance.meta.id}: expected_objective="
            f"{instance.ground_truth.expected_objective}"
        )
        return 0

    fault = args.fault or instance.meta.default_fault.value
    persona = args.persona or instance.meta.default_persona.value
    result = run_episode(
        instance_id=args.instance,
        fault=fault,
        persona=persona,
        eliciting_agent_path=args.eliciting_agent,
        max_turns=args.max_turns,
        data_root=args.data_root,
    )
    if not args.no_transcript:
        path = write_episode_transcript(result, args.transcript_dir)
        print(f"Wrote transcript: {path}", file=sys.stderr)
    print(result_to_json(result))
    return 0 if result.score.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
