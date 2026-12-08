"""Attach a NUWA model configuration to assembled benchmark requests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from build_model_requests import read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--key-slot", type=int, choices=(1, 2), default=1)
    parser.add_argument("--case-id", action="append", help="Repeat to select multiple cases.")
    parser.add_argument("--output-token-limit", type=int, default=6000)
    parser.add_argument("--reasoning-effort")
    parser.add_argument("--thinking-type", choices=("enabled", "disabled"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.output_token_limit <= 0:
        parser.error("--output-token-limit must be positive")
    if args.requests.resolve() == args.out.resolve():
        parser.error("--out must use a different path from --requests")
    requests = read_jsonl(args.requests)
    by_id = {row["case_id"]: row for row in requests}
    if len(by_id) != len(requests):
        parser.error("request IDs must be unique")
    ids = list(dict.fromkeys(args.case_id)) if args.case_id else list(by_id)
    if not ids or any(case_id not in by_id for case_id in ids):
        parser.error("select existing case IDs from a nonempty request file")

    config = {"model": args.model, "key_slot": args.key_slot, "output_token_limit": args.output_token_limit}
    if args.reasoning_effort:
        config["reasoning_effort"] = args.reasoning_effort
    if args.thinking_type:
        config["thinking_type"] = args.thinking_type
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for case_id in ids:
            row = by_id[case_id]
            job = {**row, **config, "prompt_style": row["prompt_version"].rsplit("_", 1)[-1]}
            handle.write(json.dumps(job, ensure_ascii=False) + "\n")
    print(f"Wrote {len(ids)} jobs to {args.out}")


if __name__ == "__main__":
    main()
