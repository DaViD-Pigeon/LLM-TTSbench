"""Run or inspect one-shot benchmark requests from a versioned JSONL manifest."""

import argparse
import fcntl
import hashlib
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import requests

from llm_ttsbench.chat import save
from prompts import GENERATION, TASKS, frame_limits
from utils.manifest import input_signature, load_manifest

from .chat import ChatClient, InvalidAnswer, build_request


def request_digest(body):
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def run_case(client, case, body, folder, mode):
    folder.mkdir(parents=True, exist_ok=True)
    digest = request_digest(body)
    receipt = folder / "response.json"
    route = {
        "endpoint": client.base_url,
        "expected_model": getattr(client, "expected_model", None) or body["model"],
    }
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (folder / "request.json").exists():
            prior = json.loads((folder / "request.json").read_text())
            if request_digest(prior) != digest:
                raise ValueError(f"Request changed for {folder}; select a separate run")
        if receipt.exists():
            prev = json.loads(receipt.read_text())
            if any(prev.get(key) != value for key, value in route.items()):
                raise ValueError(f"Endpoint or expected model changed for {folder}")
            if prev["status"] in {"ok", "invalid_output"}:
                return prev
        save(folder / "request.json", body)
        meta = {
            "id": case["id"],
            "task": case["task"],
            "request_sha256": digest,
            "mode": "generation" if case["task"] in GENERATION else mode,
            "input_sha256": input_signature(case),
            **route,
            "requested_model": body["model"],
        }
        output = folder / "output.txt"
        started = time.monotonic()
        try:
            # A completed answer can be rendered again after an interrupted render.
            captured = folder / "completion.json"
            if captured.is_file() and output.is_file():
                fields = json.loads(captured.read_text())
                if any(fields.get(key) != value for key, value in route.items()):
                    raise ValueError(
                        "The saved completion was produced by a different endpoint or model"
                    )
                answer = output.read_text(encoding="utf-8")
                if fields["output_sha256"] != hashlib.sha256(answer.encode()).hexdigest():
                    raise RuntimeError("Archived output checksum mismatch")
            else:
                result = client.complete(body)
                fields = asdict(result)
                fields.update(route)
                answer = fields.pop("text")
                fields["output_sha256"] = hashlib.sha256(answer.encode()).hexdigest()
                output.write_text(answer, encoding="utf-8")
                save(captured, fields)
            meta.update(fields)
        except InvalidAnswer as exc:
            save(folder / "rejected.json", exc.response)
            meta.update(model=exc.response.get("model"), request_id=exc.response.get("id"))
            meta.update(status="invalid_output", error=str(exc))
        except (requests.RequestException, RuntimeError, ValueError) as exc:
            meta.update(status="transport_error", error=str(exc))
        if "status" not in meta:
            if case["task"] in GENERATION:
                from utils.render import InvalidDrawing, render_program

                try:
                    render_program(
                        answer,
                        folder,
                        frame_limits(case["input"]),
                        speech=case["task"] in {"tts", "instruct_tts", "svs"},
                    )
                except InvalidDrawing as exc:
                    meta.update(status="invalid_output", error=str(exc))
            meta.setdefault("status", "ok")
        meta["elapsed_s"] = round(time.monotonic() - started, 3)
        save(receipt, meta)
        return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("request", "run"))
    p.add_argument("manifest", type=Path)
    p.add_argument("--model", required=True, help="Exact endpoint model ID")
    p.add_argument("--task", action="append", choices=TASKS)
    p.add_argument("--mode", default="text", choices=("text", "png", "matched_png"))
    p.add_argument("--run-dir", type=Path, help="A new directory per model and input condition")
    p.add_argument("--base-url")
    p.add_argument(
        "--expected-model", help="Returned model ID when the request uses a deployment alias"
    )
    p.add_argument("--api-key-env", help="Name of environment variable containing the bearer token")
    p.add_argument("--timeout", type=float, default=480)
    p.add_argument("--no-stream", action="store_true")
    p.add_argument("--reasoning-effort")
    args = p.parse_args()
    if args.command == "run" and not args.run_dir:
        p.error("--run-dir is required for run")
    if args.api_key_env and args.command == "run" and not os.environ.get(args.api_key_env):
        p.error(f"Missing environment variable {args.api_key_env}")
    client = ChatClient(
        args.base_url,
        api_key=os.getenv(args.api_key_env) if args.api_key_env else None,
        timeout=args.timeout,
        stream=not args.no_stream,
        expected_model=args.expected_model,
    )
    if args.command == "run":
        import torch

        torch.set_num_threads(2)
    errors = False
    for case in load_manifest(args.manifest, args.task):
        body = build_request(
            case,
            args.model,
            base=args.manifest.parent,
            mode=args.mode,
            effort=args.reasoning_effort,
        )
        if args.command == "request":
            print(json.dumps(body, ensure_ascii=False))
            continue
        folder = args.run_dir / case["task"] / case["id"]
        result = run_case(client, case, body, folder, args.mode)
        print(case["task"], case["id"], result["status"], flush=True)
        errors |= result["status"] == "transport_error"
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
