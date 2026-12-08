"""Run prepared audio-understanding jobs against the Nuwa chat-completions gateway."""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import errno
import fcntl
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import socket
import sys
import termios
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, quote_plus
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener, getproxies, proxy_bypass


ENDPOINT = "https://api.nuwaapi.com/v1/chat/completions"
HOST = "api.nuwaapi.com"
BODY_LIMIT = 1_048_576
IDENTITY_FIELDS = (
    "model", "key_slot", "prompt_style", "case_id", "representation",
    "prompt_version", "representation_version",
)
SENSITIVE_FIELDS = {"authorization", "api_key", "apikey", "access_token", "refresh_token", "secret"}
PRE_CONNECTION_ERRNOS = {errno.ECONNREFUSED, errno.ENETUNREACH, errno.EHOSTUNREACH, errno.EADDRNOTAVAIL}


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def read_credentials() -> tuple[str, str]:
    if sys.stdin.isatty():
        fd = sys.stdin.fileno()
        original = termios.tcgetattr(fd)
        hidden = original.copy()
        hidden[3] &= ~(termios.ECHO | termios.ECHONL)
        termios.tcsetattr(fd, termios.TCSANOW, hidden)
        try:
            print("Waiting for two credential lines", flush=True)
            values = tuple(sys.stdin.readline().strip() for _ in range(2))
        finally:
            termios.tcsetattr(fd, termios.TCSANOW, original)
    else:
        values = (os.environ.get("NUWA_API_KEY_1", ""), os.environ.get("NUWA_API_KEY_2", ""))
    if any(not value or any(ord(char) < 33 or ord(char) > 126 for char in value) for value in values):
        raise ValueError("Provide two credentials through the terminal or NUWA_API_KEY_1 and NUWA_API_KEY_2.")
    return values


def compact_json(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def prepare_job(row: dict, jobs_directory: Path) -> tuple[dict, bytes]:
    metadata = {name: row[name] for name in IDENTITY_FIELDS}
    if type(metadata["key_slot"]) is not int or metadata["key_slot"] not in (1, 2):
        raise ValueError("key_slot must be 1 or 2")
    for name, value in metadata.items():
        if name != "key_slot" and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{name} must be a nonempty string")
    system_text, user_text = row["system_text"], row["user_text"]
    if not isinstance(system_text, str) or not isinstance(user_text, str):
        raise ValueError("system_text and user_text must be strings")

    if metadata["representation"] == "image":
        path = Path(row["image_path"])
        if not path.is_absolute() and not path.is_file():
            path = jobs_directory / path
        image = path.read_bytes()
        if not image.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("image_path must refer to a PNG")
        encoded = base64.b64encode(image).decode("ascii")
        user_content = [
            {"type": "text", "text": user_text},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}},
        ]
    elif metadata["representation"] == "text":
        user_content = user_text
    else:
        raise ValueError("representation must be text or image")

    is_music = row.get("task") == "music_transcription" or metadata["case_id"].upper().startswith("MUSIC_TRANSCRIPTION")
    output_limit = row.get("output_token_limit", 2500 if is_music else 1800)
    if type(output_limit) is not int or output_limit <= 0:
        raise ValueError("output_token_limit must be a positive integer")
    model = metadata["model"]
    model_slug = model.lower().rsplit("/", 1)[-1]
    limit_field = "max_completion_tokens" if model_slug.startswith("gpt") else "max_tokens"
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system_text}, {"role": "user", "content": user_content}],
        "stream": False,
        limit_field: output_limit,
    }
    if "reasoning_effort" in row:
        effort = row["reasoning_effort"]
        if not isinstance(effort, str) or not effort.strip():
            raise ValueError("reasoning_effort must be a nonempty string")
        payload["reasoning_effort"] = effort
    if "thinking_type" in row:
        thinking_type = row["thinking_type"]
        if thinking_type not in ("enabled", "disabled"):
            raise ValueError("thinking_type must be enabled or disabled")
        payload["thinking"] = {"type": thinking_type}
    body = compact_json(payload).encode("utf-8")
    digest = hashlib.sha256(compact_json(metadata).encode("utf-8") + b"\n" + body).hexdigest()
    return {**metadata, "request_digest": digest}, body


def load_jobs(path: Path, completed: set[str]) -> list[tuple[dict, bytes]]:
    jobs = []
    seen = set(completed)
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                metadata, body = prepare_job(row, path.parent)
            except (KeyError, TypeError, ValueError, OSError):
                raise ValueError(f"Invalid job or unreadable PNG on line {line_number}.") from None
            digest = metadata["request_digest"]
            if digest not in seen:
                jobs.append((metadata, body))
                seen.add(digest)
    return jobs


def redact_text(value: str, secrets: tuple[str, ...]) -> str:
    for secret in secrets:
        value = value.replace(secret, "[REDACTED]")
    return value


def redaction_values(credentials: tuple[str, str]) -> tuple[str, ...]:
    variants = set(credentials)
    for credential in credentials:
        variants.update((
            json.dumps(credential)[1:-1], quote(credential, safe=""), quote_plus(credential, safe=""),
            base64.b64encode(credential.encode()).decode("ascii"),
        ))
    return tuple(sorted(variants, key=len, reverse=True))


def redact_json(value, secrets: tuple[str, ...]):
    if isinstance(value, str):
        return redact_text(value, secrets)
    if isinstance(value, list):
        return [redact_json(item, secrets) for item in value]
    if isinstance(value, dict):
        return {
            redact_text(key, secrets): (
                "[REDACTED]" if key.lower().replace("-", "_") in SENSITIVE_FIELDS else redact_json(item, secrets)
            )
            for key, item in value.items()
        }
    return value


def invalid_json_constant(value: str):
    raise ValueError("Nonstandard JSON number")


def response_fields(body: bytes, secrets: tuple[str, ...]) -> tuple[dict, dict]:
    truncated = len(body) > BODY_LIMIT
    text = body.decode("utf-8", errors="replace")
    safe_text = redact_text(text, secrets)
    parsed = {}
    if not truncated:
        try:
            value = json.loads(text, parse_constant=invalid_json_constant)
            safe_value = redact_json(value, secrets)
            if safe_value != value:
                safe_text = json.dumps(safe_value, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
            if isinstance(safe_value, dict):
                parsed = safe_value
        except (ValueError, RecursionError):
            pass

    raw = safe_text.encode("utf-8")
    fields = {
        "raw_response": raw[:BODY_LIMIT].decode("utf-8", errors="ignore"),
        "body_truncated": truncated or len(raw) > BODY_LIMIT,
        "answer_text": None,
        "usage": parsed.get("usage"),
        "finish_reason": None,
        "gateway_model": parsed.get("model"),
    }
    choices = parsed.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        choice = choices[0]
        fields["finish_reason"] = choice.get("finish_reason")
        message = choice.get("message")
        if isinstance(message, dict):
            content = message.get("content")
            if isinstance(content, list):
                content = "".join(
                    block["text"] for block in content
                    if isinstance(block, dict) and block.get("type") in ("text", "output_text")
                    and isinstance(block.get("text"), str)
                )
            if isinstance(content, str):
                fields["answer_text"] = content
    return fields, parsed


def http_error_type(code: int) -> str:
    types = {
        400: "bad_request", 401: "unauthorized", 403: "forbidden", 404: "not_found",
        408: "request_timeout", 413: "payload_too_large", 422: "unprocessable_request", 429: "rate_limited",
    }
    if 300 <= code < 400:
        return "redirect_blocked"
    if 500 <= code < 600:
        return "server_error"
    return types.get(code, "http_error")


def connection_failure(reason: BaseException) -> bool:
    return isinstance(reason, socket.gaierror) or (
        isinstance(reason, OSError) and reason.errno in PRE_CONNECTION_ERRNOS
    )


def transport_error_type(error: BaseException) -> str:
    reason = error.reason if isinstance(error, URLError) else error
    if isinstance(reason, TimeoutError):
        return "timeout"
    if connection_failure(reason):
        return "connection_failure"
    return "transport_error"


def create_openers():
    proxies = getproxies()
    proxy = proxies.get("https") or proxies.get("all")
    direct_opener = build_opener(ProxyHandler({}), NoRedirects())
    if not proxy or proxy_bypass(HOST):
        return None, direct_opener
    return build_opener(ProxyHandler({"https": proxy}), NoRedirects()), direct_opener


def chat_request(body: bytes, credential: str) -> Request:
    return Request(ENDPOINT, data=body, method="POST", headers={
        "Authorization": "Bearer " + credential,
        "Content-Type": "application/json",
        "Accept": "application/json",
    })


def run_job(job, credentials, secrets, timeout, proxy_opener, direct_opener) -> dict:
    metadata, body = job
    credential = credentials[metadata["key_slot"] - 1]
    request = chat_request(body, credential)
    start = time.monotonic()
    result = {
        **metadata, "status": "error", "error_type": None, "http_status": None,
        "answer_text": None, "usage": None, "finish_reason": None, "gateway_model": None,
        "raw_response": None, "body_truncated": False,
        "transport": "proxy" if proxy_opener else "direct",
    }
    limit = BODY_LIMIT + max(map(len, secrets)) + 1
    try:
        if proxy_opener is None:
            response = direct_opener.open(request, timeout=timeout)
        else:
            try:
                response = proxy_opener.open(request, timeout=timeout)
            except URLError as error:
                if not connection_failure(error.reason):
                    raise
                result["transport"] = "direct_after_proxy_connection_failure"
                response = direct_opener.open(chat_request(body, credential), timeout=timeout)
        with response:
            result["http_status"] = response.status
            fields, parsed = response_fields(response.read(limit), secrets)
        result.update(fields)
        if fields["body_truncated"]:
            result["error_type"] = "response_too_large"
        elif parsed.get("error"):
            result["error_type"] = "provider_error"
        elif not fields["answer_text"] or not fields["answer_text"].strip():
            result["error_type"] = "missing_answer" if parsed else "invalid_response"
        else:
            result["status"] = "ok"
    except HTTPError as error:
        result["http_status"] = error.code
        result["error_type"] = http_error_type(error.code)
        try:
            with error:
                fields, _ = response_fields(error.read(limit), secrets)
            result.update(fields)
        except (OSError, HTTPException, ValueError, AttributeError):
            pass
    except (OSError, HTTPException) as error:
        result["error_type"] = transport_error_type(error)
    except Exception:
        result["error_type"] = "response_processing_error"
    result["latency_ms"] = round((time.monotonic() - start) * 1000)
    return redact_json(result, secrets)


def read_completed(handle) -> tuple[set[str], bool]:
    completed = set()
    needs_newline = False
    for line_number, line in enumerate(handle, 1):
        needs_newline = not line.endswith("\n")
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            digest = row["request_digest"]
            if not isinstance(digest, str) or row["status"] not in ("ok", "error"):
                raise ValueError
        except (ValueError, TypeError, KeyError):
            raise ValueError(f"Invalid result on output line {line_number}.") from None
        completed.add(digest)
    return completed, needs_newline


def execute(args) -> None:
    if args.jobs.resolve() == args.out.resolve():
        raise ValueError("Jobs and results must use different files.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another runner has locked this output file.") from None
        handle.seek(0)
        completed, needs_newline = read_completed(handle)
        jobs = load_jobs(args.jobs, completed)
        if not jobs:
            print("No pending jobs.", flush=True)
            return
        credentials = read_credentials()
        secrets = redaction_values(credentials)
        proxy_opener, direct_opener = create_openers()
        if needs_newline:
            handle.write("\n")
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run_job, job, credentials, secrets, args.timeout, proxy_opener, direct_opener) for job in jobs]
            for index, future in enumerate(as_completed(futures), 1):
                result = future.result()
                handle.write(json.dumps(result, ensure_ascii=True, separators=(",", ":"), allow_nan=False) + "\n")
                handle.flush()
                status = result["error_type"] or result["status"]
                message = (
                    f"[{index}/{len(jobs)}] {result['model']} {result['case_id']} "
                    f"{result['representation']} {status} {result['latency_ms']} ms"
                )
                print(" ".join(message.splitlines()), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", required=True, type=Path, help="JSONL with one prepared request per line")
    parser.add_argument("--out", required=True, type=Path, help="Append and resume results in this JSONL")
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--timeout", default=85.0, type=float, help="Socket operation timeout in seconds")
    args = parser.parse_args()
    if args.workers <= 0 or not 0 < args.timeout < float("inf"):
        parser.error("workers and timeout must be positive and finite")
    try:
        execute(args)
    except ValueError as error:
        parser.exit(2, f"{error}\n")
    except OSError:
        parser.exit(2, "Could not read jobs or prepare the results file and runtime.\n")


if __name__ == "__main__":
    main()
