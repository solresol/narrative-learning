"""Plan offline, mock, or run the approved Narrative Learning inference smoke slice."""

import argparse
from contextlib import closing
from decimal import Decimal, InvalidOperation
import http.client
import json
from pathlib import Path
import re
import sqlite3
import sys
import time

from modules.nextgen_budget import (
    BudgetBlocked, Ledger, MONTHLY_CAP, SLICE, SLICE_CAP, open_ledger, read_key,
    results_from, state_path, utc_now,
)
from modules.nextgen_evaluation import performance, summarize
from modules.nextgen_inference import (
    ARMS, COHORT_SHA256, LUNA, OUTPUT_LIMIT, PAYLOAD_LIMIT, bill_usage, canonical, cases, fingerprint,
    read_cohort, read_prediction, request_for, strict_json,
)


RESPONSE_LIMIT = 131_072
MIN_REQUEST_INTERVAL_SECONDS = 1.0


def schedule(rows):
    for index, row in enumerate(rows):
        names = list(ARMS)
        offset = index % len(names)
        for name in names[offset:] + names[:offset]:
            yield row, name, request_for(row, ARMS[name])


def manifest_for(stage, requests):
    planned = [{"dataset": row.dataset, "row_id": row.row_id, "arm": name,
                "endpoint": ARMS[name].endpoint, "request_sha256": fingerprint(body),
                "request_bytes": len(canonical(body)), "reserve_microusd": ARMS[name].reserve}
               for row, name, body in requests]
    manifest = {
        "stage": stage, "slice": SLICE if stage == "smoke" else None, "cohort_sha256": COHORT_SHA256,
        "payload_byte_limit": PAYLOAD_LIMIT, "responses_output_token_limit": OUTPUT_LIMIT,
        "slice_cap_microusd": SLICE_CAP, "monthly_cap_microusd": MONTHLY_CAP,
        "reservations_microusd": sum(row["reserve_microusd"] for row in planned),
        "requests": planned,
    }
    return manifest, fingerprint(manifest)


def plan_summary(manifest, digest):
    requests = manifest["requests"]
    return {
        "manifest_sha256": digest,
        **{k: v for k, v in manifest.items() if k != "requests"},
        "attempts": len(requests),
        "max_request_bytes": max(row["request_bytes"] for row in requests),
        "per_arm": {
            name: {"model": arm.model, "endpoint": arm.endpoint,
                   "attempts": sum(row["arm"] == name for row in requests),
                   "reserve_per_attempt_microusd": arm.reserve}
            for name, arm in ARMS.items()
        },
    }


class OpenAITransport:
    def __init__(self, key, project):
        self.headers = {"Authorization": f"Bearer {key}", "OpenAI-Project": project,
                        "Content-Type": "application/json", "Accept": "application/json"}

    def __call__(self, arm, payload):
        with closing(http.client.HTTPSConnection("api.openai.com", timeout=20)) as conn:
            conn.request("POST", arm.endpoint, payload, headers=self.headers)
            with closing(conn.getresponse()) as response:
                request_id = response.getheader("x-request-id", "")
                meta = {"http_status": response.status}
                if re.fullmatch(r"[A-Za-z0-9_-]{1,128}", request_id):
                    meta["request_id"] = request_id
                for unit in ("requests", "tokens"):
                    limit = response.getheader(f"x-ratelimit-limit-{unit}", "")
                    if re.fullmatch(r"[0-9]{1,16}", limit):
                        meta[f"rate_limit_{unit}"] = int(limit)
                raw = response.read(RESPONSE_LIMIT + 1)
        return meta, raw


def offline_mock(arm, payload):
    request = strict_json(payload)
    labels = strict_json(request["input"][0]["content"])["allowed_labels"]
    response = {"model": arm.model, "usage": {
        "input_tokens": 400, "output_tokens": 0 if arm.decisions else (30 if arm.rationale else 8),
        "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
    }}
    usage = response["usage"]
    usage["total_tokens"] = usage["input_tokens"] + usage["output_tokens"]
    if arm.decisions:
        response["answers"] = [{"type": "choice", "name": "label", "choice": labels[0],
                                "probabilities": [{"value": labels[0], "probability": .75},
                                                  {"value": labels[1], "probability": .25}]}]
    else:
        result = {"label": labels[0]}
        if arm.rationale:
            result["explanation"] = "Synthetic mock explanation."
        response.update(status="completed", service_tier="default", output=[{
            "type": "message", "status": "completed", "role": "assistant",
            "content": [{"type": "output_text", "text": canonical(result).decode()}],
        }])
    return {"http_status": 200}, canonical(response)


def run_requests(requests, ledger, transport, min_interval=0):
    next_start = 0
    for ordinal, (row, name, body) in enumerate(requests):
        arm = ARMS[name]
        payload = canonical(body)
        if (remaining := next_start - time.monotonic()) > 0:
            time.sleep(remaining)
        ledger.reserve(ordinal, row, name, arm.reserve)
        started = time.monotonic()
        next_start = started + min_interval
        result = {}
        try:
            meta, raw = transport(arm, payload)
            result.update(meta)
            if meta["http_status"] != 200:
                raise ValueError("non-200 HTTP status")
            if len(raw) > RESPONSE_LIMIT:
                raise ValueError("oversized response")
            response = strict_json(raw)
            usage = bill_usage(response, arm)
        except (OSError, http.client.HTTPException, TypeError, ValueError, KeyError) as error:
            result.update(outcome="accounting_unknown", latency_ms=(time.monotonic() - started) * 1000,
                          error_type=type(error).__name__)
            ledger.finish(ordinal, result)
            status = result.get("http_status", "unknown")
            raise BudgetBlocked(f"attempt {ordinal + 1} has unknown billing (HTTP {status}); "
                                "reservation retained and run stopped") from None

        try:
            prediction = read_prediction(response, arm, row.labels)
        except (TypeError, ValueError, KeyError):
            prediction = {"outcome": "invalid_output"}
        result.update(usage, **prediction, latency_ms=(time.monotonic() - started) * 1000)
        ledger.finish(ordinal, result, usage["cost_microusd"])
        if prediction["outcome"] in ("invalid_output", "provider_failure"):
            raise BudgetBlocked(f"attempt {ordinal + 1} returned {prediction['outcome']}; "
                                "known cost recorded and run stopped")
        if arm.model == LUNA and (usage["cached_tokens"] or usage["cache_write_tokens"]):
            raise BudgetBlocked(f"attempt {ordinal + 1} reported unexpected cache use; "
                                "known cost recorded and run stopped")


def opening_spend(value):
    try:
        amount = Decimal(value) * 1_000_000
        if not amount.is_finite() or not 0 <= amount <= MONTHLY_CAP or amount != int(amount):
            raise ValueError
        return int(amount)
    except (InvalidOperation, ValueError):
        raise argparse.ArgumentTypeError("give known month-to-date USD with at most six decimals") from None


def print_json(value):
    print(json.dumps(value, indent=2, sort_keys=True, allow_nan=False))


def report(rows, attempts):
    return {"datasets": summarize(rows, attempts), "all_attempts": performance(attempts)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["plan", "mock", "paid", "report"])
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--stage", choices=["smoke", "matched", "full"], default="smoke")
    parser.add_argument("--approved-manifest")
    parser.add_argument("--approved-month")
    parser.add_argument("--project-id")
    parser.add_argument("--outside-spend-usd", type=opening_spend)
    parser.add_argument("--key-file", type=Path)
    args = parser.parse_args()

    if args.mode in ("paid", "report") and args.stage != "smoke":
        parser.error("only the synthetic smoke is enabled for a paid launch and its report")
    rows = cases(read_cohort(args.cohort), args.stage)
    requests = list(schedule(rows))
    manifest, digest = manifest_for(args.stage, requests)
    if args.mode == "plan":
        print_json(plan_summary(manifest, digest))
        return
    if args.mode == "report":
        with closing(sqlite3.connect(f"{state_path().as_uri()}?mode=ro", uri=True)) as conn:
            saved_digest = conn.execute("SELECT manifest FROM launch WHERE slice = ?", (SLICE,)).fetchone()
            if saved_digest != (digest,):
                raise BudgetBlocked("ledger manifest does not match this version of the smoke slice")
            print_json(report(rows, results_from(conn)))
        return
    if args.mode == "paid":
        if (args.approved_manifest != digest or args.key_file is None
                or args.approved_month != utc_now().strftime("%Y-%m")
                or args.outside_spend_usd is None
                or not re.fullmatch(r"proj_[A-Za-z0-9_-]+", args.project_id or "")):
            parser.error("paid launch requires the approved digest, current UTC month, dedicated "
                         "project ID, reconciled outside spend, and explicit key file")
        if args.outside_spend_usd + manifest["reservations_microusd"] > MONTHLY_CAP:
            raise BudgetBlocked("insufficient reconciled monthly allowance")
        key = read_key(args.key_file)
        connection = open_ledger(state_path())
        transport = OpenAITransport(key, args.project_id)
        opening = args.outside_spend_usd
    else:
        connection = sqlite3.connect(":memory:")
        transport = offline_mock
        opening = 0

    with closing(connection) as conn:
        ledger = Ledger(conn)
        if args.mode == "mock" and args.stage != "smoke":
            # The full offline evaluation exercises identical wire and usage
            # parsers without using the smoke slice's production ledger.
            attempts = []
            for row, name, body in requests:
                arm = ARMS[name]
                started = time.monotonic()
                _, raw = transport(arm, canonical(body))
                response = strict_json(raw)
                attempts.append({"dataset": row.dataset, "row_id": row.row_id, "arm": name,
                                 "ledger_status": "settled", **bill_usage(response, arm),
                                 **read_prediction(response, arm, row.labels),
                                 "latency_ms": (time.monotonic() - started) * 1000})
        else:
            month = args.approved_month if args.mode == "paid" else utc_now().strftime("%Y-%m")
            ledger.start(month,
                         args.project_id or "offline", digest, opening, manifest["reservations_microusd"])
            min_interval = MIN_REQUEST_INTERVAL_SECONDS if args.mode == "paid" else 0
            run_requests(requests, ledger, transport, min_interval)
            attempts = ledger.results()
        print_json(report(rows, attempts))


if __name__ == "__main__":
    try:
        main()
    except (BudgetBlocked, OSError, ValueError, sqlite3.Error) as exc:
        sys.exit(f"Benchmark stopped: {exc}")
