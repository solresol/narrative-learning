"""Freeze matched inputs and encode or decode the benchmark's OpenAI requests."""

from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING
from hashlib import sha256
from math import isclose, isfinite
import json
import re


COHORT_SHA256 = "395538405a26aa036d7e31056680187f739bf7d485910bd2a0bdc09690e0a31f"
SYNTHETIC = ("espionage", "potions", "timetravel_insurance")
TEST_COUNTS = dict(zip(
    ("espionage", "potions", "timetravel_insurance", "titanic", "wisconsin", "southgermancredit"),
    (20, 20, 20, 51, 66, 113),
))
QUESTION = "Apply the supplied rule to the query features and select one allowed label."
PAYLOAD_LIMIT = 24_576
OUTPUT_LIMIT = 96
LUNA = "gpt-6-luna"
MINI = "gpt-4o-mini-2024-07-18"


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def fingerprint(value):
    return sha256(canonical(value)).hexdigest()


def strict_json(payload):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate JSON key")
        return result

    def reject(constant):
        raise ValueError("non-finite JSON number")

    return json.loads(payload, object_pairs_hook=unique, parse_constant=reject)


@dataclass(frozen=True)
class Arm:
    model: str
    endpoint: str
    rationale: bool = False

    @property
    def decisions(self):
        return self.endpoint == "/v1/decisions"

    @property
    def reserve(self):
        # Microusd equals tokens times dollars per million tokens. Cover the
        # full documented model input limit, long-context and cache-write rates.
        # The client's byte limit is a separate input constraint.
        if self.model == LUNA:
            return ceil_usd("0.25", 922_000, "0" if self.decisions else "0.75", OUTPUT_LIMIT)
        return ceil_usd("0.15", 128_000, "0.60", OUTPUT_LIMIT)


ARMS = {
    "luna-decisions": Arm(LUNA, "/v1/decisions"),
    "luna-responses": Arm(LUNA, "/v1/responses"),
    "tiny-label": Arm(MINI, "/v1/responses"),
    "tiny-rationale": Arm(MINI, "/v1/responses", rationale=True),
}


def ceil_usd(input_rate, input_tokens, output_rate, output_tokens):
    total = Decimal(input_rate) * input_tokens + Decimal(output_rate) * output_tokens
    return int(total.to_integral_value(rounding=ROUND_CEILING))


def read_cohort(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != COHORT_SHA256:
        raise ValueError("cohort does not match the frozen SHA-256")
    return validate_cohort(strict_json(raw))


def validate_cohort(value):
    datasets = value["datasets"]
    if value["format"] != 1 or set(datasets) != set(TEST_COUNTS):
        raise ValueError("unexpected frozen cohort format")

    used_ids = set()
    for name, data in datasets.items():
        split = data["split"]
        if type(split) is not int or split != (0 if name in SYNTHETIC else 1):
            raise ValueError(f"unexpected frozen split for {name}")
        cohort = data["cohort"]
        if set(cohort) != {"train", "validation", "test"}:
            raise ValueError(f"unexpected frozen partitions for {name}")
        train, validation, test = (cohort[key] for key in ("train", "validation", "test"))
        if not train or len(test) != TEST_COUNTS[name]:
            raise ValueError(f"unexpected frozen partition size for {name}")

        fields = set(train[0]["x"])
        labels = set(data["labels"])
        if len(labels) != 2:
            raise ValueError(f"expected two frozen labels for {name}")
        for row in train + validation + test:
            row_id = row["id"]
            if not isinstance(row_id, str) or not re.fullmatch(r"[0-9a-f]{64}", row_id):
                raise ValueError(f"invalid frozen row ID for {name}")
            if row_id in used_ids:
                raise ValueError(f"duplicate frozen row ID in or across datasets and partitions for {name}")
            if set(row["x"]) != fields or row["y"] not in labels:
                raise ValueError(f"invalid frozen row shape for {name}")
            used_ids.add(row_id)
    return datasets


def select_rows(rows, labels, salt, per_class):
    selected = []
    for label in labels:
        ranked = sorted((row for row in rows if row["y"] == label),
                        key=lambda row: fingerprint([salt, row["id"]]))
        if len(ranked) < per_class:
            raise ValueError("cohort is too small for the stratified stage")
        selected.extend(ranked[:per_class])
    return selected


def freeze_rule(train, labels):
    """Fit one transparent decision node using the training partition only."""
    totals = Counter(row["y"] for row in train)
    best_score = -1
    best_rule = None
    for field in sorted(train[0]["x"]):
        groups = {}
        for row in train:
            value = row["x"][field]
            groups.setdefault(value, Counter())[row["y"]] += 1
        observed = [value for value in groups if value is not None]
        numeric = bool(observed) and all(type(value) in (int, float) for value in observed)
        left = Counter()
        for value in sorted(observed, key=None if numeric else canonical):
            left = left + groups[value] if numeric else groups[value]
            for yes, no in (labels, list(reversed(labels))):
                score = left[yes] * totals[no] + (totals[no] - left[no]) * totals[yes]
                if score > best_score:
                    best_score = score
                    op = "is a number less than or equal to" if numeric else "equals"
                    best_rule = (f"If feature {canonical(field).decode()} {op} "
                                 f"{canonical(value).decode()}, select {canonical(yes).decode()}. "
                                 f"Otherwise, including a null value, select {canonical(no).decode()}.")
    if best_rule is None:
        raise ValueError("no non-null predicate candidates")
    return best_rule


@dataclass(frozen=True)
class Case:
    dataset: str
    row_id: str
    truth: str
    labels: list[str]
    shared: str
    query: str


def cases(datasets, stage):
    names = SYNTHETIC if stage == "smoke" else TEST_COUNTS
    output = []
    for name in names:
        data = datasets[name]
        labels = data["labels"]
        train, test = (data["cohort"][key] for key in ("train", "test"))
        examples = select_rows(train, labels, f"nextgen-v1/{name}/examples", 2)
        shared = canonical({
            "rule": freeze_rule(train, labels),
            "examples": [{"features": row["x"], "label": row["y"]} for row in examples],
            "allowed_labels": labels,
        }).decode()
        per_class = {"smoke": 1, "matched": 2}.get(stage)
        selected = (select_rows(test, labels, f"nextgen-v1/{name}/smoke", per_class)
                    if per_class else test)
        output.extend(Case(name, row["id"], row["y"], labels, shared,
                           canonical({"features": row["x"]}).decode()) for row in selected)
    return sorted(output, key=lambda case: fingerprint(["nextgen-v1/order", case.row_id]))


def messages_for(case):
    return [{"role": "user", "content": case.shared},
            {"role": "user", "content": case.query}]


def request_for(case, arm):
    messages = messages_for(case)
    body = {"model": arm.model, "input": messages}
    if arm.model == LUNA:
        body["prompt_cache_options"] = {"mode": "explicit"}  # No marked breakpoint.
    if arm.decisions:
        body["questions"] = [{
            "type": "choice", "name": "label", "instructions": QUESTION,
            "choices": [{"value": label} for label in case.labels],
        }]
    else:
        properties = {"label": {"type": "string", "enum": case.labels}}
        instructions = QUESTION
        if arm.rationale:
            properties["explanation"] = {"type": "string"}
            instructions += " Include one short sentence identifying the rule condition used."
        body.update(
            instructions=instructions, max_output_tokens=OUTPUT_LIMIT, service_tier="default",
            store=False,
            text={"format": {"type": "json_schema", "name": "prediction", "strict": True,
                             "schema": {"type": "object", "properties": properties,
                                        "required": list(properties), "additionalProperties": False}}},
        )
        if arm.model == LUNA:
            body["reasoning"] = {"effort": "none"}
        else:
            body["temperature"] = 0
    if len(canonical(body)) > PAYLOAD_LIMIT:
        raise ValueError("matched request exceeds the byte limit; freeze a new design before retrying")
    return body


def strict_label(text, labels, rationale=False):
    """Shared client validation for JSON-schema, JSON-mode and plain-text arms."""
    result = strict_json(text)
    expected = {"label", "explanation"} if rationale else {"label"}
    if not isinstance(result, dict) or set(result) != expected or result["label"] not in labels:
        raise ValueError("invalid label payload")
    if rationale:
        explanation = result["explanation"]
        if not isinstance(explanation, str) or not explanation.strip() or len(explanation) > 400:
            raise ValueError("invalid explanation")
    return result["label"]


def read_prediction(body, arm, labels):
    if arm.decisions:
        answer, = body["answers"]
        if answer["name"] != "label":
            raise ValueError("wrong answer name")
        if answer["type"] == "refusal":
            return {"outcome": "abstention"}
        label = answer["choice"]
        if answer["type"] != "choice" or label not in labels:
            raise ValueError("invalid answer choice")
        scores = {}
        for option in answer["probabilities"]:
            value, probability = option["value"], option["probability"]
            if (value not in labels or value in scores or type(probability) not in (float, int)
                    or not isfinite(probability) or not 0 <= probability <= 1):
                raise ValueError("invalid probability entry")
            scores[value] = probability
        if set(scores) != set(labels) or not isclose(sum(scores.values()), 1, abs_tol=1e-6):
            raise ValueError("invalid probability distribution")
        return {"outcome": "label", "label": label, "probabilities": scores}

    if body.get("status") == "incomplete":
        reason = (body.get("incomplete_details") or {}).get("reason")
        return {"outcome": "abstention" if reason == "content_filter" else "incomplete"}
    if body.get("status") != "completed":
        return {"outcome": "provider_failure"}
    messages = [item for item in body["output"] if item["type"] == "message"]
    message, = messages
    if message["role"] != "assistant" or message["status"] != "completed":
        raise ValueError("invalid output message")
    part, = message["content"]
    if part["type"] == "refusal":
        return {"outcome": "abstention"}
    if part["type"] != "output_text":
        raise ValueError("invalid output part")
    return {"outcome": "label", "label": strict_label(part["text"], labels, arm.rationale)}


def bill_usage(body, arm):
    """Use the documented usage buckets. Unknown accounting halts the run."""
    if body["model"] != arm.model:
        raise ValueError("returned model does not match the frozen model")
    if not arm.decisions and body.get("service_tier") != "default":
        raise ValueError("unexpected Responses processing tier")
    usage = body["usage"]
    input_tokens, output_tokens = usage["input_tokens"], usage["output_tokens"]
    details = usage["input_tokens_details"]
    cached = details["cached_tokens"]
    # Cache-write billing is absent from the GPT-4o mini price schedule.
    writes = details["cache_write_tokens"] if arm.model == LUNA else details.get("cache_write_tokens", 0)
    total = usage["total_tokens"]
    for count in (input_tokens, output_tokens, cached, writes, total):
        if type(count) is not int or count < 0:
            raise ValueError("invalid token usage")
    if (input_tokens == 0 or cached + writes > input_tokens or total != input_tokens + output_tokens
            or input_tokens > (922_000 if arm.model == LUNA else 128_000)
            or (not arm.decisions and output_tokens > OUTPUT_LIMIT)
            or (arm.model == MINI and writes)):
        raise ValueError("inconsistent token usage")

    if arm.model == LUNA:
        input_multiplier = 2 if input_tokens > 272_000 else 1
        read, write, fresh = Decimal(".01"), Decimal(".125"), Decimal(".10")
        output = Decimal("0") if arm.decisions else Decimal(".75" if input_multiplier == 2 else ".50")
    else:
        input_multiplier = 1
        read, write, fresh, output = map(Decimal, (".075", "0", ".15", ".60"))
    cost = input_multiplier * (cached * read + writes * write + (input_tokens - cached - writes) * fresh)
    cost += output_tokens * output
    return {
        "input_tokens": input_tokens, "output_tokens": output_tokens,
        "cached_tokens": cached, "cache_write_tokens": writes,
        "billed_tokens": input_tokens + (0 if arm.decisions else output_tokens),
        "cost_microusd": int(cost.to_integral_value(rounding=ROUND_CEILING)),
        "cache": "warm" if cached else "cold",
    }
