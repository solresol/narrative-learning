"""Classroom-only Luna Decisions transport; reuse the frozen wire contract."""

from contextlib import closing
from dataclasses import dataclass
import http.client
import os
from pathlib import Path

from modules.nextgen_inference import (
    ARMS, LUNA, canonical, read_prediction, request_for, strict_json,
)

ARM = ARMS["luna-decisions"]
MAX_RESPONSE_BYTES = 262_144


class DecisionUnavailable(Exception):
    """A provider result could not be used as a classroom prediction."""


@dataclass(frozen=True)
class DecisionInput:
    shared: str
    query: str
    labels: list[str]


def predict(rule, features, labels):
    """Send only the current rule, this row's features, and label choices."""
    if (len(labels) < 2 or any(not isinstance(label, str) or not label for label in labels)
            or len(set(labels)) != len(labels)):
        raise DecisionUnavailable("Luna Decisions requires at least two distinct label choices.")
    data = DecisionInput(
        shared=canonical({"rule": rule, "allowed_labels": labels}).decode("utf-8"),
        query=canonical({"features": features}).decode("utf-8"),
        labels=labels,
    )
    try:
        body = canonical(request_for(data, ARM))
    except ValueError as error:
        raise DecisionUnavailable("The rule and row exceed the Decisions request limit.") from error

    try:
        token = (Path.home() / ".openai.key").read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        raise DecisionUnavailable("Luna Decisions needs the existing OpenAI key file.") from None
    if not token:
        raise DecisionUnavailable("The OpenAI key file is empty.")
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json",
               "Accept": "application/json"}
    project = os.getenv("OPENAI_PROJECT_ID")
    if project:
        headers["OpenAI-Project"] = project
    try:
        with closing(http.client.HTTPSConnection("api.openai.com", timeout=30)) as conn:
            conn.request("POST", ARM.endpoint, body, headers=headers)
            with closing(conn.getresponse()) as response:
                if response.status != 200:
                    raise DecisionUnavailable(f"Luna Decisions returned HTTP {response.status}.")
                raw = response.read(MAX_RESPONSE_BYTES + 1)
    except (OSError, http.client.HTTPException, ValueError):
        raise DecisionUnavailable("Luna Decisions could not connect to OpenAI.") from None
    if len(raw) > MAX_RESPONSE_BYTES:
        raise DecisionUnavailable("Luna Decisions returned an oversized result.")
    try:
        result = strict_json(raw)
        if result.get("model") != LUNA:
            raise ValueError("unexpected model")
        decision = read_prediction(result, ARM, labels)
    except (AttributeError, KeyError, ValueError, TypeError, OverflowError):
        raise DecisionUnavailable("Luna Decisions returned an invalid result.") from None
    if decision["outcome"] != "label":
        raise DecisionUnavailable("Luna Decisions declined to label this row.")
    return decision["label"]
