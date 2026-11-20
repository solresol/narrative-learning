from contextlib import closing
import sqlite3

import pytest

from modules.nextgen_budget import BudgetBlocked, Ledger, open_ledger, utc_now
from modules.nextgen_evaluation import summarize
from modules.nextgen_inference import (
    ARMS, OUTPUT_LIMIT, Case, bill_usage, canonical, freeze_rule, read_cohort, read_prediction,
    request_for, strict_json, strict_label, validate_cohort,
)
from nextgen_inference_benchmark import (
    OpenAITransport, manifest_for, offline_mock, run_requests, schedule,
)


def sample_cases():
    shared = '{"allowed_labels":["A","B"],"examples":[],"rule":"A below 2; B otherwise."}'
    return [Case("synthetic", "private-id-1", "A", ["A", "B"], shared, '{"features":{"x":1}}'),
            Case("synthetic", "private-id-2", "B", ["A", "B"], shared, '{"features":{"x":2}}')]


def make_ledger(requests):
    ledger = Ledger(sqlite3.connect(":memory:"))
    manifest, digest = manifest_for("smoke", requests)
    ledger.start(utc_now().strftime("%Y-%m"), "offline", digest, 0, manifest["reservations_microusd"])
    return ledger


def test_rule_fits_training_only_and_uses_explicit_null_default():
    train = [{"x": {"x": value}, "y": label} for value, label in
             [(1, "A"), (2, "A"), (2, "A"), (3, "B"), (None, "B")]]
    assert freeze_rule(train, ["A", "B"]) == (
        'If feature "x" is a number less than or equal to 2, select "A". '
        'Otherwise, including a null value, select "B".'
    )


def test_same_wire_evidence_and_output_cap():
    case = sample_cases()[0]
    requests = {name: request_for(case, arm) for name, arm in ARMS.items()}
    for payload in requests.values():
        assert payload["input"] == requests["luna-decisions"]["input"]
        assert case.row_id.encode() not in canonical(payload)
    decisions = requests["luna-decisions"]
    response = requests["luna-responses"]
    assert decisions["questions"][0]["instructions"] == response["instructions"]
    assert decisions["questions"][0]["choices"] == [{"value": "A"}, {"value": "B"}]
    assert decisions["prompt_cache_options"] == response["prompt_cache_options"] == {"mode": "explicit"}
    a, b = [requests[name] for name in ("tiny-label", "tiny-rationale")]
    assert a["model"] == b["model"]
    assert a["temperature"] == b["temperature"] == 0
    assert a["max_output_tokens"] == b["max_output_tokens"] == OUTPUT_LIMIT
    assert not a["store"] and not b["store"]


@pytest.mark.parametrize("invalid", [
    '{"label":"a"}', '{"label":true}', '{"label":"A","label":"A"}',
    '{"label":"A","confidence":1}', '```json{"label":"A"}```', '{"label":NaN}',
])
def test_rejects_invalid_labels(invalid):
    with pytest.raises(ValueError):
        strict_label(invalid, ["A", "B"])


def test_rejects_cohort_with_different_digest(tmp_path):
    path = tmp_path / "cohort.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="frozen SHA-256"):
        read_cohort(path)


def test_strict_probability_and_usage_buckets():
    arm = ARMS["luna-decisions"]
    payload = request_for(sample_cases()[0], arm)
    _, raw = offline_mock(arm, canonical(payload))
    response = strict_json(raw)
    response["usage"].update(input_tokens=4000, output_tokens=10, total_tokens=4010,
                             input_tokens_details={"cached_tokens": 1000, "cache_write_tokens": 1000})
    cost = bill_usage(response, arm)
    assert cost["cost_microusd"] == 335
    assert cost["billed_tokens"] == 4000
    assert cost["cache"] == "warm"
    response["answers"][0]["probabilities"][1]["probability"] = .9
    with pytest.raises(ValueError, match="distribution"):
        read_prediction(response, arm, ["A", "B"])
    del response["usage"]["input_tokens_details"]["cache_write_tokens"]
    with pytest.raises(KeyError):
        bill_usage(response, arm)


def test_mock_records_paired_metrics_and_costs():
    rows = sample_cases()
    requests = list(schedule(rows))
    ledger = make_ledger(requests)
    run_requests(requests, ledger, offline_mock)
    results = ledger.results()
    assert len(results) == 8
    assert all(row["ledger_status"] == "settled" for row in results)
    report = summarize(rows, results)["synthetic"]
    assert report["arms"]["luna-decisions"]["classification"] == {
        "balanced_accuracy": .5, "macro_f1": 1 / 3,
    }
    assert report["arms"]["luna-decisions"]["calibration"]["n"] == 2
    assert report["arms"]["tiny-label"]["calibration"] is None
    assert report["arms"]["tiny-rationale"]["performance"]["known_cost_microusd"] > (
        report["arms"]["tiny-label"]["performance"]["known_cost_microusd"])
    assert report["paired"]["luna-decisions vs luna-responses"]["left_minus_right"]["macro_f1"] == 0


def test_unknown_billing_stops_and_retains_reservation_without_retry():
    requests = list(schedule(sample_cases()))
    ledger = make_ledger(requests)
    calls = []

    def missing_usage(arm, payload):
        calls.append(arm)
        return {"http_status": 429}, b'{"error":"rate limited"}'

    with pytest.raises(BudgetBlocked, match="unknown billing"):
        run_requests(requests, ledger, missing_usage)
    assert len(calls) == 1
    result, = ledger.results()
    assert result["ledger_status"] == "unknown"
    assert result["reservation_microusd"] == ARMS["luna-decisions"].reserve
    with pytest.raises(BudgetBlocked, match="unresolved billing"):
        ledger.reserve(1, sample_cases()[0], "tiny-label", 1)


def test_billed_schema_failure_is_settled_before_abort():
    requests = list(schedule(sample_cases()))
    ledger = make_ledger(requests)

    def invalid_output(arm, payload):
        meta, raw = offline_mock(arm, payload)
        response = strict_json(raw)
        response["answers"] = []
        return meta, canonical(response)

    with pytest.raises(BudgetBlocked, match="known cost recorded"):
        run_requests(requests, ledger, invalid_output)
    result, = ledger.results()
    assert result["outcome"] == "invalid_output"
    assert result["ledger_status"] == "settled"
    assert result["cost_microusd"] > 0


def test_monthly_headroom_and_one_launch_only():
    requests = list(schedule(sample_cases()))
    manifest, digest = manifest_for("smoke", requests)
    conn = sqlite3.connect(":memory:")
    ledger = Ledger(conn)
    month = utc_now().strftime("%Y-%m")
    with pytest.raises(BudgetBlocked, match="will not fit"):
        ledger.start(month, "offline", digest, 45_000_000, manifest["reservations_microusd"])
    ledger.start(month, "offline", digest, 0, manifest["reservations_microusd"])
    with pytest.raises(BudgetBlocked, match="already has a ledger"):
        ledger.start(month, "offline", digest, 0, manifest["reservations_microusd"])


def test_crash_after_reservation_survives_reopen(tmp_path):
    path = tmp_path / "private" / "ledger.sqlite3"
    row = sample_cases()[0]
    requests = list(schedule([row]))
    manifest, digest = manifest_for("smoke", requests)
    with closing(open_ledger(path)) as conn:
        ledger = Ledger(conn)
        ledger.start(utc_now().strftime("%Y-%m"), "offline", digest, 0, manifest["reservations_microusd"])
        ledger.reserve(0, row, "luna-decisions", ARMS["luna-decisions"].reserve)
    with closing(open_ledger(path)) as conn:
        ledger = Ledger(conn)
        assert ledger.results()[0]["ledger_status"] == "pending"
        with pytest.raises(BudgetBlocked, match="unresolved billing"):
            ledger.reserve(1, row, "tiny-label", ARMS["tiny-label"].reserve)


def test_transport_uses_exact_decisions_route_and_does_not_follow_redirect(monkeypatch):
    called = []

    class Response:
        status = 307

        def getheader(self, name, default):
            return "https://example.invalid/" if name == "location" else default

        def read(self, limit):
            return b"{}"

        def close(self):
            pass

    class Connection:
        def __init__(self, host, timeout):
            assert host == "api.openai.com"
            assert timeout == 20

        def request(self, method, path, payload, headers):
            called.append((method, path, payload, headers["OpenAI-Project"]))

        def getresponse(self):
            return Response()

        def close(self):
            pass

    monkeypatch.setattr("http.client.HTTPSConnection", Connection)
    transport = OpenAITransport("mock-placeholder", "proj_mock")
    meta, _ = transport(ARMS["luna-decisions"], b"{}")
    assert meta["http_status"] == 307
    assert called == [("POST", "/v1/decisions", b"{}", "proj_mock")]


@pytest.fixture
def scoped_cohort(monkeypatch):
    monkeypatch.setattr("modules.nextgen_inference.TEST_COUNTS", {"espionage": 1, "wisconsin": 1})
    datasets = {}
    for start, (name, split) in enumerate((("espionage", 0), ("wisconsin", 1))):
        partitions = {
            partition: [{"id": f"{start * 3 + offset:064x}", "x": {"measure": 1},
                         "y": "A" if offset == 0 else "B"}]
            for offset, partition in enumerate(("train", "validation", "test"))
        }
        datasets[name] = {"cohort": partitions, "labels": ["A", "B"], "split": split}
    return {"format": 1, "datasets": datasets}


def test_frozen_cohort_accepts_disjoint_scoped_rows(scoped_cohort):
    assert validate_cohort(scoped_cohort) == scoped_cohort["datasets"]


@pytest.mark.parametrize("dataset, partition", [
    ("espionage", "train"), ("espionage", "validation"), ("espionage", "test"),
    ("wisconsin", "train"), ("wisconsin", "validation"), ("wisconsin", "test"),
])
def test_frozen_cohort_rejects_reused_row_id(scoped_cohort, dataset, partition):
    datasets = scoped_cohort["datasets"]
    train = datasets["espionage"]["cohort"]["train"]
    target = datasets[dataset]["cohort"][partition]
    duplicate = dict(target[0], id=train[0]["id"])
    if target is train:
        target.append(duplicate)
    else:
        target[0] = duplicate
    with pytest.raises(ValueError, match="duplicate frozen row ID"):
        validate_cohort(scoped_cohort)


@pytest.mark.parametrize("split", [0, True, "1"])
def test_frozen_cohort_rejects_incorrect_split(scoped_cohort, split):
    scoped_cohort["datasets"]["wisconsin"]["split"] = split
    with pytest.raises(ValueError, match="unexpected frozen split"):
        validate_cohort(scoped_cohort)


def test_report_ignores_result_from_another_dataset():
    rows = sample_cases()
    results = [{"dataset": "elsewhere", "row_id": rows[0].row_id, "arm": "tiny-label",
                "outcome": "label", "ledger_status": "settled", "label": "A"}]
    report = summarize(rows, results)["synthetic"]
    assert report["arms"]["tiny-label"]["outcomes"] == {"unattempted": 2}
