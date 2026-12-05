"""Offline regression checks for the classroom-only Decisions adapter."""

import json
from types import SimpleNamespace

import pytest

from modules import classroom_decisions
from standalone import DatasetRow, DecisionsModelAdapter


@pytest.fixture
def fake_decisions(monkeypatch, tmp_path):
    (tmp_path / ".openai.key").write_text("synthetic-decision-key", encoding="utf-8")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_PROJECT_ID", "synthetic-project")
    requests = []
    response = {
        "model": "gpt-6-luna",
        "answers": [{
            "name": "label", "type": "choice", "choice": "yes",
            "probabilities": [{"value": "yes", "probability": .75},
                              {"value": "no", "probability": .25}],
        }],
    }
    status = {"value": 200}

    class Connection:
        def __init__(self, host, *, timeout):
            assert host == "api.openai.com"
            assert timeout == 30

        def request(self, method, path, body, *, headers):
            assert method == "POST"
            assert path == "/v1/decisions"
            assert headers["Authorization"] == "Bearer synthetic-decision-key"
            assert headers["OpenAI-Project"] == "synthetic-project"
            requests.append(json.loads(body))

        def getresponse(self):
            raw = json.dumps(response).encode()
            return SimpleNamespace(status=status["value"], read=lambda n: raw[:n],
                                   close=lambda: None)

        def close(self):
            pass

    monkeypatch.setattr(classroom_decisions.http.client, "HTTPSConnection", Connection)
    return requests, response, status


def test_local_opening_round_and_ordered_minimal_prediction_input(fake_decisions):
    requests, _, _ = fake_decisions
    engine = DecisionsModelAdapter(["yes", "no"])
    rows = [DatasetRow("first", "sunny", "secret-first-label"),
            DatasetRow("second", "cold", "secret-second-label")]
    assert len(engine.generate("Choose randomly", rows)) == 2
    assert not requests
    assert engine.generate("A rule", rows) == ["yes", "yes"]
    assert [json.loads(req["input"][1]["content"])["features"]["Feature A"]
            for req in requests] == ["first", "second"]
    for req in requests:
        assert req["model"] == "gpt-6-luna"
        assert req["questions"][0]["choices"] == [{"value": "yes"}, {"value": "no"}]
        assert json.loads(req["input"][0]["content"]) == {
            "rule": "A rule", "allowed_labels": ["yes", "no"],
        }
        assert set(json.loads(req["input"][1]["content"])) == {"features"}
        assert "secret-" not in json.dumps(req)


@pytest.mark.parametrize("failure", ["refusal", "wrong_model", "unknown_label", "bad_probs", "http"])
def test_never_replace_failed_decision_with_random_guess(fake_decisions, failure):
    _, response, status = fake_decisions
    if failure == "refusal":
        response["answers"] = [{"name": "label", "type": "refusal"}]
    elif failure == "unknown_label":
        response["answers"][0]["choice"] = "unknown"
    elif failure == "bad_probs":
        response["answers"][0]["probabilities"][0]["probability"] = .5
    elif failure == "http":
        status["value"] = 403
    else:
        response["model"] = "unexpected"
    with pytest.raises(classroom_decisions.DecisionUnavailable):
        DecisionsModelAdapter(["yes", "no"]).generate(
            "A rule", [DatasetRow("first", "sunny", "private")],
        )
