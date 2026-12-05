"""Offline coverage of the Narrative Learning rule revision route."""

import asyncio
import json
import sqlite3
from pathlib import Path

import httpx
import openai
import pytest

import llmcall
import standalone


@pytest.fixture
def fake_openai(monkeypatch, tmp_path):
    key = tmp_path / ".openai.key"
    key.write_text("synthetic-key", encoding="utf-8")
    SDK = openai.OpenAI
    requests = []
    body = {
        "id": "chatcmpl-fake",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-6.2-sol",
        "service_tier": "default",
        "choices": [{
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_fake",
                    "type": "function",
                    "function": {
                        "name": "store_replacement_prompt",
                        "arguments": json.dumps({
                            "reasoning": "Fits the synthetic examples",
                            "updated_prompt": "Choose based on the first feature.",
                        }),
                    },
                }],
            },
        }],
        "usage": {
            "prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140,
            "prompt_tokens_details": {"cached_tokens": 20, "cache_write_tokens": 30},
        },
    }

    def handle(request):
        assert request.url.path == "/v1/chat/completions"
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=body)

    def sdk(**kwargs):
        assert kwargs == {"api_key": "synthetic-key", "max_retries": 0}
        return SDK(
            base_url="https://localhost.invalid/v1",
            http_client=httpx.Client(transport=httpx.MockTransport(handle)),
            **kwargs,
        )

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(openai, "OpenAI", sdk)
    return requests, body


def test_sol_dispatch_tool_schema_and_cost(fake_openai):
    requests, _ = fake_openai
    rule, info = llmcall.dispatch_reprompt_prompt("gpt-6.2-sol", "SYNTHETIC INPUT")
    assert rule["updated_prompt"] == "Choose based on the first feature."
    assert json.loads(info) == {
        "model": "gpt-6.2-sol", "input_tokens": 100, "output_tokens": 40,
        "cached_tokens": 20, "cache_write_tokens": 30,
        "cost": pytest.approx((50 * 2 + 20 * .10 + 30 * 2.50 + 40 * 10) / 1_000_000),
    }
    request, = requests
    assert request["model"] == "gpt-6.2-sol"
    assert request["max_completion_tokens"] == 8192
    assert request["parallel_tool_calls"] is False
    assert request["service_tier"] == "default"
    assert request["tool_choice"]["function"]["name"] == "store_replacement_prompt"
    tool = request["tools"][0]["function"]
    assert tool["strict"] is True
    assert set(tool["parameters"]["required"]) == {"reasoning", "updated_prompt"}
    assert tool["parameters"]["additionalProperties"] is False


@pytest.mark.parametrize("failure", ["truncated", "empty", "wrong_tool", "bad_json", "blank", "wrong_model"])
def test_sol_rejects_unusable_tool_response(fake_openai, failure):
    _, body = fake_openai
    choice = body["choices"][0]
    calls = choice["message"]["tool_calls"]
    if failure == "truncated":
        choice["finish_reason"] = "length"
    elif failure == "empty":
        calls.clear()
    elif failure == "wrong_tool":
        calls[0]["function"]["name"] = "store_prediction"
    elif failure == "bad_json":
        calls[0]["function"]["arguments"] = "not json"
    elif failure == "blank":
        calls[0]["function"]["arguments"] = '{"reasoning":"","updated_prompt":"  "}'
    else:
        body["model"] = "gpt-5"
    with pytest.raises(llmcall.MissingUpdatedPrompt):
        llmcall.dispatch_reprompt_prompt("gpt-6.2-sol", "SYNTHETIC INPUT")


def test_sol_missing_cost_buckets_do_not_invent_price(fake_openai):
    _, body = fake_openai
    del body["usage"]["prompt_tokens_details"]["cache_write_tokens"]
    _, info = llmcall.dispatch_reprompt_prompt("gpt-6.2-sol", "SYNTHETIC INPUT")
    assert json.loads(info)["cost"] is None
    assert json.loads(info)["input_tokens"] == 100


def test_sol_long_context_price(fake_openai):
    _, body = fake_openai
    body["usage"]["prompt_tokens"] = 272_001
    body["usage"]["total_tokens"] = 272_041
    _, info = llmcall.dispatch_reprompt_prompt("gpt-6.2-sol", "SYNTHETIC INPUT")
    assert json.loads(info)["cost"] == pytest.approx(
        (2 * (271_951 * 2 + 20 * .10 + 30 * 2.50) + 40 * 15) / 1_000_000
    )


def test_rule_writer_config_is_separate(tmp_path):
    assert standalone.AppConfig.load(None).rule_writer_model == "gpt-6.2-sol"
    cfg = tmp_path / "writer.toml"
    cfg.write_text('rule_writer_model = "random"\n', encoding="utf-8")
    assert standalone.AppConfig.load(cfg).rule_writer_model == "random"
    cfg.write_text('rule_writer_model = "  "\n', encoding="utf-8")
    with pytest.raises(ValueError, match="rule_writer_model"):
        standalone.AppConfig.load(cfg)


def test_tui_rule_revision_from_actual_cli_entry(fake_openai, tmp_path, monkeypatch):
    requests, _ = fake_openai
    source = tmp_path / "data.sqlite"
    fixture = Path(__file__).parent / "tests" / "fixtures" / "hamsters.sql"
    with sqlite3.connect(source) as conn:
        conn.executescript(fixture.read_text(encoding="utf-8"))
    events = []
    original_info = standalone.EventLog.info

    def collect_info(widget, message):
        events.append(message)
        original_info(widget, message)

    monkeypatch.setattr(standalone.EventLog, "info", collect_info)
    decisions = []

    def decide(rule, features, labels):
        decisions.append((rule, features, labels))
        return labels[0]

    monkeypatch.setattr(standalone.classroom_decisions, "predict", decide)
    app = standalone.bootstrap([
        "--dataset", str(source), "--database", str(tmp_path / "results.sqlite"),
    ])
    assert app.model.name == "GPT-6 Luna Decisions"
    # This QA needs the classroom controls, not a rerun of the ML baselines.
    app.baseline_metrics = [standalone.BaselineMetrics("test", 0.5, 0.0)]

    async def drive():
        async with app.run_test(size=(160, 48)) as pilot:
            await pilot.press("space")
            assert app._worker is not None
            await app._worker
            assert requests == [] and decisions == []
            await pilot.press("r")
            assert app.rounds
            app.rounds[-1].examples[0].feature_a = "VALIDATION-ONLY-SECRET"
            await pilot.press("g")
            assert app._worker is not None
            await app._worker
            assert app.prompt_manager.current_prompt == "Choose based on the first feature."
            await pilot.press("space")
            assert app._worker is not None
            await app._worker

    asyncio.run(drive())
    assert len(requests) == 1
    submitted = requests[0]["messages"][1]["content"]
    assert "VALIDATION-ONLY-SECRET" not in submitted
    assert "Validation accuracy" not in submitted
    assert len(decisions) == len(app.dataset)
    assert decisions[0][1] == {
        "Feature A": app.split.train[0].feature_a, "Feature B": app.split.train[0].feature_b,
    }
    assert any("New prompt generated by gpt-6.2-sol" in msg for msg in events)
    assert any("100 input, 40 output tokens" in msg for msg in events)
