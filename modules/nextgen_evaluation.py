"""Matched benchmark metrics, including attempts with failures and abstentions."""

from collections import Counter, defaultdict
from itertools import combinations
from math import ceil, log
from statistics import mean
import random

from modules.nextgen_inference import ARMS


def classification(truth, predictions, labels):
    recalls, f1s = [], []
    for label in labels:
        tp = sum(y == p == label for y, p in zip(truth, predictions))
        positives = truth.count(label)
        if positives == 0:
            raise ValueError("paired evaluation requires both gold classes")
        recalls.append(tp / positives)
        f1s.append(2 * tp / (positives + predictions.count(label)))
    return {"balanced_accuracy": mean(recalls), "macro_f1": mean(f1s)}


def percentile(values, fraction):
    return sorted(values)[ceil(len(values) * fraction) - 1] if values else None


def performance(attempts):
    latencies = [a["latency_ms"] for a in attempts if "latency_ms" in a]
    token_counts = [a["billed_tokens"] for a in attempts if "billed_tokens" in a]
    costs = [a["cost_microusd"] for a in attempts if "cost_microusd" in a]
    return {
        "attempts": len(attempts), "latency_p50_ms": percentile(latencies, .5),
        "latency_p95_ms": percentile(latencies, .95),
        "known_billed_tokens_mean": mean(token_counts) if token_counts else None,
        "known_billed_tokens_total": sum(token_counts),
        "provider_token_totals": {
            key: sum(a.get(key, 0) for a in attempts)
            for key in ("input_tokens", "output_tokens", "cached_tokens", "cache_write_tokens")
        },
        "known_cost_microusd": sum(costs),
        "known_cost_per_request_microusd": mean(costs) if costs else None,
        "unsettled_attempts": len(attempts) - len(costs),
        "unsettled_reserved_microusd": sum(a["reservation_microusd"] for a in attempts
                                          if "cost_microusd" not in a),
    }


def calibration(truth, attempts):
    scores = [(y, a["probabilities"]) for y, a in zip(truth, attempts) if a and "probabilities" in a]
    if not scores:
        return None
    return {"n": len(scores), "eligible": len(truth),
            "brier_multiclass": mean(sum((p - (label == y)) ** 2 for label, p in probs.items())
                                    for y, probs in scores),
            "log_loss": mean(-log(max(1e-15, probs[y])) for y, probs in scores)}


def paired_result(truth, left, right, labels, bootstrap):
    left_score = classification(truth, left, labels)
    right_score = classification(truth, right, labels)
    delta = {metric: left_score[metric] - right_score[metric] for metric in left_score}
    result = {
        "left_minus_right": delta,
        "left_only_correct": sum(y == a and y != b for y, a, b in zip(truth, left, right)),
        "right_only_correct": sum(y == b and y != a for y, a, b in zip(truth, left, right)),
    }
    if bootstrap:
        rng = random.Random(20261120)
        strata = [[i for i, y in enumerate(truth) if y == label] for label in labels]
        samples = defaultdict(list)
        for _ in range(2000):
            indices = [i for stratum in strata for i in rng.choices(stratum, k=len(stratum))]
            y, a, b = ([vector[i] for i in indices] for vector in (truth, left, right))
            left_draw, right_draw = classification(y, a, labels), classification(y, b, labels)
            for metric in delta:
                samples[metric].append(left_draw[metric] - right_draw[metric])
        result["paired_stratified_bootstrap_95"] = {
            metric: [percentile(draws, .025), percentile(draws, .975)]
            for metric, draws in samples.items()
        }
    return result


def summarize(cases, attempts):
    grouped = defaultdict(list)
    for case in cases:
        grouped[case.dataset].append(case)
    indexed = {(a["dataset"], a["row_id"], a["arm"]): a for a in attempts}
    report = {}
    for dataset, rows in sorted(grouped.items()):
        truth, labels = [row.truth for row in rows], rows[0].labels
        scores = {"rows_per_arm": len(rows), "arms": {}, "paired": {}}
        predictions, complete, attempts_by_arm = {}, set(), {}
        for arm in ARMS:
            matched = [indexed.get((dataset, row.row_id, arm)) for row in rows]
            actual = [a for a in matched if a]
            attempts_by_arm[arm] = matched
            counts = Counter(a["outcome"] if a else "unattempted" for a in matched)
            arm_report = {"outcomes": dict(counts), "coverage": counts["label"] / len(rows),
                          "abstention_rate": counts["abstention"] / len(rows),
                          "failure_rate": (len(actual) - counts["label"] - counts["abstention"]) / len(rows),
                          "performance": performance(actual)}
            arm_report["by_prompt_cache"] = {
                state: performance([a for a in actual if a.get("cache", "unknown") == state])
                for state in ("cold", "warm", "unknown")
            }
            if len(actual) == len(rows) and all(a["ledger_status"] == "settled" for a in actual):
                complete.add(arm)
                predictions[arm] = [a.get("label") for a in actual]
                arm_report["classification"] = classification(truth, predictions[arm], labels)
            arm_report["calibration"] = calibration(truth, matched)
            scores["arms"][arm] = arm_report
        for left, right in combinations(ARMS, 2):
            if {left, right} <= complete:
                paired = paired_result(
                    truth, predictions[left], predictions[right], labels,
                    bootstrap=all(truth.count(label) >= 5 for label in labels),
                )
                paired["mean_left_minus_right_over_pairs"] = {
                    field: mean(a[field] - b[field]
                                for a, b in zip(attempts_by_arm[left], attempts_by_arm[right]))
                    for field in ("cost_microusd", "billed_tokens", "latency_ms")
                }
                scores["paired"][f"{left} vs {right}"] = paired
        report[dataset] = scores
    return report
