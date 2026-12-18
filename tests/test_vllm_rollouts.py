"""vLLM rollouts against a stand-in for the server's HTTP endpoints, and the KL term."""

import math
from pathlib import Path

import pytest
import torch

from model import vllm_rollouts


@pytest.fixture
def calls(monkeypatch):
    seen = []

    def post(url, body, timeout=600):
        seen.append((url.rsplit("/", 1)[1], body))
        if url.endswith("/completions"):
            return {"choices": [{"token_ids": [5, 6, 99], "finish_reason": "stop"},
                                {"token_ids": [5, 6], "finish_reason": "stop"},
                                {"token_ids": [7, 7, 7], "finish_reason": "length"}]}
        return {}

    monkeypatch.setattr(vllm_rollouts, "post", post)
    return seen


def test_each_new_adapter_replaces_the_last(calls):
    server = vllm_rollouts.Server("http://x:8000/")
    server.use_adapter("step0", Path("/a/step0"))
    server.use_adapter("step1", Path("/a/step1"))
    assert [c[0] for c in calls] == ["load_lora_adapter", "load_lora_adapter", "unload_lora_adapter"]
    assert calls[2][1] == {"lora_name": "step0"} and server.adapter == "step1"


def test_replies_end_with_the_stop_token_unless_cut_off(calls):
    server = vllm_rollouts.Server("http://x:8000")
    server.adapter = "step3"
    [(replies, truncated, logprobs)] = server.sample_many([[1, 2, 3]], 3, 0.7, 50, [99, 98])
    assert replies == [[5, 6, 99], [5, 6, 99], [7, 7, 7]] and truncated == [False, False, True]
    body = calls[0][1]
    assert body["model"] == "step3" and body["prompt"] == [1, 2, 3] and body["n"] == 3
    assert body["return_token_ids"] is True and body["top_k"] == -1 and logprobs == [[], [], []]


def test_k3_is_zero_at_the_reference_and_positive_away_from_it():
    from rl import grpo
    same = torch.tensor([-1.0, -2.0])
    assert torch.allclose(grpo.k3(same, same), torch.zeros(2))
    assert (grpo.k3(same, same - 0.5) > 0).all() and (grpo.k3(same, same + 0.5) > 0).all()


def test_the_api_key_is_sent(monkeypatch):
    sent = {}

    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b"{}"

    def urlopen(request, timeout):
        sent.update(request.headers)
        return Reply()

    monkeypatch.setenv("VLLM_API_KEY", "none")
    monkeypatch.setattr(vllm_rollouts.urllib.request, "urlopen", urlopen)
    vllm_rollouts.post("http://x/v1/load_lora_adapter", {})
    assert sent["Authorization"] == "Bearer none"


def test_batches_go_through_every_pair_once_per_pass():
    from rl import curriculum
    pairs = [{"id": str(i)} for i in range(10)]
    plan = list(curriculum.batches(pairs, 4, 0, 0))
    assert [len(b) for b in plan] == [4, 4, 2]
    assert sorted(p["id"] for b in plan for p in b) == [str(i) for i in range(10)]
    two = list(curriculum.batches(pairs, 4, 0, 6))
    assert len(two) == 6 and sorted(p["id"] for b in two[3:] for p in b) == [str(i) for i in range(10)]


def test_sampling_temperature_is_in_the_scored_log_probabilities():
    from rl import grpo

    class Fixed(torch.nn.Module):
        def forward(self, input_ids):
            logits = torch.tensor([[[2.0, 0.0]] * input_ids.shape[1]])
            return type("Out", (), {"logits": logits})()

        def parameters(self):
            return iter([torch.zeros(1)])

    at_1 = grpo.token_logprobs(Fixed(), [0], [0]).exp().item()
    at_07 = grpo.token_logprobs(Fixed(), [0], [0], 0.7).exp().item()
    assert at_1 == pytest.approx(0.8808, abs=1e-3) and at_07 == pytest.approx(0.9450, abs=1e-3)


def test_group_kinds_and_per_attempt_validity():
    from rl import diagnostics
    from rl.rewards import Reward
    ok = lambda c, q: (Reward(float(c), -(q - c) ** 2, 0.0), {"correct": c, "confidence": q})  # noqa: E731
    cut = (Reward(0.0, 0.0, -2.0), {"correct": None, "confidence": None, "truncated": True})
    assert diagnostics.group_kind([ok(True, 0.9), ok(True, 0.9)]) == "constant"
    assert diagnostics.group_kind([ok(True, 0.9), ok(False, 0.9)]) == "mixed"
    assert diagnostics.group_kind([ok(True, 0.9), ok(True, 0.95)]) == "confidence"
    assert diagnostics.group_kind([ok(True, 0.9), cut]) == "format"
    stats = diagnostics.reply_stats([ok(True, 0.9), cut])
    assert stats["valid"] == 0.5 and stats["correct_per_attempt"] == 0.5
    assert stats["accuracy_valid"] == 1.0 and stats["truncated"] == 0.5 and stats["unreadable"] == 0.0


def test_doubt_rejects_a_confidence_that_is_not_a_bin_midpoint():
    from rl import rewards
    _, read = rewards.score("doubt", '{"reasoning":"x","headline_accuracy":0.72}', "3", True, bins=10)
    assert read["confidence"] is None
    _, read = rewards.score("doubt", '{"reasoning":"x","headline_accuracy":0.75}', "3", True, bins=10)
    assert read["confidence"] == 0.75


def test_a_distribution_summing_to_099_is_accepted():
    from rl import rewards
    assert rewards.verbalized_distribution([0.33, 0.33, 0.33, 0.0], 0).format == 0.0


def test_rlcr_log_score_runs_from_0_to_minus_1():
    from rl import rewards
    assert rewards.rlcr(True, 1.0, rule="log").calibration == pytest.approx(0.0)
    assert rewards.rlcr(True, 0.0, rule="log").calibration == pytest.approx(-1.0)
    assert rewards.rlcr(False, 0.3, rule="log").calibration == pytest.approx(math.log(0.7) / math.log(1000))
    assert rewards.rlcr(True, 0.9).calibration == pytest.approx(-0.01)   # Brier unchanged


def test_curriculum_uses_every_pair_once_keeps_levels_mixed_and_goes_easy_to_hard():
    from rl import curriculum
    pairs = [{"id": str(i)} for i in range(120)]
    level = {str(i): str(i % 4) for i in range(120)}
    difficulty = {str(i): float(i) for i in range(120)}
    ordered = curriculum.order(pairs, difficulty, level, 0)
    assert sorted(p["id"] for p in ordered) == sorted(p["id"] for p in pairs)
    first, last = ordered[:40], ordered[-40:]
    mean = lambda part: sum(difficulty[p["id"]] for p in part) / len(part)  # noqa: E731
    assert mean(first) < mean(last)
    assert {level[p["id"]] for p in first} == {"0", "1", "2", "3"}


def test_difficulty_is_the_surprise_at_jevs_level(monkeypatch, tmp_path):
    from labels import sources
    from rl import curriculum
    monkeypatch.setattr(sources, "outcomes", lambda log: {"a": "3", "b": "0"})
    monkeypatch.setattr(sources, "distributions", lambda log: {
        "a": {"0": 0.1, "3": 0.9}, "b": {"0": 0.1, "3": 0.9}})
    found = curriculum.difficulties(tmp_path, tmp_path)
    assert found["a"] == pytest.approx(-math.log(0.9)) and found["b"] == pytest.approx(-math.log(0.1))


def test_overfull_distribution_is_invalid_in_diagnostics_too():
    from rl import diagnostics, rewards
    reply = '{"headline_accuracy":{"0":0.2,"1":0.2,"2":0.3,"3":0.9}}'
    scored = rewards.score("verbal", reply, "3")
    assert scored[0].format < 0
    stats = diagnostics.reply_stats([scored])
    assert stats["valid"] == stats["correct_per_attempt"] == 0
    assert stats["brier_valid"] is None


def test_empty_training_set_fails_instead_of_looping():
    from rl import curriculum
    with pytest.raises(ValueError, match="training pairs"):
        list(curriculum.batches([], 4, 0, 10))


def test_stratification_preserves_order_within_each_level_and_the_prior():
    from rl import curriculum
    # A sorted curriculum in which all rare examples would otherwise come last.
    pairs = [{"id": i} for i in range(80)]
    outcome = {i: "0" if i < 60 else "1" for i in range(80)}
    ordered = curriculum.stratify(pairs, outcome)
    assert [p["id"] for p in ordered if outcome[p["id"]] == "1"] == list(range(60, 80))
    for plan in ([ordered[i:i+8] for i in range(0, 80, 8)],
                 list(curriculum.batches(pairs, 8, 0, 0, stratify_by=outcome))):
        assert sorted(p["id"] for batch in plan for p in batch) == list(range(80))
        assert all(curriculum.level_counts(batch, outcome) == {"0": 6, "1": 2} for batch in plan)
