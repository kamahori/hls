"""The single-prompt experiment must use gated train rewards and recoverable policy weights."""

import pytest

from scripts.megakernel_step.v2.rl import overfit as o


def problem():
    feature = dict(
        model=o.POLICY,
        revision=o.REVISION,
        prompt="p",
        token_ids=list(range(8)),
        hidden=[3.0, 4.0],
        logits=[0.0] * 8,
        source="s",
        launch={"threads": 256},
        adapted=False,
        widths=list(o.WIDTHS),
    )
    rows = [
        dict(threads=n, status="passed" if n == 384 else "runtime_error", reward=5e-5 if n == 384 else 0.0)
        for n in o.WIDTHS
    ]
    scores = dict(
        task=o.TASK,
        reward_scheme=o.SCHEME,
        launch_policy="single",
        source="s",
        split="train",
        launch=feature["launch"],
        records=rows,
    )
    return feature, scores


def train(feature, scores):
    metrics = []
    adapter = o.fit(
        feature,
        scores,
        seed=19,
        updates=15,
        batch=64,
        lr=0.5,
        temperature=2.0,
        log=lambda step, values: metrics.append(values),
    )
    return adapter, metrics


def test_overfit_reinforce_and_restore():
    torch = pytest.importorskip("torch")
    feature, scores = problem()
    adapter, history = train(feature, scores)
    assert (adapter, history) == train(feature, scores)
    assert len(history) == 16 and history[0]["policy/pass_probability"] == pytest.approx(1 / 8)
    assert history[-1]["policy/expected_sol"] > 4.5e-5
    assert adapter["greedy"] == 384
    delta = torch.outer(torch.tensor(adapter["b"]), torch.tensor(adapter["a"]))
    logits = torch.tensor(feature["logits"]) + delta @ torch.tensor(feature["hidden"])
    p = (logits / adapter["temperature"]).softmax(0)
    assert p.tolist() == pytest.approx([history[-1][f"threads/{n}"] for n in o.WIDTHS], abs=1e-6)


def test_flat_rewards_cannot_move_policy():
    pytest.importorskip("torch")
    feature, scores = problem()
    for r in scores["records"]:
        r.update(status="passed", reward=5.053496147009602e-5)
    adapter, history = train(feature, scores)
    assert adapter["b"] == [0.0] * 8
    assert all(r["batch/updated"] == 0 and r["batch/reward_std"] == 0 for r in history[1:])
    assert history[-1]["policy/kl_to_base"] == 0


def test_reject_holdout_or_mixed_runs():
    feature, scores = problem()
    for changes in (
        dict(split="test"),
        dict(reward_scheme="old"),
        dict(source="other"),
        dict(launch_policy="sequence"),
        dict(records=scores["records"][::-1]),
        dict(records=[scores["records"][0] | dict(reward=0.1), *scores["records"][1:]]),
    ):
        with pytest.raises(ValueError):
            o.validate(feature, scores | changes)
    with pytest.raises(ValueError):
        o.validate(feature | dict(adapted=True), scores)


def test_replay_updates_only_the_selected_rows(monkeypatch, capsys):
    import json
    import sys
    from types import SimpleNamespace
    from scripts.megakernel_step.v2.rl.feature import capture

    torch = pytest.importorskip("torch")
    tokenizer = SimpleNamespace(
        apply_chat_template=lambda *args, **kwargs: "9",
        encode=lambda digit, **kwargs: [int(digit)],
        decode=lambda ids: str(ids[0]),
    )
    head = torch.nn.Linear(2, 10, bias=False)
    torch.nn.init.zeros_(head.weight)
    model = SimpleNamespace(language_model=SimpleNamespace(lm_head=head), compute_logits=head)
    fake = SimpleNamespace(get_tokenizer=lambda: tokenizer, apply_model=lambda fn: [fn(model)])

    def generate(prompts, params, **kwargs):
        logits = model.compute_logits(torch.tensor([[3.0, 4.0]]))
        choice = int(logits[0, params.allowed_token_ids].argmax())
        return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[params.allowed_token_ids[choice]])])]

    fake.generate = generate
    monkeypatch.setitem(
        sys.modules, "vllm", SimpleNamespace(LLM=lambda **kwargs: fake, SamplingParams=SimpleNamespace)
    )
    request = dict(revision=o.REVISION, question="test", widths=o.WIDTHS)
    capture(request)
    data = json.loads(capsys.readouterr().out.removeprefix("DECISION "))
    feature, scores = problem()
    adapter, _ = train(feature | data, scores)
    model.compute_logits = head
    capture(request | dict(adapter=adapter))
    replay = json.loads(capsys.readouterr().out.removeprefix("DECISION "))
    assert replay["greedy"] == adapter["greedy"]
    assert replay["logits"] == pytest.approx(adapter["b"], abs=1e-5)
    assert torch.count_nonzero(head.weight[[0, 9]]) == 0
