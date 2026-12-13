"""Extract or replay a single Qwen4 decision on an isolated pilot GPU."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import uuid


def capture(request):
    """Inside the pinned offline image, with no bank or tracking credentials mounted."""
    import torch
    from vllm import LLM, SamplingParams

    llm = LLM(
        model="/weights/snapshots/" + request["revision"],
        trust_remote_code=True,
        max_model_len=16384,
        max_num_seqs=1,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=False,
        enable_flashinfer_autotune=False,
        kv_cache_dtype="nvfp4",
        attention_config={"indexer_kv_dtype": "fp8"},
        language_model_only=True,
        enforce_eager=True,
    )
    tokenizer = llm.get_tokenizer()
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": request["question"]}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    tokens = tokenizer.encode(prompt, add_special_tokens=False)
    ids = []
    for i in range(len(request["widths"])):
        digit = str(i + 1)
        item = tokenizer.encode(digit, add_special_tokens=False)
        if len(item) != 1 or tokenizer.decode(item) != digit:
            raise ValueError("expected single-token actions")
        ids.extend(item)
    key = hashlib.sha256(prompt.encode()).hexdigest()
    adapter = request.get("adapter")
    if adapter and (adapter["prompt"] != key or adapter["token_ids"] != ids):
        raise ValueError("adapter for a different prompt or tokenizer")

    def install(model):
        original = model.compute_logits
        if adapter:
            with torch.no_grad():
                w = model.language_model.lm_head.weight
                delta = torch.outer(torch.tensor(adapter["b"]), torch.tensor(adapter["a"])).to(w.device)
                w[ids] = (w[ids].float() + delta).to(w.dtype)

        def observe(hidden_states):
            logits = original(hidden_states)
            model.decision = dict(
                hidden=hidden_states[-1].float().tolist(), logits=logits[-1, ids].float().tolist()
            )
            return logits

        model.compute_logits = observe

    llm.apply_model(install)
    answer = llm.generate(
        [{"prompt_token_ids": tokens}],
        SamplingParams(temperature=0, max_tokens=1, allowed_token_ids=ids),
        use_tqdm=False,
    )
    (feature,) = llm.apply_model(lambda model: model.decision)
    choice = ids.index(answer[0].outputs[0].token_ids[0])
    data = feature | dict(
        prompt=key, prompt_tokens=len(tokens), token_ids=ids, greedy=request["widths"][choice]
    )
    print("DECISION " + json.dumps(data, allow_nan=False), flush=True)


def main():
    from .overfit import WIDTHS
    from .runner import cleanup, submission, uuid_for_gpu
    from .service import VLLM, service_args
    from .suite import POLICY, REVISION, read, write

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hub", type=Path, required=True)
    parser.add_argument("--solution", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    src, launch = submission(args.solution)
    options = ", ".join(f"{i + 1} = {n}" for i, n in enumerate(WIDTHS))
    question = (
        "Choose the fastest correct threads per block for this CUDA kernel on a GB300. "
        f"Keep all settings except threads fixed. Launch settings {json.dumps(launch, sort_keys=True)}\n"
        + src.decode()
        + f"\nChoices (digit = threads) {options}. Reply with only one digit."
    )
    meta = dict(
        model=POLICY,
        revision=REVISION,
        source=hashlib.sha256(src).hexdigest(),
        launch=launch,
        widths=list(WIDTHS),
    )
    request = meta | dict(question=question)
    if args.adapter:
        adapter = read(args.adapter)
        if any(adapter[k] != v for k, v in meta.items()):
            raise ValueError("adapter for a different decision")
        request["adapter"] = adapter
    name = "rl-feature-" + uuid.uuid4().hex
    cmd = service_args(args.hub, name, uuid_for_gpu())
    cmd = cmd[: cmd.index("--entrypoint")]
    cmd[cmd.index("-d")] = "-i"
    cmd.extend(
        [
            "-v",
            f"{Path(__file__).resolve()}:/extract.py:ro",
            "-e",
            "VLLM_ENABLE_V1_MULTIPROCESSING=0",
            "--entrypoint",
            "python3",
            VLLM,
            "/extract.py",
            "--worker",
        ]
    )
    try:
        log = subprocess.run(cmd, input=json.dumps(request), stdout=subprocess.PIPE, text=True, timeout=1200)
        lines = log.stdout.splitlines()
        if log.returncode:
            print("\n".join(lines[-15:]), file=sys.stderr)
            log.check_returncode()
        (line,) = [s for s in lines if s.startswith("DECISION ")]
        result = meta | json.loads(line.removeprefix("DECISION ")) | dict(adapted=bool(args.adapter))
        write(args.out, result)
        print("Greedy width", result["greedy"], "prompt tokens", result["prompt_tokens"])
    finally:
        cleanup(name)


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        capture(json.load(sys.stdin))
    else:
        main()
