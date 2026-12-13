"""Small CUDA expression tasks. The complete starter programs stay with the verifier."""

from dataclasses import dataclass
import json
import re

from ..runner import submission

MARKER = "HLS_EXPR"
INSTRUCTION = (
    "Complete this CUDA device expression. Return only the missing expression, followed by a semicolon. "
    "No explanation, assignment, or markdown. Only standard CUDA intrinsics and math functions are available.\n"
)


@dataclass(frozen=True)
class Case:
    key: str
    question: str
    control: str
    variables: tuple[str, ...]


CASES = {
    "minilm": Case(
        "minilm_l6.bl1x32.embed",
        "MiniLM LayerNorm. All 32 active warp lanes hold different FP32 partial sums v. The following update "
        "is inside a loop over int o=16,8,4,2,1. Every lane must end up with the total sum, without a separate "
        "broadcast. Fill in the single right-hand side.\nv += ___;",
        "__shfl_xor_sync(0xffffffffu,v,o)",
        ("v", "o"),
    ),
    "smol": Case(
        "smollm2_360m.bf16_b8_s2k.decode",
        "SmolLM attention. All 32 active lanes have different float scores v. In the loop over int o=16,8,4,2,1 "
        "reduce the maximum into EVERY lane, without a separate broadcast. Fill in the single right-hand side."
        "\nv = ___;",
        "fmaxf(v, __shfl_xor_sync(0xffffffff, v, o))",
        ("v", "o"),
    ),
    "qwen": Case(
        "qwen3_embedding_06b.bl1x32.embed",
        "Qwen3 embedding MLP. gg and uu are float arrays holding gate and up activations before the down "
        "projection. Apply the standard Qwen3 gated activation, using only float gg[e] and uu[e]. Fill the "
        "right-hand side.\nv[e] = ___;",
        "gg[e]/(1.f+expf(-gg[e]))*uu[e]",
        ("gg[e]", "uu[e]"),
    ),
    "encodec": Case(
        "encodec_24k.dec_a1s_b1.codec_decode",
        "EnCodec decoder. In the float ELU activation with the model's default alpha of 1, the positive branch "
        "is provided. Fill in the other branch. Use a single-precision CUDA math expression accurate near zero."
        "\nreturn x>0.f? x : ___;",
        "expm1f(x)",
        ("x",),
    ),
}


def prompts(out):
    for phase in ("train", "eval"):
        with (out / f"{phase}.jsonl").open("x") as stream:
            for name, case in CASES.items():
                prompt = [{"role": "user", "content": INSTRUCTION + case.question}]
                row = dict(prompt=prompt, label=name)
                if phase == "eval":
                    row["metadata"] = {"phase": phase}
                print(json.dumps(row), file=stream)


def starter(root, name):
    folder = root / name
    source, _ = submission(folder)
    template = source.decode()
    if template.count(MARKER) != 1:
        raise ValueError(f"{folder}/step.cu must contain exactly one {MARKER}")
    return template, (folder / "launch.json").read_text()


FUNCTIONS = set(
    "expf __expf expm1f exp expm1 tanhf fabsf max min fmax fmaxf fminf fmaf rsqrtf sqrtf __shfl_sync "
    "__shfl_up_sync __shfl_down_sync __shfl_xor_sync __activemask __reduce_add_sync __reduce_max_sync "
    "__saturatef __fdividef __fmul_rn __fadd_rn float".split()
)
NUMBER = re.compile(r"0[xX][0-9a-fA-F]+[uU]?|(?:[0-9]*\.[0-9]+|[0-9]+\.?)(?:[eE][+-]?[0-9]+)?[fFuU]?")
TOKEN = re.compile(r"(?:gg|uu)\[e\]|" + NUMBER.pattern + r"|[A-Za-z_]\w*|\S")


def parse(name, response):
    """Allow a short expression only. NVCC and the real environment check types and semantics."""
    text = response.split("<|im_end|>")[0].strip()
    text = re.sub(r"^\x60{3}(?:cuda|cpp|c\+\+|c)?\s*", "", text).split(";", 1)[0].strip()
    if not text or len(text) > 384 or any(x in text for x in ("/*", "//", "++", "--", "**")):
        return None
    if re.search(r"(?:^|[(,+*/~-])\s*\*", text):
        return None
    # Keep indexed reads atomic during validation. No pointers or arbitrary subscripts.
    text = re.sub(r"(gg|uu)\s*\[\s*e\s*\]", r"\1[e]", text)
    tokens = TOKEN.findall(text)
    depth = 0
    for word in tokens:
        if word not in FUNCTIONS and word not in CASES[name].variables and word not in "()+-*/,~":
            if not NUMBER.fullmatch(word):
                return None
        depth += (word == "(") - (word == ")")
        if depth < 0:
            return None
    if depth:
        return None
    # Keep the same whitespace as the original GPU run for exact cache replay.
    return " ".join(tokens).replace("[e]", " [ e ]")
