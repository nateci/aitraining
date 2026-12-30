"""Single-request baseline: this engine against Hugging Face generate().

Both use bf16, SDPA, greedy decoding and a fixed output length. Runs alternate
between the two so that laptop thermal drift affects both equally.
    prefill = time to produce 1 token
    decode  = (N - 1) / (time for N tokens - prefill)

Hugging Face runs in two forms:
    hf        as installed
    hf-fused  with grouped-query heads expanded before attention
PyTorch's Windows builds lack flash attention, and the other fused kernel rejects
grouped heads, so plain `hf` falls back to the slow math kernel. `hf-fused` avoids
that and is the fair comparison; the gap to plain `hf` is mostly a platform quirk.
"""
import argparse
import json
import statistics as st
import time

import torch
import transformers
from transformers import AutoModelForCausalLM, GenerationConfig
from transformers.integrations import sdpa_attention

from engine.engine import DEFAULT_MODEL, Engine
from engine.model import resolve_model
from engine.sampling import SamplingParams


def timed(fn, *args):
    torch.cuda.synchronize()
    t = time.perf_counter()
    fn(*args)
    torch.cuda.synchronize()
    return time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--prompt-lens", type=int, nargs="+", default=[32, 512, 2048])
    ap.add_argument("--new-tokens", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", help="write results as JSON")
    args = ap.parse_args()

    engine = Engine(args.model)
    hf = AutoModelForCausalLM.from_pretrained(
        resolve_model(args.model), torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda").eval()
    hf.generation_config = GenerationConfig(pad_token_id=151643)  # no EOS, no repetition penalty

    def ours(ids, n):
        p = SamplingParams(max_tokens=n, temperature=0, ignore_eos=True)
        assert len(list(engine.generate(ids, p))) == n

    def reference(ids, n):
        x = torch.tensor([ids], device="cuda")
        out = hf.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=n, do_sample=False)
        assert out.shape[1] == len(ids) + n

    def reference_fused(ids, n):
        original = sdpa_attention.use_gqa_in_sdpa
        sdpa_attention.use_gqa_in_sdpa = lambda *a, **k: False
        try:
            reference(ids, n)
        finally:
            sdpa_attention.use_gqa_in_sdpa = original

    systems = {"engine": ours, "hf-fused": reference_fused, "hf": reference}
    text = engine.tokenizer.encode("The history of computing is long and full of surprises. " * 400)
    rows = []
    print(f"{'prompt':>6} {'system':>9} {'prefill ms':>11} {'decode tok/s':>13} {'min-max':>15}")
    for length in args.prompt_lens:
        ids = text[:length]
        assert len(ids) == length
        for fn in systems.values():
            fn(ids, 16)  # warm up
        runs = {name: [] for name in systems}
        for _ in range(args.repeats):
            for name, fn in systems.items():
                prefill = timed(fn, ids, 1)
                total = timed(fn, ids, args.new_tokens)
                runs[name].append((prefill * 1e3, (args.new_tokens - 1) / (total - prefill)))
        for name, r in runs.items():
            prefill, decode = zip(*r)
            rows.append({"prompt_len": length, "system": name, "prefill_ms": prefill, "decode_tok_s": decode})
            spread = f"{min(decode):.1f}-{max(decode):.1f}"
            print(f"{length:>6} {name:>9} {st.median(prefill):>11.1f} {st.median(decode):>13.1f} {spread:>15}")
    if args.out:
        env = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
               "transformers": transformers.__version__, **vars(args)}
        with open(args.out, "w") as f:
            json.dump({"env": env, "results": rows}, f, indent=2)


if __name__ == "__main__":
    main()
