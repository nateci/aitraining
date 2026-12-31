import gc

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from bench.gpu_guard import wait_until_cool
from engine.engine import DEFAULT_MODEL, Engine
from engine.model import resolve_model


def cool_down():
    """A short pause. A laptop can idle above 70 C, so waiting for that could take forever."""
    wait_until_cool(73, timeout=20)


@pytest.fixture(autouse=True)
def cool_gpu():
    cool_down()


@pytest.fixture(scope="session")
def engine():
    # float32: in bf16, rounding alone can flip a near-tied greedy choice.
    return Engine(max_len=2048, max_batch=6, kv_tokens=8192, dtype=torch.float32)


@pytest.fixture(scope="session")
def hf_reference():
    """Function giving Hugging Face's (ids, logits, 100 greedy tokens) for each prompt.

    The model is unloaded before returning, so it never shares the GPU with ours
    when this fixture is requested first.
    """
    def compute(prompts):
        path = resolve_model(DEFAULT_MODEL)
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).to("cuda").eval()
        # Qwen ships repetition_penalty=1.1, which would alter even greedy output.
        model.generation_config = GenerationConfig()
        eos = tok.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"])
        results = []
        for prompt in prompts:
            text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                           tokenize=False, add_generation_prompt=True)
            ids = tok.encode(text)
            x = torch.tensor([ids], device="cuda")
            with torch.inference_mode():
                logits = model(x).logits.cpu()
            out = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=100,
                                 do_sample=False, eos_token_id=eos, pad_token_id=eos[1])
            out = out[0, len(ids):].tolist()
            results.append((ids, logits, out[:-1] if out[-1] in eos else out))
            cool_down()
        del model
        gc.collect()
        torch.cuda.empty_cache()
        return results
    return compute
