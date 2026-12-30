import pytest
import torch
from transformers import AutoModelForCausalLM, GenerationConfig

from engine.engine import DEFAULT_MODEL, Engine
from engine.model import resolve_model


@pytest.fixture(scope="session")
def engine():
    # float32: in bf16, rounding alone can flip a near-tied greedy choice.
    return Engine(max_len=2048, max_batch=6, kv_tokens=8192, dtype=torch.float32)


@pytest.fixture(scope="session")
def hf():
    model = AutoModelForCausalLM.from_pretrained(
        resolve_model(DEFAULT_MODEL), torch_dtype=torch.float32
    ).to("cuda").eval()
    # Qwen ships repetition_penalty=1.1, which would alter even greedy output.
    model.generation_config = GenerationConfig()
    return model
