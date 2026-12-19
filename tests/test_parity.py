"""End to end: greedy tokens must equal Hugging Face in fp32. Downloads the 0.5B model."""
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
from bench.bench_hf import hf_greedy, load_hf
from bench.check_parity import compare
from bench.workloads import PARITY_PROMPTS
from mini_engine.engine import MODES
from mini_engine.loader import DEFAULT_MODEL, load_model, load_tokenizer

NEW_TOKENS = 48


@pytest.fixture(scope="module")
def setup():
    tokenizer = load_tokenizer()
    prompts = [tokenizer(text)["input_ids"] for text in PARITY_PROMPTS]
    hf = load_hf(DEFAULT_MODEL, "fp32")
    reference = [hf_greedy(hf, [ids], NEW_TOKENS)[0] for ids in prompts]
    del hf
    return load_model(dtype="fp32"), prompts, reference


@pytest.mark.parametrize("mode", MODES)
def test_matches_hugging_face(setup, mode):
    model, prompts, reference = setup
    assert compare(mode, model, prompts, reference, NEW_TOKENS) == [None] * len(prompts)
