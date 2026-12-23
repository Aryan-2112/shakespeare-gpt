import math
import sys
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model import GPT, BigramModel, CausalSelfAttention, GPTConfig
from tokenizer import CharTokenizer
from train import evaluate, get_batch

CONFIG = GPTConfig(vocab_size=20, block_size=16, n_layer=2, n_head=4, n_embd=32)


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def test_tokenizer_round_trip_including_hindi():
    text = "To be, or not to be\nनमस्ते दुनिया"
    tok = CharTokenizer.from_text(text)
    assert tok.decode(tok.encode(text)) == text


def test_tokenizer_rejects_unknown_characters():
    with pytest.raises(ValueError):
        CharTokenizer.from_text("abc").encode("abz")


def test_targets_are_inputs_shifted_by_one():
    x, y = get_batch(torch.arange(100), block_size=8, batch_size=4, device="cpu")
    assert torch.equal(y, x + 1)


def test_attention_matches_pytorch():
    attn = CausalSelfAttention(CONFIG)
    x = torch.randn(3, 16, 32)
    q, k, v = (t.view(3, 16, 4, 8).transpose(1, 2) for t in attn.qkv(x).split(32, dim=2))
    expected = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    expected = attn.proj(expected.transpose(1, 2).reshape(3, 16, 32))
    assert torch.allclose(attn(x), expected, atol=1e-6)


def test_model_cannot_see_the_future():
    model = GPT(CONFIG).eval()
    a = torch.randint(20, (1, 16))
    b = a.clone()
    b[:, 10:] = (b[:, 10:] + 1) % 20  # change only positions 10 onwards
    logits_a, logits_b = model(a)[0], model(b)[0]
    assert torch.allclose(logits_a[:, :10], logits_b[:, :10], atol=1e-6)
    assert not torch.allclose(logits_a[:, 10:], logits_b[:, 10:], atol=1e-3)


def test_untrained_loss_is_a_uniform_guess():
    x, y = torch.randint(20, (32, 16)), torch.randint(20, (32, 16))
    assert GPT(CONFIG)(x, y)[1].item() == pytest.approx(math.log(20), abs=0.15)


def test_gpt_can_overfit_one_batch():
    model = GPT(CONFIG)
    x, y = torch.randint(20, (4, 16)), torch.randint(20, (4, 16))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(300):
        loss = model(x, y)[1]
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.1


@pytest.mark.parametrize("cls", [GPT, BigramModel])
def test_generate_goes_past_the_context_window(cls):
    start = torch.randint(20, (2, 3))
    out = cls(CONFIG).eval().generate(start, max_new_tokens=30, top_k=5)
    assert out.shape == (2, 33)
    assert torch.equal(out[:, :3], start)
    assert out.max() < 20


def test_evaluate_is_deterministic():
    model, data = GPT(CONFIG), torch.randint(20, (500,))
    assert evaluate(model, data, 16, "cpu") == evaluate(model, data, 16, "cpu")
