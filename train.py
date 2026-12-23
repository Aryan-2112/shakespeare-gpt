"""Train a character-level language model on a text file.

    python train.py --preset cpu                  # small GPT, for a laptop
    python train.py --preset gpu                  # bigger GPT, for a Colab GPU
    python train.py --model bigram --out runs/bigram
    python train.py --data my_text.txt --out runs/mine
"""

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch

from model import GPTConfig, build_model
from tokenizer import CharTokenizer

PRESETS = {
    "cpu": dict(n_layer=4, n_head=4, n_embd=128, block_size=128, dropout=0.0,
                batch_size=32, steps=5000, lr=2e-3),
    "gpu": dict(n_layer=6, n_head=6, n_embd=384, block_size=256, dropout=0.2,
                batch_size=64, steps=5000, lr=1e-3),
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/input.txt", help="UTF-8 text file")
    p.add_argument("--out", default="runs/gpt", help="folder for checkpoint and log")
    p.add_argument("--model", choices=["gpt", "bigram"], default="gpt")
    p.add_argument("--preset", choices=PRESETS, default="cpu")
    for name, value in PRESETS["cpu"].items():
        p.add_argument("--" + name.replace("_", "-"), type=type(value),
                       help="overrides the preset")
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    args = p.parse_args()
    for name, value in PRESETS[args.preset].items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    return args


def pick_device(name):
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def get_batch(data, block_size, batch_size, device):
    """Random windows of text; the targets are the same windows shifted by one."""
    starts = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[s : s + block_size] for s in starts])
    y = torch.stack([data[s + 1 : s + block_size + 1] for s in starts])
    return x.to(device), y.to(device)


@torch.no_grad()
def evaluate(model, data, block_size, device, batch_size=64):
    """Mean loss over back-to-back windows covering all of `data`.

    Using every window rather than random ones gives the same answer every time.
    """
    model.eval()
    n = (len(data) - 1) // block_size
    xs = data[: n * block_size].view(n, block_size)
    ys = data[1 : n * block_size + 1].view(n, block_size)
    total = 0.0
    for x, y in zip(xs.split(batch_size), ys.split(batch_size)):
        total += model(x.to(device), y.to(device))[1].item() * len(x)
    model.train()
    return total / n


def learning_rate(step, steps, peak):
    """Short linear warmup, then cosine decay to a tenth of the peak."""
    warmup = max(1, min(100, steps // 10))
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    text = Path(args.data).read_text(encoding="utf-8")
    tokenizer = CharTokenizer.from_text(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    split = int(0.9 * len(data))  # the last 10% is never trained on
    train_data, val_data = data[:split], data[split:]
    if len(val_data) <= args.block_size:
        raise SystemExit(
            f"{args.data} is too short: it needs over {10 * (args.block_size + 1)} characters"
        )

    config = GPTConfig(tokenizer.vocab_size, args.block_size, args.n_layer,
                       args.n_head, args.n_embd, args.dropout)
    model = build_model(args.model, config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    print(f"{args.model}: {model.num_params():,} parameters | vocab "
          f"{tokenizer.vocab_size} | {len(train_data):,} train / "
          f"{len(val_data):,} val characters | {device}")

    history, best_val, start = [], float("inf"), time.time()
    for step in range(args.steps + 1):
        if step % args.eval_every == 0 or step == args.steps:
            # A slice of the training text, the same size as the validation text
            train_loss = evaluate(model, train_data[: len(val_data)], args.block_size, device)
            val_loss = evaluate(model, val_data, args.block_size, device)
            seconds = round(time.time() - start, 1)
            history.append(dict(step=step, train=train_loss, val=val_loss, seconds=seconds))
            print(f"step {step:5d} | train {train_loss:.4f} | val {val_loss:.4f} | {seconds:.0f}s",
                  flush=True)
            if val_loss < best_val:  # keep the best model, not the last one
                best_val = val_loss
                torch.save(dict(kind=args.model, config=asdict(config), chars=tokenizer.chars,
                                step=step, val_loss=val_loss, model=model.state_dict()),
                           out / "ckpt.pt")
            log = dict(model=args.model, params=model.num_params(), device=device,
                       args=vars(args), best_val=best_val, history=history)
            (out / "log.json").write_text(json.dumps(log, indent=2))
        if step == args.steps:
            break

        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, args.steps, args.lr)
        _, loss = model(*get_batch(train_data, args.block_size, args.batch_size, device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    print(f"best val loss {best_val:.4f}, saved to {out / 'ckpt.pt'}")


if __name__ == "__main__":
    main()
