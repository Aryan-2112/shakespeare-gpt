"""Write text with a trained model.

    python generate.py
    python generate.py --prompt "ROMEO:" --temperature 0.8 --tokens 500
"""

import argparse

import torch

from model import GPTConfig, build_model
from tokenizer import CharTokenizer


def load(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = build_model(ckpt["kind"], GPTConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    return model.eval(), CharTokenizer(ckpt["chars"])


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="checkpoints/gpt-cpu.pt")
    p.add_argument("--prompt", default="\n", help="text to continue")
    p.add_argument("--tokens", type=int, default=500, help="characters to write")
    p.add_argument("--temperature", type=float, default=0.8,
                   help="lower is safer, higher is wilder")
    p.add_argument("--top-k", type=int, help="only sample from the k likeliest characters")
    p.add_argument("--seed", type=int, help="set this to get the same text every time")
    args = p.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
    if not args.prompt:
        p.error("--prompt cannot be empty")
    model, tokenizer = load(args.ckpt)
    try:
        idx = torch.tensor([tokenizer.encode(args.prompt)])
    except ValueError as error:
        p.error(str(error))
    print(tokenizer.decode(model.generate(idx, args.tokens, args.temperature, args.top_k)[0].tolist()))


if __name__ == "__main__":
    main()
