# Shakespeare GPT

A small GPT written from scratch in PyTorch. It reads 1 MB of Shakespeare one character at a time and learns to write more of it. Attention, multiple heads, transformer blocks, training and sampling are all written out in plain code, with no `nn.Transformer` or Hugging Face.

The best model (10.8M parameters) reaches a validation loss of **1.470** after training on a Colab GPU. A smaller trained model (816,512 parameters) is included, so you can try it straight after cloning.

```
$ python generate.py --prompt "ROMEO:" --seed 1

ROMEO:
Welcome, my lord.

BRUTUS:
Your punishes content
To hide us like a cup of month.
Worthy friar, I cannot can sat your hate,
The words for a bold tempt in my most castle son:
```

It has picked up the play format, character names, line lengths and most spelling. It does not make sense, which is expected from a model this small.

## Quick start

```bash
git clone https://github.com/Aryan-2112/shakespeare-gpt.git
cd shakespeare-gpt
pip install -r requirements.txt

python generate.py --prompt "JULIET:"     # use the included model
python train.py --preset cpu              # train it yourself (15 min on 2 CPU cores)
python -m pytest -q                       # run the tests
```

To train the bigger model on a Colab GPU (about 40 minutes), [open the notebook in Colab](https://colab.research.google.com/github/Aryan-2112/shakespeare-gpt/blob/main/notebooks/train_on_colab.ipynb).

## Results

I started with a bigram model and added one idea at a time. Each model was trained for 5,000 steps on the first 90% of the text and scored on the last 10%, which it never trained on.

| Model | Parameters | Best validation loss |
|---|---:|---:|
| Bigram (sees one character) | 4,225 | 2.484 |
| 1 layer, 1 attention head | 222,848 | 1.643 |
| 1 layer, 4 attention heads | 222,848 | 1.600 |
| 4 layers, 4 attention heads (included) | 816,512 | 1.541 |
| **6 layers, 6 attention heads (Colab GPU)** | **10,763,904** | **1.470** |

![Validation loss for the five models](assets/loss_curve.png)

- **Attention made the biggest difference.** Going from the bigram to one transformer layer that looks back 128 characters cut the loss from 2.48 to 1.64.
- **Splitting one head into four helped at no extra size.** The parameter count is identical.
- **The biggest model scored best, then overfitted.** It reached 1.470 at step 1,750. By step 5,000 its training loss had fallen to 0.66 while its validation loss had risen to 1.67, so it was memorising the text. `train.py` therefore keeps the best checkpoint rather than the last.
- **The GPU model changes several things at once.** It also has wider layers, 256 characters of context, dropout and a larger batch, so its gain is not from depth alone.

Each row is a single run with one random seed, so small gaps could shift between runs. The settings and full history are in `runs/*/log.json`.

## How it works

The sizes below are for the included 4-layer model.

1. **Tokenizer** (`tokenizer.py`): each of the 65 distinct characters becomes a number.
2. **Embeddings**: each character and each position gets a learned 128-number vector, and the two are added.
3. **Masked self-attention**: every position builds a query, a key and a value, then takes a weighted average of the values before it:

   `Attention(Q, K, V) = softmax(QKᵀ / √d) · V`

   ```python
   wei = q @ k.transpose(-2, -1) * k.size(-1) ** -0.5
   wei = wei.masked_fill(~self.mask[:T, :T], float("-inf"))
   wei = F.softmax(wei, dim=-1)
   out = wei @ v
   ```

   Here `d` is the size of one head. The mask hides later characters, so the model cannot cheat by looking at the answer.
4. **Blocks**: attention followed by a small MLP, each with layer norm and a residual connection, stacked four times.
5. **Sampling** (`generate.py`): predict the next character, pick one at random by its probability, append it and repeat.

The tests check that the attention matches PyTorch's built-in version, and that changing a later character never alters an earlier prediction.

## Train on your own text

Any UTF-8 text file works, in any language, including Hindi. Use at least 500 KB if you can, because the model memorises small files.

```bash
python train.py --data my_text.txt --out runs/mine
python generate.py --ckpt runs/mine/ckpt.pt --tokens 500
```

| Option | What it does |
|---|---|
| `--preset cpu` / `gpu` | 4 layers, 128 channels, or 6 layers, 384 channels |
| `--steps`, `--lr`, `--dropout`, `--n-layer`, ... | override one preset value |
| `--temperature` | 0.5 is cautious, 1.0 is wilder |
| `--top-k` | sample only from the k likeliest characters |

## Files

```
model.py        bigram baseline and GPT
tokenizer.py    characters to numbers and back
train.py        training loop, evaluation, checkpoints
generate.py     write text with a trained model
plot_loss.py    draw the chart above
tests/          run on every push by GitHub Actions
notebooks/      Colab notebook
checkpoints/    the trained 4-layer model
```

## Credits

This project follows Andrej Karpathy's lecture [Let's build GPT: from scratch, in code](https://www.youtube.com/watch?v=kCc8FmEb1nY) and his [nanoGPT](https://github.com/karpathy/nanoGPT) repo. The dataset is his [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare). The architecture comes from [Attention Is All You Need](https://arxiv.org/abs/1706.03762).

MIT licensed.
