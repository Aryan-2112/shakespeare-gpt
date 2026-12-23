# Shakespeare GPT

A small GPT written from scratch in PyTorch. It reads 1 MB of Shakespeare one character at a time and learns to write more of it. Attention, multiple heads, transformer blocks, training and sampling are all written out in plain code, with no `nn.Transformer` or Hugging Face.

The trained model (816,512 parameters) is included, so you can try it straight after cloning.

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
git clone https://github.com/YOUR_USERNAME/shakespeare-gpt.git
cd shakespeare-gpt
pip install -r requirements.txt

python generate.py --prompt "JULIET:"     # use the included model
python train.py --preset cpu              # train it yourself (15 min on 2 CPU cores)
python -m pytest -q                       # run the tests
```

To train the bigger model on a free GPU, [open the notebook in Colab](https://colab.research.google.com/github/YOUR_USERNAME/shakespeare-gpt/blob/main/notebooks/train_on_colab.ipynb).

## Results

I started with a bigram model and added one idea at a time. Each model was trained for 5,000 steps on the first 90% of the text and scored on the last 10%, which it never trained on.

| Model | Parameters | Best validation loss |
|---|---:|---:|
| Bigram (sees one character) | 4,225 | 2.484 |
| 1 layer, 1 attention head | 222,848 | 1.643 |
| 1 layer, 4 attention heads | 222,848 | 1.600 |
| **4 layers, 4 attention heads** | **816,512** | **1.541** |

![Validation loss for the four models](assets/loss_curve.png)

- **Context matters most.** Letting the model look back 128 characters cuts the loss from 2.48 to 1.64.
- **Splitting one head into four helped at no extra size.** The parameter count is identical.
- **Depth helped, but overfitting follows.** The 4-layer model ends with a training loss of 1.19 against 1.54 on validation. `train.py` therefore keeps the best checkpoint rather than the last.

Each row is a single run with one random seed, so small gaps could shift between runs. The settings and full history are in `runs/*/log.json`.

## How it works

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
