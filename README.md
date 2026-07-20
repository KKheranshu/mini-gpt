# Mini-GPT: A Character-Level Transformer Built From Scratch

A small decoder-only transformer language model implemented from scratch in PyTorch — no `transformers` library, no pretrained weights. Trained on the [Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) dataset at the character level.

> **Note on naming:** this is *not* GPT-2. GPT-2 uses byte-pair encoding (BPE) and has 124M+ parameters trained on WebText. This project implements the same core architecture (causal self-attention, transformer blocks, LayerNorm, residual connections) at a much smaller scale with a simple character-level tokenizer, as a learning exercise.

This project follows the architecture and teaching approach of Andrej Karpathy's [**"Let's build GPT"**](https://www.youtube.com/watch?v=kCc8FmEb1nY) tutorial and [nanoGPT](https://github.com/karpathy/nanoGPT). Full credit to him for the original teaching material — this repo is my own implementation while learning from it.

## What's implemented

- Token + positional embeddings
- Multi-head causal self-attention, built from scratch (no `nn.MultiheadAttention`)
- Transformer blocks with residual connections, pre-LayerNorm, and a feed-forward MLP
- A training loop with periodic train/val loss estimation
- Autoregressive text generation, including generation from a custom prompt

## Model config

| Param | Value |
|---|---|
| `block_size` (context length) | 32 |
| `n_embd` | 64 |
| `n_head` | 4 |
| `n_layer` | 4 |
| `batch_size` | 16 |
| `max_iters` | 5000 |

~0.2M parameters (exact count is printed when the notebook runs).

## Setup

```bash
git clone https://github.com/<your-username>/mini-gpt.git
cd mini-gpt
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Open `mini_gpt.ipynb` in Jupyter or VS Code and run all cells top to bottom:

```bash
jupyter notebook mini_gpt.ipynb
```

The notebook will:
1. Download the Tiny Shakespeare dataset automatically
2. Build the character-level vocabulary
3. Train the model for 5000 steps, printing train/val loss every 100 steps
4. Save the trained weights to `mini_gpt.pt`
5. Plot the training curve to `training_curve.png`
6. Generate sample Shakespeare-style text, both from scratch and from custom prompts like *"To be, or not to be"*

## Sample output
Input line: 'To be, or not to be'
Encoded length: 19 characters

```
[To be, or not to be with altior now you,
Then prays newen say to me whese all hath bage too calt of hiar; sir. We but contys.
Presenous of your grevering for the grice
we't too my that tell; fareman:
Therefore, I enour ]
```

## Acknowledgements

- [Andrej Karpathy — "Let's build GPT: from scratch, in code, spelled out"](https://www.youtube.com/watch?v=kCc8FmEb1nY)
- [nanoGPT](https://github.com/karpathy/nanoGPT)
- [Tiny Shakespeare dataset](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)

## License

MIT
