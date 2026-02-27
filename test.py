import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from flask import Flask, jsonify, request

from transformer_block import Block

# ---------------------------------------------------------------------------
# Model definition
# ---------------------------------------------------------------------------

class TinyGPT(nn.Module):
    def __init__(self, vocab_size, embedding_dim, block_size, n_heads, n_layers):
        super().__init__()
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.position_embedding = nn.Embedding(block_size, embedding_dim)
        self.blocks = nn.ModuleList(
            [Block(embedding_dim, block_size, n_heads) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(embedding_dim)
        self.head = nn.Linear(embedding_dim, vocab_size)

    def forward(self, idx, targets=None):
        _, t = idx.shape
        token_emb = self.token_embedding(idx)
        pos_emb = self.position_embedding(torch.arange(t, device=idx.device))
        x = token_emb + pos_emb
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.head(x)

        loss = None
        if targets is not None:
            b, t, c = logits.shape
            loss = F.cross_entropy(logits.view(b * t, c), targets.view(b * t))
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            t = idx.size(1)
            idx_cond = idx[:, -self.block_size :] if t > self.block_size else idx
            logits, _ = self.forward(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_token), dim=1)
        return idx


# ---------------------------------------------------------------------------
# Load model at startup
# ---------------------------------------------------------------------------

# Corpus used during training (mirrors demo.py) — used to rebuild vocab when
# the checkpoint is a raw state_dict without embedded metadata.
_CORPUS = [
    "hello friends how are you",
    "the tea is very hot",
    "my name is Sachin",
    "the roads of Karur are busy",
    "it is raining in TamilNadu",
    "the train is late again",
    "i love eating samosas and drinking tea",
    "holi is my favorite festival",
    "diwali brings lights and sweets",
    "india won the cricket match",
]


def _build_vocab_from_corpus():
    text = " ".join(s + " <END>" for s in _CORPUS)
    words = sorted(set(text.split()))
    w2i = {w: i for i, w in enumerate(words)}
    i2w = {i: w for w, i in w2i.items()}
    return w2i, i2w


def _infer_config(state_dict):
    vocab_size, embedding_dim = state_dict["token_embedding.weight"].shape
    block_size = state_dict["position_embedding.weight"].shape[0]
    n_layers = max(int(k.split(".")[1]) for k in state_dict if k.startswith("blocks.")) + 1
    n_heads = max(int(k.split(".")[4]) for k in state_dict if k.startswith("blocks.0.sa.heads.")) + 1
    return {
        "vocab_size": int(vocab_size),
        "embedding_dim": int(embedding_dim),
        "block_size": int(block_size),
        "n_heads": int(n_heads),
        "n_layers": int(n_layers),
    }


def _find_model_path():
    candidates = ["tinygpt_model.pth", "tinygpt_model.pkl"]
    if len(sys.argv) > 1:
        candidates = [sys.argv[1]] + candidates
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        "No model file found. Run demo.py first to generate tinygpt_model.pkl."
    )


model_path = _find_model_path()
_raw = torch.load(model_path, map_location="cpu", weights_only=False)

# Support both formats:
#   - Wrapped checkpoint: dict with 'config', 'state_dict', 'word_to_idx', 'idx2word'
#   - Raw state_dict:     just model weights (tinygpt_model.pth)
if isinstance(_raw, dict) and "config" in _raw:
    config      = _raw["config"]
    word_to_idx = _raw["word_to_idx"]
    idx2word    = _raw["idx2word"]
    state_dict  = _raw["state_dict"]
else:
    state_dict  = _raw
    config      = _infer_config(state_dict)
    word_to_idx, idx2word = _build_vocab_from_corpus()
    assert len(word_to_idx) == config["vocab_size"], (
        f"Rebuilt vocab size {len(word_to_idx)} != model vocab size {config['vocab_size']}. "
        "The corpus in test.py may differ from what was used to train the model."
    )

vocab = sorted(word_to_idx.keys())

_model = TinyGPT(
    config["vocab_size"],
    config["embedding_dim"],
    config["block_size"],
    config["n_heads"],
    config["n_layers"],
)
_model.load_state_dict(state_dict)
_model.eval()

print(f"Model loaded from '{model_path}'  |  vocab size: {config['vocab_size']}")


# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------

app = Flask(__name__)

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>Mini-GPT</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Segoe UI', sans-serif;
      background: #0f0f1a;
      color: #e0e0e0;
      display: flex;
      flex-direction: column;
      align-items: center;
      min-height: 100vh;
      padding: 40px 16px;
    }
    h1 { font-size: 2rem; color: #7c9bff; margin-bottom: 6px; }
    p.subtitle { font-size: 0.9rem; color: #888; margin-bottom: 32px; }

    .card {
      background: #1a1a2e;
      border: 1px solid #2e2e4e;
      border-radius: 12px;
      padding: 28px;
      width: 100%;
      max-width: 640px;
    }
    label { font-size: 0.85rem; color: #aaa; display: block; margin-bottom: 4px; }
    input, select {
      width: 100%;
      background: #12122a;
      border: 1px solid #3a3a5c;
      border-radius: 8px;
      color: #e0e0e0;
      padding: 10px 14px;
      font-size: 1rem;
      margin-bottom: 18px;
      outline: none;
      transition: border-color .2s;
    }
    input:focus, select:focus { border-color: #7c9bff; }
    .row { display: flex; gap: 12px; }
    .row > div { flex: 1; }
    button {
      width: 100%;
      padding: 12px;
      background: #7c9bff;
      color: #0f0f1a;
      font-size: 1rem;
      font-weight: 700;
      border: none;
      border-radius: 8px;
      cursor: pointer;
      transition: background .2s;
    }
    button:hover { background: #9db5ff; }
    button:disabled { background: #3a3a5c; cursor: not-allowed; }

    .output-box {
      margin-top: 24px;
      background: #12122a;
      border: 1px solid #2e2e4e;
      border-radius: 8px;
      padding: 16px;
      min-height: 80px;
      font-size: 1.05rem;
      line-height: 1.7;
      color: #c8ffc8;
      white-space: pre-wrap;
      display: none;
    }
    .error { color: #ff7c7c; }
    .spinner {
      display: inline-block;
      width: 18px; height: 18px;
      border: 3px solid #3a3a5c;
      border-top-color: #7c9bff;
      border-radius: 50%;
      animation: spin .7s linear infinite;
      vertical-align: middle;
      margin-right: 8px;
    }
    @keyframes spin { to { transform: rotate(360deg); } }
  </style>
</head>
<body>
  <h1>Mini-GPT</h1>
  <p class="subtitle">Tiny transformer — text generation demo</p>

  <div class="card">
    <div>
      <label for="startWord">Start word</label>
      <input id="startWord" type="text" placeholder="e.g. hello" list="vocab-list" autocomplete="off" />
      <datalist id="vocab-list">VOCAB_OPTIONS</datalist>
    </div>

    <div class="row">
      <div>
        <label for="maxTokens">Tokens to generate</label>
        <input id="maxTokens" type="number" value="15" min="1" max="60" />
      </div>
    </div>

    <button id="generateBtn" onclick="generate()">Generate</button>

    <div class="output-box" id="output"></div>
  </div>

  <script>
    async function generate() {
      const word  = document.getElementById('startWord').value.trim();
      const tokens = parseInt(document.getElementById('maxTokens').value, 10);
      const btn   = document.getElementById('generateBtn');
      const out   = document.getElementById('output');

      if (!word) { showOutput('Please enter a start word.', true); return; }

      btn.disabled = true;
      out.style.display = 'block';
      out.className = 'output-box';
      out.innerHTML = '<span class="spinner"></span>Generating…';

      try {
        const res = await fetch('/generate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ start_word: word, max_new_tokens: tokens })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Server error');
        showOutput(data.text);
      } catch (e) {
        showOutput(e.message, true);
      } finally {
        btn.disabled = false;
      }
    }

    function showOutput(msg, isError = false) {
      const out = document.getElementById('output');
      out.style.display = 'block';
      out.className = 'output-box' + (isError ? ' error' : '');
      out.textContent = msg;
    }

    document.getElementById('startWord').addEventListener('keydown', e => {
      if (e.key === 'Enter') generate();
    });
  </script>
</body>
</html>"""


@app.route("/")
def index():
    options = "".join(f"<option value='{w}'>" for w in vocab)
    return HTML_PAGE.replace("VOCAB_OPTIONS", options)


@app.route("/generate", methods=["POST"])
def generate():
    data = request.get_json(force=True)
    start_word = str(data.get("start_word", "")).strip()
    max_new_tokens = int(data.get("max_new_tokens", 15))

    if not start_word:
        return jsonify({"error": "start_word is required"}), 400
    if start_word not in word_to_idx:
        return jsonify({"error": f"'{start_word}' is not in the vocabulary"}), 400
    max_new_tokens = max(1, min(max_new_tokens, 60))

    context = torch.tensor([[word_to_idx[start_word]]], dtype=torch.long)
    with torch.no_grad():
        out = _model.generate(context, max_new_tokens=max_new_tokens)
    text = " ".join(idx2word[int(i)] for i in out[0])
    return jsonify({"text": text})


if __name__ == "__main__":
    print("Starting Mini-GPT server at http://127.0.0.1:5000")
    app.run(debug=False, host="127.0.0.1", port=5000)
