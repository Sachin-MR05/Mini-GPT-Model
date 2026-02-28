from pydoc import text

import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
from transformer_block import Block

# corpus = [
#     "hello friends how are you",
#     "the tea is very hot",
#     "my name is Sachin",
#     "the roads of Karur are busy",
#     "it is raining in TamilNadu",
#     "the train is late again",
#     "i love eating samosas and drinking tea",
#     "holi is my favorite festival",
#     "diwali brings lights and sweets",
#     "india won the cricket match",
# ]

# corpus = [s + " <END>" for s in corpus]
# text = " ".join(corpus)

# words = list(set(text.split()))
# vocab_size = len(words)
# word_to_idx = {w: i for i, w in enumerate(words)}
# idx2word = {i: w for w, i in word_to_idx.items()}

# data = torch.tensor([word_to_idx[word] for word in text.split()], dtype=torch.long)
import sentencepiece as spm


#corpus = pd.read_csv("corpus.txt")
with open("corpus.txt", "r", encoding ="utf-8") as f:
    text = f.read()

spm.SentencePieceTrainer.train(
    input="corpus.txt",
    model_prefix="tokenizer", #when save it will save as tokenizer.model and tokenizer.vocab
    vocab_size=40,
    model_type="bpe",
)
sp = spm.SentencePieceProcessor()
sp.load("tokenizer.model")

ids = sp.encode(text,out_type=int)
data = torch.tensor(ids, dtype=torch.long)
print(data)

vocab_size = sp.get_piece_size()
print(f"Vocab size: {vocab_size}")

block_size = 6
embedding_dim = 32
n_heads = 2
n_layers = 2
lr = 1e-3
epochs = 1500


def get_batch(batch_size):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x, y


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


if __name__ == "__main__":
    model = TinyGPT(vocab_size, embedding_dim, block_size, n_heads, n_layers)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        x, y = get_batch(16)
        _, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            print(f"Epoch {epoch}, Loss: {loss.item()}")

    checkpoint = {
        "state_dict": model.state_dict(),
        "config": {
            "vocab_size": vocab_size,
            "embedding_dim": embedding_dim,
            "block_size": block_size,
            "n_heads": n_heads,
            "n_layers": n_layers,
        }
    }

    pkl_path = "tinygpt_model.pkl"
    torch.save(checkpoint, pkl_path)
    print(f"Model checkpoint saved to {pkl_path}")

