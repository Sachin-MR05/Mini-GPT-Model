import torch
from demo import TinyGPT, word_to_idx, idx2word, embedding_dim, block_size, n_heads, n_layers

# Load the trained model
model = TinyGPT()
model.load_state_dict(torch.load("tinygpt_model.pth"))
model.eval()

# Prepare the context (starting word)
context = torch.tensor([[word_to_idx["hello"]]], dtype=torch.long)

# Generate new tokens
out = model.generate(context, max_new_tokens=15)

# Convert indices to words and print the result
print(" ".join(idx2word[int(i)] for i in out[0]))
