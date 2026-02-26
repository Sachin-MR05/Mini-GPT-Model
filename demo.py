import torch
import torch.nn as nn
import torch.nn.functional as F
import random

from transformer_block import Block


#print("Torch version:", torch.__version__)
#print("CUDA available:", torch.cuda.is_available())
#print("GPU name:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None")

corpus = [
"hello friends how are you", 
"the tea is very hot", 
"my name is Sachin", 
"the roads of Karur are busy", 
"it is raining in TamilNadu", "the train is late again", "i love eating samosas and drinking tea", "holi is my favorite festival", 
"diwali brings lights and sweets", 
"india won the cricket match" 
]

corpus = [s + " <END>" for s in corpus]
text = " ".join(corpus)

#print (text)

words = list(set(text.split())) #process 2

#print (words)

vocab_size = len(words)
#print ("Vocab size:", vocab_size)

word_to_idx = {w: i for i, w in enumerate(words)} # process 3
#print (word_to_idx)

idx2word = {i: w for w, i in word_to_idx.items()}

 # the process 2 and 3 are done by tekenizers in the real llm

data = torch.tensor([word_to_idx[word] for word in text.split()], dtype=torch.long) # process 4
#print (data)

#print (len(data))

# we will the data into multiple batches to train the modle

block_size = 6 # context length. model can before predicting the next word
embedding_dim = 32 # dimension of the word embedding, done by embadding model in the real llm
n_heads = 2 #how many attention heads we want to use in the multi-head attention mechanism
n_layers = 2 # number of transformer blocks we want to stack
lr =  1e-3 # learning rate for the optimizer
epochs = 1500 # number of training epochs

def get_batch(batch_size):
    ix = torch.randint(len(data) -block_size,(batch_size,)) 
    #we rondomly select the 16 numbers  which are going to be the stat each sequence of the batch. each number is between 0 and len(data) - block_size to ensure we have enough room to create a full sequence of block_size words.
    x = torch.stack([data[i:i+block_size] for i in ix])
    # training data (input sequences) is created by slicing the data tensor starting from each index in ix and taking block_size words. this results in a batch of input sequences of shape (batch_size, block_size)
    
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    # Testing data to Predict the next word.
    #in always has one word ahead of the input "block_size + 1"
    return x, y

#print (get_batch(6))

class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim) 
        self.position_embedding = nn.Embedding(block_size, embedding_dim)
        self.blocks = nn.ModuleList([
            Block(embedding_dim, block_size, n_heads) for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(embedding_dim)
        self.head = nn.Linear(embedding_dim, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        token_emb = self.token_embedding(idx)
        pos_emb = self.position_embedding(torch.arange(T, device=idx.device))
        x = token_emb + pos_emb
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B*T, C), targets.view(B*T))
        return logits, loss
    
    def generate(self,idx,max_new_tokens):
        for _ in range(max_new_tokens):
            T = idx.size(1)
            if T > block_size:
                idx_cond = idx[:, -block_size:]
            else:
                idx_cond = idx
            logits, _ = self.forward(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_token), dim=1)
        return idx
    # llm genetate one word at a time, so the loop runs = max_new_tokens times to generate the desired number of new tokens. each time it generates a new token, it appends it to the input sequence and uses the updated sequence to predict the next token in the next iteration.
        
model = TinyGPT()
optimizer = torch.optim.Adam(model.parameters(), lr=lr)

if __name__ == "__main__":
    for epoch in range(epochs):
        x, y = get_batch(16) # get a batch of training data
        logits, loss = model(x, y) # forward pass through the model
        optimizer.zero_grad() # clear previous gradients
        loss.backward() # compute gradients
        optimizer.step() # update model parameters

        if epoch % 10 == 0:
            print(f"Epoch {epoch}, Loss: {loss.item()}")

    # Save the trained model
    model_save_path = "tinygpt_model.pth"
    torch.save(model.state_dict(), model_save_path)
    print(f"Model saved to {model_save_path}")