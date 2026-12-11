from pathlib import Path
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

vocab_size = 32
batch_size = 32
block_size = 8
n_embd = 30
n_head = 5
head_size = n_embd//n_head


mode = "train"
max_iters = 3000
eval_iters = 300
eval_interval = 500
learning_rate = 1e-2
n_layer = 8
dropout = 0.2

# Pull text data
with open('input.txt', 'r') as file:
    text = file.read()

# char level tokenizer and decoder
chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = { ch:i for i, ch in enumerate(chars) }   # string to index
itos = { i:ch for i, ch in enumerate(chars) }   # index to string
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: "".join(itos[i] for i in l)

# split into training and validation sets
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9*len(data))
train_data = data[:n]
val_data = data[n:]


# get x, y batches / data loader
def get_batches(split):
    data = train_data if split == 'train' else val_data
    ix = torch.randint(0, len(data)-block_size, (batch_size,)) # [list of indices of batch size]
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x, y

class SingleHead(nn.Module): # (B T C) -> (B T head_size)
    def __init__(self, head_size):
        super().__init__()
        self.q = nn.Linear(n_embd, head_size)
        self.k = nn.Linear(n_embd, head_size)
        self.v = nn.Linear(n_embd, head_size)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x): #(B, T, C) -> (B T head_size)
        B, T, C = x.shape
        q = self.q(x) #(B, T, C) -> (B T head_size)
        k = self.k(x)
        v = self.v(x)

        wei = (q @ k.transpose(-2, -1)) / math.sqrt(k.shape[-1]) # (B, T, T)

        # mask future token -> -inf
        mask = torch.tril(torch.ones(T, T))
        wei = wei.masked_fill(mask == 0, -math.inf)
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        output = wei @ v
        return output


class MultiHead(nn.Module): # (B T C) -> (B T C)
    def __init__(self, n_head, head_size):
        super().__init__()
        self.heads = nn.ModuleList([SingleHead(head_size) for _ in range(n_head)]) #[(B, T, head_size)] * n_head
        self.proj = nn.Linear(n_head * head_size, n_embd)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        outputs = [head(x) for head in self.heads] #[(B, T, head_size)] * n_head
        out = torch.cat(outputs, dim=-1) # (B, T, n_head * head_size)
        return self.dropout(self.proj(out)) # (B, T, n_embd)

class FeedForward(nn.Module): # (B T C) -> (B T C)
    def __init__(self, head_size):
        super().__init__()
        self.ff = nn.Sequential(
            nn.Linear(n_embd, n_embd*4), #C, C*4
            nn.ReLU(),
            nn.Linear(n_embd*4, n_embd),
            nn.Dropout(dropout)
        )
    
    def forward(self, x):
        # x: (B, T, C)
        return self.ff(x)


class Block(nn.Module):
    def __init__(self, n_head, head_size):
        super().__init__()
        self.multi_head = MultiHead(n_head, head_size)
        self.feedforward = FeedForward(head_size)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
    
    def forward(self, x): # B, T, C
        x = x + self.multi_head(self.ln1(x))
        x = x + self.feedforward(self.ln2(x))

        return x

# Model
class BigramLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding_table = nn.Embedding(vocab_size, n_embd)
        self.positional_embedding = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_head, head_size) for _ in range(n_layer)])
        self.final_ln = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)
    
    def forward(self, x, y=None):
        # both idx, target is (B, T)
        B, T = x.shape

        tok_embd = self.embedding_table(x) # (B, T, C)
        pos_embd = self.positional_embedding(torch.arange(T)) # (T, C)

        # x -> (B, T, C)
        x = tok_embd + pos_embd
        x = self.blocks(x)
        x = self.final_ln(x)
        logits = self.lm_head(x) # B, T, vocab_size

        B, T, C = logits.shape  

        if y != None:
            logits = logits.view(B*T, C)
            y = y.view(B*T)
            loss = F.cross_entropy(logits, y)
        else:
            loss = None
                
        return logits, loss
    
    def generate(self, idx, max_new_tokens):
        # idx is (B, T)
        for _ in range(max_new_tokens):

            logits, _ = self(idx[:, -block_size:]) # B, T, C
            logits = logits[:, -1, :] # B, C
            probs = F.softmax(logits, dim=-1) # B, C
            next = torch.multinomial(probs, num_samples=1) #B, 1
            idx = torch.cat((idx, next), dim=1) # B, T += B, 1

        return idx #B, T

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batches(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

model = BigramLanguageModel()

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
# training loop
for step in range(max_iters):
    if step % eval_interval == 0 or step == max_iters - 1:
        losses = estimate_loss()
        print(
            f"step {step}: train loss {losses['train']:.4f}, "
            f"val loss {losses['val']:.4f}"
        )

    xb, yb = get_batches(mode)
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


init = torch.zeros((1,1), dtype=torch.long)
print((decode(model.generate(init, 100)[0].tolist())))

