import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader, TensorDataset

class TinyBlock(nn.Module):
    def __init__(self, d_model, n_heads, mlp_dim):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, mlp_dim), nn.GELU(), nn.Linear(mlp_dim, d_model))


    def forward(self, x):
        attn_out, _ = self.attn(self.norm1(x), self.norm1(x), self.norm1(x))
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x

class TinyTransformerLM(nn.Module):
    def __init__(self, vocab_size, seq_len=64, d_model=128, n_heads=4, n_layers=3, mlp_dim=None):
        super().__init__()
        if mlp_dim is None:
            mlp_dim = 4 * d_model
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Parameter(torch.zeros(1, seq_len, d_model))
        self.blocks = nn.ModuleList([TinyBlock(d_model, n_heads, mlp_dim) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, vocab_size)


    def forward(self, x):
        x = self.embed(x) + self.pos[:, : x.size(1), :]
        for blk in self.blocks:
            x = blk(x)
        return self.out(self.norm(x))

def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

def estimate_flops_per_forward(seq_len, d_model, n_layers, mlp_dim=None):
    if mlp_dim is None:
        mlp_dim = 4 * d_model
    attn = 4.0 * (seq_len ** 2) * d_model
    mlp = 2.0 * seq_len * d_model * mlp_dim
    flops = n_layers * (attn * mlp)
    return flops / 1e6

def simple_train_loop(model, train_loader, val_loader, device, epochs=5, lr=3e-4, vocab_size=None):
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    train_times = []
    val_losses = []
    val_ppls = []

    for ep in range(1, epochs+1):
        model.train()
        t0 = time.time()
        running = 0.0
        for (xb, ) in train_loader:
            xb = xb.to(device)
            opt.zero_grad()
            # logits = model(xb[:, :-1])
            # loss = loss_fn(logits.reshape(-1, vocab_size), xb[:, 1:].reshape(-1))
            
            input_seq = xb[:, :-1]
            target_seq = xb[:, 1:]
            logits = model(input_seq)
            if logits.size(1) != target_seq.size(1):
                min_len = min(logits.size(1), target_seq.size(1))
                logits = logits[:, :min_len, :]
                target_seq = target_seq[:, :min_len]
            loss = loss_fn(logits.reshape(-1, vocab_size), target_seq.reshape(-1))

            loss.backward()
            opt.step()
            running += loss.item()
        t1 = time.time()
        train_times.append(t1 - t0)

        model.eval()
        total = 0.0
        n = 0
        with torch.no_grad():
            for (xb, ) in val_loader:
                xb = xb.to(device)
                input_seq = xb[:, :-1]
                target_seq = xb[:, 1:]
                logits = model(input_seq)
                if logits.size(1) != target_seq.size(1):
                    min_len = min(logits.size(1), target_seq.size(1))
                    logits = logits[:, :min_len, :]
                    target_seq = target_seq[:, :min_len]
                loss = loss_fn(logits.reshape(-1, vocab_size), target_seq.reshape(-1))

                total += loss.item()
                n += 1
        val_loss = total / max(1, n)
        val_ppl = float(torch.exp(torch.tensor(val_loss)))
        val_losses.append(val_loss)
        val_ppls.append(val_ppl)
        print(f"Epoch {ep}/{epochs} | train_loss {running/len(train_loader):.4f} | val_loss {val_loss}")
    return {
        "train_times": train_times,
        "avg_epoch_time": float(np.mean(train_times)),
        "val_losses": val_losses,
        "val_ppls": val_ppls,
    }

def run_config(config, train_data, val_data, device, seed=42):
    torch.manual_seed(42)
    np.random.seed(42)

    vocab_size = int(config.get("vocab_size", 256))
    num_layers = config["num_layers"]
    d_model = config["d_model"]
    n_heads = config.get("n_heads", max(1, d_model // 32))
    seq_len = config.get("seq_len", 64)
    epochs = config.get("epochs", 5)
    batch_size = config.get("batch_size", 1024)
    lr = config.get("lr", 3e-4)

    mlp_dim = config.get("mlp_dim", 4 * d_model)
    model = TinyTransformerLM(vocab_size=vocab_size, seq_len=seq_len, d_model=d_model, n_heads=n_heads, n_layers=num_layers, mlp_dim=mlp_dim)


    train_loader = DataLoader(TensorDataset(train_data), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_data), batch_size=batch_size, shuffle=False)


    # run
    res = simple_train_loop(model, train_loader, val_loader, device, epochs=epochs, lr=lr, vocab_size=vocab_size)


    total_params, _ = count_parameters(model)
    approx_flops_M = estimate_flops_per_forward(seq_len, d_model, num_layers, mlp_dim)
    peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else None


    out = {
    "config": config,
    "total_params": int(total_params),
    "approx_flops_M": float(approx_flops_M),
    "avg_epoch_time_s": res["avg_epoch_time"],
    "val_ppl_final": float(res["val_ppls"][-1]),
    "val_loss_final": float(res["val_losses"][-1]),
    "peak_mem_MB": peak_mem,
    }
    return out