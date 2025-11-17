import torch
import torch.nn as nn
import torch.nn.functional as F

class SparseSelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads=4, sparsity= 0.5, mode='local', window_size=16):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.sparsity = sparsity
        self.mode = mode
        self.window_size = window_size

        self.q = nn.Linear(embed_dim, embed_dim)
        self.k = nn.Linear(embed_dim, embed_dim)
        self.v = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def _make_sparse_mask(self, seq_len, device):
        mask = torch.zeros(seq_len, seq_len, device=device)
        if self.mode == 'local':
            for i in range(seq_len):
                for i in range(seq_len):
                    start = max(0, i - self.window_size // 2)
                    end = min(seq_len, i + self.window_size // 2)
                    mask[i, start:end] = 1.0

        elif self.mode == 'random':
            num_keep = int((1.0 - self.sparsity) * seq_len)
            for i in range(seq_len):
                keep_idx = torch.randperm(seq_len, device=device)[:num_keep]
                mask[i, keep_idx] = 1.0

        else:
            mask[:] = 1.0

        return mask
    
    def forward(self, x):
        B, N, C = x.shape
        device = x.device
        H = self.num_heads
        head_dim = C // H

        q = self.q(x).view(B, N, H, head_dim).transpose(1, 2)
        k = self.k(x).view(B, N, H, head_dim).transpose(1, 2)
        v = self.v(x).view(B, N, H, head_dim).transpose(1, 2)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (head_dim ** 0.5)

        sparse_mask = self._make_sparse_mask(N, device).unsqueeze(0).unsqueeze(0)
        attn_scores = attn_scores.masked_fill(sparse_mask == 0, float('-inf'))

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, N, C)
        out = self.out_proj(attn_output)
        return out, attn_weights
    
if __name__ == "__main__":
    layer = SparseSelfAttention(embed_dim=64, num_heads=4, sparsity=0.25, mode='random', window_size=8)
    x = torch.randn(2, 32,  64)
    out, attn = layer(x)
    print(out.shape)
    print("Attention sparsity:", (attn == 0).float().mean().item())
    seq_len = 32
    local_layer = SparseSelfAttention(embed_dim=64, num_heads=4, mode='local', window_size=8)
    local_mask = local_layer._make_sparse_mask(seq_len, torch.device('cpu'))
    print(f"[Local] Window=8 -> Mask sparsity: {(local_mask==0).float().mean().item():.2f}")

    local_layer = SparseSelfAttention(embed_dim=64, num_heads=4, mode='local', window_size=4)
    local_mask = local_layer._make_sparse_mask(seq_len, torch.device('cpu'))
    print(f"[Local] Window=4 -> Mask sparsity: {(local_mask==0).float().mean().item():.2f}")

    # Random mode
    rand_layer = SparseSelfAttention(embed_dim=64, num_heads=4, sparsity=0.2, mode='random')
    rand_mask = rand_layer._make_sparse_mask(seq_len, torch.device('cpu'))
    print(f"[Random] Sparsity=0.2 -> Mask sparsity: {(rand_mask==0).float().mean().item():.2f}")

    rand_layer = SparseSelfAttention(embed_dim=64, num_heads=4, sparsity=0.8, mode='random')
    rand_mask = rand_layer._make_sparse_mask(seq_len, torch.device('cpu'))
    print(f"[Random] Sparsity=0.8 -> Mask sparsity: {(rand_mask==0).float().mean().item():.2f}")

    import matplotlib.pyplot as plt
    mask = layer._make_sparse_mask(32, x.device).cpu()
    plt.imshow(mask, cmap='jet')
    plt.title('Sparse Attention Mask')
    plt.show()

