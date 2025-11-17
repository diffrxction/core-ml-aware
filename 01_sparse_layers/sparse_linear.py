import torch
import torch.nn as nn
import torch.nn.functional as F

class SparseLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True, sparsity=0.0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.sparsity = sparsity

        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.02)
        mask = self._generate_mask().to(self.weight.device)
        self.register_buffer("mask", mask)
        self.mask = mask
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

    def _generate_mask(self):
        num_params = self.out_features * self.in_features
        num_zeros = int(self.sparsity * num_params)
        mask = torch.ones(num_params, dtype=torch.float32)
        if num_zeros > 0:
            idx = torch.randperm(num_params)[:num_zeros]
            mask[idx] = 0.0

        return mask.view(self.out_features, self.in_features)
    
    def set_sparsity(self, sparsity):
        self.sparsity = sparsity
        self.mask = self._generate_mask().to(self.weight.device)

    def forward(self, x):
        masked_weight = self.weight * self.mask
        return F.linear(x, masked_weight, self.bias)
    

layer = SparseLinear(10, 5, sparsity=0.5)
x = torch.randn(2, 10)
out = layer(x)
print("Output shape:", out.shape)
print("Mask sparsity:", (layer.mask == 0).float().mean().item())
