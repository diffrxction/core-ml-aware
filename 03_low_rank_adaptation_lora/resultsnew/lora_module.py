# lora_module.py
# Lightweight LoRA implementation for PyTorch.
# Works by wrapping existing nn.Linear modules with a low-rank adapter: W x -> W x + (alpha/r) * B (A x)
# where A: r x in, B: out x r  (trainable), W is frozen (or optionally trainable).

import torch
import torch.nn as nn
import math
from typing import List

class LoRALinear(nn.Module):
    def __init__(self, linear: nn.Linear, r: int = 4, alpha: int = 16, dropout: float = 0.0, merge_weights: bool = False):
        """
        Wraps an existing nn.Linear module with LoRA adapters.
        - linear: the original nn.Linear (weight, bias).
        - r: rank of LoRA (0 means no LoRA)
        - alpha: scaling factor.
        - dropout: dropout applied to the adapter input.
        - merge_weights: if True, adapter contribution is merged into weight (for eval).
        """
        super().__init__()
        assert isinstance(linear, nn.Linear)
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r if r > 0 else 1.0
        self.merge_weights = merge_weights

        # keep original linear as a module (we may freeze it)
        self.linear = linear

        if r > 0:
            # LoRA parameters: A (r x in), B (out x r)
            self.lora_A = nn.Parameter(torch.randn(r, self.in_features) * (0.01))
            self.lora_B = nn.Parameter(torch.zeros(self.out_features, r))
            self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        else:
            # placeholders
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)
            self.dropout = nn.Identity()

    def forward(self, x):
        # base output
        out = self.linear(x)
        if self.r > 0:
            # adapter: B @ (A @ x). A: (r, in) -> (batch, r, seq?) but x shaped [B,N,C] or [B,C]? This wrapper assumes last-dim applies.
            # Linear modules expect [*, in] -> [*, out]
            x_d = self.dropout(x)
            # compute A @ x^T: x shape [..., in] -> (..., r)
            # Efficient: (x @ A.T) gives [..., r]
            adapter_mid = torch.matmul(x_d, self.lora_A.t())  # [..., r]
            adapter_out = torch.matmul(adapter_mid, self.lora_B.t())  # [..., out]
            out = out + adapter_out * self.scaling
        return out

    def merge(self):
        """Merge LoRA weights into the main weight matrix (in-place). Useful at eval time."""
        if self.r > 0 and not self.merge_weights:
            delta = (self.lora_B @ self.lora_A) * (self.scaling)  # (out, in)
            with torch.no_grad():
                self.linear.weight.data += delta
            self.merge_weights = True

    def unmerge(self):
        """Revert merge (not implemented: requires backup)."""
        raise NotImplementedError("Unmerge not implemented; recreate model if needed.")

def convert_linear_to_lora(module: nn.Module, r=4, alpha=16, dropout=0.0, target_modules: List[str]=None):
    """
    Recursively replace nn.Linear modules whose name matches entries in target_modules (or all if None)
    with LoRALinear wrappers.
    - target_modules: list of substrings to match module names (case-sensitive). If None, wrap all Linear.
    Returns number of replacements.
    """
    replaced = 0
    for name, child in list(module.named_children()):
        full_name = name
        # If child is Linear, decide to wrap
        if isinstance(child, nn.Linear):
            do_wrap = False
            if target_modules is None:
                do_wrap = True
            else:
                for t in target_modules:
                    if t in full_name:
                        do_wrap = True
                        break
            if do_wrap:
                wrapped = LoRALinear(child, r=r, alpha=alpha, dropout=dropout)
                setattr(module, name, wrapped)
                replaced += 1
        else:
            replaced += convert_linear_to_lora(child, r=r, alpha=alpha, dropout=dropout, target_modules=target_modules)
    return replaced

def set_lora_trainable(module: nn.Module, train_lora_only: bool = True):
    """
    Freeze base weights and set only LoRA params as trainable if train_lora_only True.
    Otherwise keep existing grad flags.
    """
    for p in module.parameters():
        p.requires_grad = True  # default
    if train_lora_only:
        # freeze all base linear weights/biases
        for m in module.modules():
            if isinstance(m, LoRALinear):
                # original linear weights and biases -> freeze
                m.linear.weight.requires_grad = False
                if m.linear.bias is not None:
                    m.linear.bias.requires_grad = False
                # LoRA params remain trainable
                if m.lora_A is not None:
                    m.lora_A.requires_grad = True
                if m.lora_B is not None:
                    m.lora_B.requires_grad = True

def count_parameters(module: nn.Module):
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return total, trainable
