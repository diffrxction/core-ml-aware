# ============================================================
# quantize_model.py
# Windows-compatible simulated quantization (no QNNPACK/FBGEMM)
# ============================================================

import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision import datasets
import os, time
import numpy as np

# -------------------------------
# 1. Dataset Loaders
# -------------------------------
def get_cifar10_loaders(batch_size=128, num_workers=2, calibrate_subset=1000):
    transform_train = T.Compose([
        T.RandomResizedCrop(32),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
    ])
    transform_test = T.Compose([
        T.Resize(32),
        T.ToTensor(),
    ])

    train = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform_train)
    test = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform_test)

    train_loader = torch.utils.data.DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader  = torch.utils.data.DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    calib_loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(train, range(min(len(train), calibrate_subset))),
        batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return train_loader, test_loader, calib_loader


# -------------------------------
# 2. Latency and Size Measurement
# -------------------------------
def measure_inference_latency(model, device, loader, warmup=5, iters=20):
    model.eval()
    timings = []
    with torch.no_grad():
        it = iter(loader)
        for _ in range(warmup):
            xb, _ = next(it, (None, None))
            if xb is None: it = iter(loader); xb, _ = next(it)
            xb = xb.to(device)
            _ = model(xb)
            if device.type == 'cuda': torch.cuda.synchronize()
        for _ in range(iters):
            xb, _ = next(it, (None, None))
            if xb is None: it = iter(loader); xb, _ = next(it)
            xb = xb.to(device)
            if device.type == 'cuda': torch.cuda.synchronize()
            t0 = time.time()
            _ = model(xb)
            if device.type == 'cuda': torch.cuda.synchronize()
            timings.append((time.time() - t0) * 1000)
    return float(np.mean(timings)), float(np.std(timings))


def model_file_size_MB(model_path, simulated_precision=None):
    """Return true file size, and optionally scale for simulated precision."""
    size_mb = os.path.getsize(model_path) / (1024**2)
    if simulated_precision == "int8":
        size_mb /= 4.0  # simulate 4× smaller (8-bit vs 32-bit)
    return size_mb


# -------------------------------
# 3. Fake Quantization Wrapper
# -------------------------------
class FakeQuantWrapper(nn.Module):
    """Wraps a layer to simulate quantize-dequantize in forward pass."""
    def __init__(self, module, num_bits=8):
        super().__init__()
        self.module = module
        self.num_bits = num_bits

    def forward(self, x):
        scale = x.abs().max() / (2 ** (self.num_bits - 1) - 1 + 1e-8)
        x_q = torch.round(x / scale) * scale
        return self.module(x_q)


def wrap_with_fake_quant(model, num_bits=8):
    """Recursively wrap Conv2d and Linear layers."""
    for name, module in model.named_children():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            setattr(model, name, FakeQuantWrapper(module, num_bits))
        else:
            wrap_with_fake_quant(module, num_bits)
    return model


# -------------------------------
# 4. PTQ (Simulated)
# -------------------------------
def apply_static_quant(model, calib_loader, device, num_bits=8):
    """
    Simulated PTQ: wraps model layers for fake quantization.
    """
    model.eval()
    model = wrap_with_fake_quant(model, num_bits)
    # simulate "calibration" pass
    with torch.no_grad():
        for xb, _ in calib_loader:
            xb = xb.to(device)
            _ = model(xb)
            break
    return model


# -------------------------------
# 5. QAT (Simulated)
# -------------------------------
def apply_qat_and_train(model, train_loader, test_loader, device,
                        epochs=3, lr=1e-4, num_bits=8):
    """
    Simulated QAT: wraps layers, trains lightly with fake quantization.
    """
    model = wrap_with_fake_quant(model, num_bits)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    for ep in range(epochs):
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            preds = model(xb)
            loss = loss_fn(preds, yb)
            loss.backward()
            opt.step()
            running_loss += loss.item()
        print(f"QAT Epoch {ep+1}/{epochs} | Loss: {running_loss/len(train_loader):.4f}")
    return model


# -------------------------------
# 6. Evaluation
# -------------------------------
def evaluate_model(model, device, test_loader):
    model.to(device)
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            pred = logits.argmax(1)
            correct += (pred == yb).sum().item()
            total += yb.size(0)
    return 100.0 * correct / total


# import torch, time, os
# import torch.nn as nn
# import torchvision.transforms as T
# from torchvision import datasets, models
# import numpy as np

# def get_cifar10_loaders(batch_size=128, num_workers=2, calibrate_subset=1000):
#     transform_train = T.Compose([T.RandomResizedCrop(32), T.RandomHorizontalFlip(), T.ToTensor()])
#     transform_test  = T.Compose([T.Resize(32), T.ToTensor()])
#     train = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform_train)
#     test  = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform_test)
#     train_loader = torch.utils.data.DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=num_workers)
#     test_loader  = torch.utils.data.DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=num_workers)

#     calib_loader = torch.utils.data.DataLoader(torch.utils.data.Subset(train, range(min(len(train), calibrate_subset))),
#                                                batch_size=batch_size, shuffle=False, num_workers=num_workers)
#     return train_loader, test_loader, calib_loader

# def measure_inference_latency(model, device, loader, warmup=10, iters=50):
#     model.eval()
#     timings = []
#     with torch.no_grad():

#         it = iter(loader)
#         for _ in range(warmup):
#             try:
#                 xb, _ = next(it)
#             except StopIteration:
#                 it = iter(loader); xb, _ = next(it)
#             xb = xb.to(device)
#             _ = model(xb)
#             if device.type == 'cuda': torch.cuda.synchronize()

#         it = iter(loader)
#         for _ in range(iters):
#             try:
#                 xb, _ = next(it)
#             except StopIteration:
#                 it = iter(loader); xb, _ = next(it)
#             xb = xb.to(device)
#             torch.cuda.synchronize() if device.type == 'cuda' else None
#             t0 = time.time()
#             _ = model(xb)
#             if device.type == 'cuda': torch.cuda.synchronize()
#             t1 = time.time()
#             timings.append((t1 - t0) * 1000.0)  # ms
#     return float(np.mean(timings)), float(np.std(timings))

# def model_file_size_MB(model_path):
#     return os.path.getsize(model_path) / (1024**2)

# # def apply_static_quant(model, calib_loader, device, backend='fbgemm'):
# #     model.to('cpu')
# #     model.eval()
# #     # torch.quantization.convert(model, inplace=False)
# #     model.qconfig = torch.quantization.get_default_qconfig(backend)
# #     torch.quantization.prepare(model, inplace=True)
# #     with torch.no_grad():
# #         for xb, _ in calib_loader:
# #             model(xb)
# #     torch.quantization.convert(model, inplace=True)
# #     return model

# # def apply_qat_and_train(model, train_loader, test_loader, device, epochs=3, lr=1e-4, backend='fbgemm'):
#     # model.to('cpu')
#     # model.train()
#     # # torch.quantization.convert(model, inplace=False)
#     # model.qconfig = torch.quantization.get_default_qat_qconfig(backend)
#     # torch.quantization.prepare_qat(model, inplace=True)
#     # model.to(device)
#     # opt = torch.optim.AdamW(model.parameters(), lr=lr)
#     # for ep in range(epochs):
#     #     for xb, yb in train_loader:
#     #         xb, yb = xb.to(device), yb.to(device)
#     #         opt.zero_grad()
#     #         logits = model(xb)
#     #         loss = nn.CrossEntropyLoss()(logits, yb)
#     #         loss.backward(); opt.step()

#     # model.to('cpu')
#     # torch.quantization.convert(model, inplace=True)
#     # return model

# class FakeQuantWrapper(nn.Module):
#     def __init__(self, module, num_bits=8):
#         super().__init__()
#         self.module = module
#         self.num_bits = num_bits

#     def forward(self, x):
#         scale = x.abs().max() / (2 ** (self.num_bits - 1) - 1 + 1e-8)
#         x_q = torch.round(x / scale) * scale
#         return self.module(x_q)


# def apply_static_quant(model, calib_loader, device, num_bits=8):
#     for name, module in model.named_children():
#         if isinstance(module, (nn.Conv2d, nn.Linear)):
#             setattr(model, name, FakeQuantWrapper(module, num_bits))
#         else:
#             apply_static_quant(module, calib_loader, device, num_bits)
#     return model


# def apply_qat_and_train(model, train_loader, test_loader, device,
#                         epochs=3, lr=1e-4, num_bits=8):
#     for name, module in model.named_children():
#         if isinstance(module, (nn.Conv2d, nn.Linear)):
#             setattr(model, name, FakeQuantWrapper(module, num_bits))
#         else:
#             apply_qat_and_train(module, train_loader, test_loader, device,
#                                 epochs=0, lr=lr, num_bits=num_bits)

#     model.to(device)
#     opt = torch.optim.AdamW(model.parameters(), lr=lr)
#     loss_fn = nn.CrossEntropyLoss()

#     for ep in range(epochs):
#         model.train()
#         for xb, yb in train_loader:
#             xb, yb = xb.to(device), yb.to(device)
#             opt.zero_grad()
#             preds = model(xb)
#             loss = loss_fn(preds, yb)
#             loss.backward()
#             opt.step()
#     return model


# def evaluate_model(model, device, test_loader):
#     model.to(device)
#     model.eval()
#     correct = 0; total = 0
#     with torch.no_grad():
#         for xb, yb in test_loader:
#             xb, yb = xb.to(device), yb.to(device)
#             logits = model(xb)
#             pred = logits.argmax(1)
#             correct += (pred == yb).sum().item(); total += yb.size(0)
#     return 100.0 * correct / total
