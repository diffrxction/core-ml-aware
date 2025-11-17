import torch, time, os
import torch.nn as nn
import torchvision.transforms as T
from torchvision import datasets, models
import numpy as np

def get_cifar10_loaders(batch_size=128, num_workers=2, calibrate_subset=1000):
    transform_train = T.Compose([T.RandomResizedCrop(32), T.RandomHorizontalFlip(), T.ToTensor()])
    transform_test  = T.Compose([T.Resize(32), T.ToTensor()])
    train = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform_train)
    test  = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform_test)
    train_loader = torch.utils.data.DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader  = torch.utils.data.DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    calib_loader = torch.utils.data.DataLoader(torch.utils.data.Subset(train, range(min(len(train), calibrate_subset))),
                                               batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, test_loader, calib_loader

def measure_inference_latency(model, device, loader, warmup=10, iters=50):
    model.eval()
    timings = []
    with torch.no_grad():

        it = iter(loader)
        for _ in range(warmup):
            try:
                xb, _ = next(it)
            except StopIteration:
                it = iter(loader); xb, _ = next(it)
            xb = xb.to(device)
            _ = model(xb)
            if device.type == 'cuda': torch.cuda.synchronize()

        it = iter(loader)
        for _ in range(iters):
            try:
                xb, _ = next(it)
            except StopIteration:
                it = iter(loader); xb, _ = next(it)
            xb = xb.to(device)
            torch.cuda.synchronize() if device.type == 'cuda' else None
            t0 = time.time()
            _ = model(xb)
            if device.type == 'cuda': torch.cuda.synchronize()
            t1 = time.time()
            timings.append((t1 - t0) * 1000.0)  # ms
    return float(np.mean(timings)), float(np.std(timings))

def model_file_size_MB(model_path):
    return os.path.getsize(model_path) / (1024**2)

def apply_static_quant(model, calib_loader, device, backend='fbgemm'):
    model.to('cpu')
    model.eval()
    model.qconfig = torch.quantization.get_default_qconfig(backend)
    torch.quantization.prepare(model, inplace=True)
    with torch.no_grad():
        for xb, _ in calib_loader:
            model(xb)
    torch.quantization.convert(model, inplace=True)
    return model

def apply_qat_and_train(model, train_loader, test_loader, device, epochs=3, lr=1e-4, backend='fbgemm'):
    model.to('cpu')
    model.train()
    model.qconfig = torch.quantization.get_default_qat_qconfig(backend)
    torch.quantization.prepare_qat(model, inplace=True)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for ep in range(epochs):
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = nn.CrossEntropyLoss()(logits, yb)
            loss.backward(); opt.step()

    model.to('cpu')
    torch.quantization.convert(model, inplace=True)
    return model

def evaluate_model(model, device, test_loader):
    model.to(device)
    model.eval()
    correct = 0; total = 0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            pred = logits.argmax(1)
            correct += (pred == yb).sum().item(); total += yb.size(0)
    return 100.0 * correct / total
