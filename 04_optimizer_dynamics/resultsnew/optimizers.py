import torch
from torch.optim import SGD, AdamW, Adagrad

class Lion(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group['lr']
            beta1, beta2 = group['betas']
            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("Lion does not support sparse gradients")
                state = self.state[p]
                if len(state) == 0:
                    state['exp_avg'] = torch.zeros_like(p)
                exp_avg = state['exp_avg']
                update = exp_avg * beta1 + grad * (1 - beta1)
                p.add_(torch.sign(update), alpha=-lr)
                exp_avg.mul_(beta2).add_(grad, alpha=1 - beta2)
        return loss


def get_optimizer(name, model_params, lr=3e-4, weight_decay=0.01):
    name = name.lower()
    if name == "adamw":
        return AdamW(model_params, lr=lr, weight_decay=weight_decay)
    elif name == "sgd":
        return SGD(model_params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    elif name == "adagrad":
        return Adagrad(model_params, lr=lr, weight_decay=weight_decay)
    elif name == "lion":
        return Lion(model_params, lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {name}")
