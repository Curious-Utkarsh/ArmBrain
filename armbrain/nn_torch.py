"""ArmBrain nn v1 (v0.7, Day 8) — the same networks in PyTorch, proven equal to our own engine.

Day 6 built Value → Neuron → Layer → MLP by hand (grad.py, nn.py). Day 7 wrote backprop in NumPy matrices (fk_net.py).
PyTorch gives us the same three things, industrial-strength:
    torch.Tensor + requires_grad   = grad.Value, for whole arrays, on CPU or GPU
    nn.Linear / nn.Sequential      = nn.Layer / nn.MLP  (a Linear layer is  x @ W.T + b)
    loss.backward(), optim.SGD     = Value.backward(), MLP.step()
`from_value_mlp` copies the weights of a Day 6 MLP into a PyTorch one, so `tests/test_nn_torch.py` can check that
both produce the same outputs, loss and gradients. That is the "no black box" guarantee for everything that follows.
"""
from __future__ import annotations

import torch
from torch import nn

ACTS = {"tanh": nn.Tanh, "relu": nn.ReLU, "sigmoid": nn.Sigmoid}


def mlp(n_in: int, sizes: list[int], act: str = "tanh") -> nn.Sequential:
    """MLP(2, [4, 1]) → Linear(2,4) → Tanh → Linear(4,1). Same shape convention as armbrain.nn.MLP (last layer linear)."""
    dims, layers = [n_in] + sizes, []
    for i in range(len(sizes)):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(sizes) - 1:
            layers.append(ACTS[act]())
    return nn.Sequential(*layers)


def from_value_mlp(vm, act: str = "tanh") -> nn.Sequential:
    """A PyTorch copy of a Day 6 `armbrain.nn.MLP`, weight for weight (float64 so the comparison is exact)."""
    sizes = [len(layer.neurons) for layer in vm.layers]
    net = mlp(len(vm.layers[0].neurons[0].w), sizes, act).double()
    linears = [m for m in net if isinstance(m, nn.Linear)]
    with torch.no_grad():
        for lin, layer in zip(linears, vm.layers):
            lin.weight.copy_(torch.tensor([[w.data for w in n.w] for n in layer.neurons], dtype=torch.float64))   # row i = neuron i's weights
            lin.bias.copy_(torch.tensor([n.b.data for n in layer.neurons], dtype=torch.float64))
    return net


class FKNetTorch(nn.Module):
    """Day 7's fk_net (2 → 64 tanh → 64 tanh → 2) as an nn.Module. No hand-written backward: autograd does it."""

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(2, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 2))

    def forward(self, th):                       # θ in radians → tip in decimetres (same scaling as fk_net)
        return self.body(th / 2.0)


def train_fk(model, th, xy_dm, steps: int = 4000, lr: float = 0.1, momentum: float = 0.9, batch: int = 256, seed: int = 0, log=()):
    """The 5-line PyTorch training loop, on Day 7's data. Returns the loss history."""
    g = torch.Generator(device=th.device).manual_seed(seed)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    hist = []
    for t in range(steps):
        idx = torch.randint(0, len(th), (batch,), generator=g, device=th.device)
        loss = ((model(th[idx]) - xy_dm[idx]) ** 2).mean()    # 1. forward + loss
        opt.zero_grad()                                        # 2. clear old gradients (they add up, Day 6)
        loss.backward()                                        # 3. backprop through the graph PyTorch recorded
        opt.step()                                             # 4. every parameter: p -= lr · (momentum-smoothed) grad
        hist.append(loss.item())                               # 5. .item(): tensor → plain Python number
        if t in log:
            print(f"    step {t:5d}   batch loss {loss.item():.5f}")
    return hist


def ik_torch(model, target_dm, th0, steps: int = 300, lr: float = 0.05, lo=None, hi=None):
    """Day 7's IK with autograd: θ is a leaf tensor with requires_grad; the weights are frozen (requires_grad_(False))."""
    for p in model.parameters():
        p.requires_grad_(False)
    th = th0.clone().requires_grad_(True)
    for _ in range(steps):
        loss = ((model(th) - target_dm) ** 2).sum()
        loss.backward()
        with torch.no_grad():                                   # the update itself must not be recorded in the graph
            th -= lr * th.grad
            if lo is not None:
                th.copy_(torch.maximum(torch.minimum(th, hi), lo))
        th.grad = None
    for p in model.parameters():
        p.requires_grad_(True)
    return th.detach()
