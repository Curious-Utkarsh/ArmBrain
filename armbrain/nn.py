"""ArmBrain nn (v0, Day 6) — neurons, layers and an MLP on top of grad.Value, in pure Python.

A neuron:  out = act(w₁x₁ + w₂x₂ + … + b)     a weighted sum (Day 2's line) + a non-linearity
A layer:   many neurons reading the same inputs  (in matrix form: act(W·x + b), Day 3's @)
An MLP:    layers in a row; layer k's outputs are layer k+1's inputs. Forward propagation = run them in order.
Day 8 rewrites this in PyTorch (nn.Linear, nn.Sequential) and tests that both give the same numbers.
"""
from __future__ import annotations

import random

from .grad import Value


class Neuron:
    def __init__(self, n_in: int, act: str = "tanh", rng: random.Random | None = None):
        rng = rng or random
        self.w = [Value(rng.uniform(-1, 1), label="w") for _ in range(n_in)]
        self.b = Value(0.0, label="b")
        self.act = act

    def __call__(self, x):
        z = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)      # weighted sum + bias
        return {"tanh": z.tanh, "relu": z.relu, "sigmoid": z.sigmoid}.get(self.act, lambda: z)()

    def parameters(self):
        return self.w + [self.b]


class Layer:
    def __init__(self, n_in: int, n_out: int, act: str = "tanh", rng=None):
        self.neurons = [Neuron(n_in, act, rng) for _ in range(n_out)]

    def __call__(self, x):
        out = [n(x) for n in self.neurons]
        return out[0] if len(out) == 1 else out

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]


class MLP:
    """MLP(2, [4, 1]) = 2 inputs → 4 hidden tanh neurons → 1 output. The last layer is linear by default."""

    def __init__(self, n_in: int, sizes: list[int], act: str = "tanh", out_act: str = "linear", seed: int = 0):
        rng = random.Random(seed)
        dims = [n_in] + sizes
        self.layers = [Layer(dims[i], dims[i + 1], act if i < len(sizes) - 1 else out_act, rng) for i in range(len(sizes))]

    def __call__(self, x):
        for layer in self.layers:          # forward propagation, layer by layer
            x = layer(x if isinstance(x, list) else [x])
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0.0                    # gradients ADD up (+=), so clear them before every backward pass

    def step(self, lr: float):
        for p in self.parameters():
            p.data -= lr * p.grad           # Day 1's update, for every knob at once


def mse(preds, targets) -> Value:
    """Mean squared error over a list of (Value or list-of-Value) predictions."""
    errs = []
    for p, t in zip(preds, targets):
        if isinstance(p, list):
            errs += [(pi - ti) ** 2 for pi, ti in zip(p, t)]
        else:
            errs.append((p - t) ** 2)
    return sum(errs, Value(0.0)) / len(errs)
