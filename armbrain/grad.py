"""ArmBrain grad (v0.5, Day 6) — a tiny autograd engine, micrograd-style, in pure Python.

Every number in a model becomes a `Value` that remembers HOW it was made (its parents and the operation).
That record is the *computation graph*. `loss.backward()` walks the graph from the loss back to every knob and
applies the chain rule (Day 2) node by node, so each `Value` ends up with `.grad` = ∂loss/∂(that value).

Three rules make it work (all of backpropagation):
  1. each operation knows its own LOCAL derivative (e.g. for c = a·b:  ∂c/∂a = b,  ∂c/∂b = a)
  2. chain rule: a parent's gradient = (local derivative) × (gradient of the child)
  3. gradients ADD (+=) when a value is used more than once (two paths to the loss → two contributions)
The walk must visit a node only after everything that used it: a topological order of the graph, reversed.

Same idea as PyTorch's autograd (Day 8), minus tensors and the GPU. Inspired by Karpathy's micrograd (MIT).
"""
from __future__ import annotations

import math


class Value:
    """One scalar in the graph: data (the number), grad (∂loss/∂this), and how it was made."""

    def __init__(self, data: float, _parents: tuple = (), _op: str = "", label: str = ""):
        self.data = float(data)
        self.grad = 0.0                     # ∂loss/∂self, filled in by backward()
        self._backward = lambda: None       # pushes self.grad into the parents' .grad (set by each op)
        self._prev = set(_parents)
        self._op = _op
        self.label = label

    def __repr__(self) -> str:
        return f"Value({self.label + '=' if self.label else ''}{self.data:.4f}, grad={self.grad:.4f})"

    # ---- operations: each computes the forward number AND stores its local backward rule ----
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():                    # ∂(a+b)/∂a = 1, ∂(a+b)/∂b = 1: '+' passes the gradient through
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():                    # ∂(a·b)/∂a = b, ∂(a·b)/∂b = a: '×' swaps the inputs
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __pow__(self, k):
        assert isinstance(k, (int, float)), "only constant powers"
        out = Value(self.data ** k, (self,), f"**{k}")

        def _backward():                    # ∂(aᵏ)/∂a = k·aᵏ⁻¹
            self.grad += k * self.data ** (k - 1) * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward():                    # ∂tanh(a)/∂a = 1 − tanh²(a)
            self.grad += (1 - t * t) * out.grad
        out._backward = _backward
        return out

    def relu(self):
        out = Value(max(0.0, self.data), (self,), "relu")

        def _backward():                    # slope 1 where a > 0, else 0
            self.grad += (1.0 if self.data > 0 else 0.0) * out.grad
        out._backward = _backward
        return out

    def sigmoid(self):
        s = 1 / (1 + math.exp(-self.data))
        out = Value(s, (self,), "σ")

        def _backward():                    # ∂σ/∂a = σ(1 − σ)  (Day 4)
            self.grad += s * (1 - s) * out.grad
        out._backward = _backward
        return out

    def exp(self):
        e = math.exp(self.data)
        out = Value(e, (self,), "exp")

        def _backward():
            self.grad += e * out.grad
        out._backward = _backward
        return out

    def log(self):
        out = Value(math.log(self.data), (self,), "log")

        def _backward():
            self.grad += (1 / self.data) * out.grad
        out._backward = _backward
        return out

    # ---- conveniences built from the ops above (so they need no backward rule of their own) ----
    def __neg__(self): return self * -1
    def __sub__(self, other): return self + (-other)
    def __truediv__(self, other): return self * (other ** -1 if isinstance(other, Value) else 1.0 / other)
    def __radd__(self, other): return self + other
    def __rmul__(self, other): return self * other
    def __rsub__(self, other): return Value(other) - self
    def __rtruediv__(self, other): return Value(other) * self ** -1

    # ---- the backward pass ----
    def backward(self) -> None:
        """Fill .grad of every Value that this one depends on, by the chain rule."""
        order, seen = [], set()

        def visit(v):                       # topological sort: a node is listed after all its parents
            if v not in seen:
                seen.add(v)
                for p in v._prev:
                    visit(p)
                order.append(v)
        visit(self)
        self.grad = 1.0                     # ∂loss/∂loss = 1: the seed
        for v in reversed(order):           # from the loss back to the leaves
            v._backward()


def topo(root: Value) -> list[Value]:
    """The graph's nodes in topological order (leaves first), for printing."""
    order, seen = [], set()

    def visit(v):
        if v not in seen:
            seen.add(v)
            for p in sorted(v._prev, key=lambda q: q.label):
                visit(p)
            order.append(v)
    visit(root)
    return order


def numeric_grad(f, xs: list[float], i: int, h: float = 1e-6) -> float:
    """Central-difference check of ∂f/∂xᵢ (Day 1's slope by nudging): the test every autograd must pass."""
    up = xs.copy(); up[i] += h
    dn = xs.copy(); dn[i] -= h
    return (f(*up) - f(*dn)) / (2 * h)
