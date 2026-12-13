"""Day 8: PyTorch (nn_torch) must agree with our own engine (grad.py + nn.py) and with fk_net's hand-written backprop.

Run (from the armbrain folder):  python -m tests.test_nn_torch      (or: python -m pytest tests/)
"""
import numpy as np
import torch

from armbrain.fk_net import FKNet
from armbrain.nn import MLP, mse
from armbrain.nn_torch import from_value_mlp


def test_mlp_matches_value_engine():
    X = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    T = [0.0, 1.0, 1.0, 0.0]
    vm = MLP(2, [4, 1], seed=1)
    tm = from_value_mlp(vm)
    # forward + loss + backward in our engine
    loss_v = mse([vm(x) for x in X], T)
    vm.zero_grad(); loss_v.backward()
    # the same in PyTorch
    out = tm(torch.tensor(X, dtype=torch.float64)).squeeze(1)
    loss_t = ((out - torch.tensor(T, dtype=torch.float64)) ** 2).mean()
    loss_t.backward()
    assert abs(loss_t.item() - loss_v.data) < 1e-12
    gv = [p.grad for p in vm.parameters()]
    linears = [m for m in tm if isinstance(m, torch.nn.Linear)]
    gt = []
    for lin in linears:                                        # same order as MLP.parameters(): per neuron, w… then b
        for i in range(lin.out_features):
            gt += lin.weight.grad[i].tolist() + [lin.bias.grad[i].item()]
    diff = max(abs(a - b) for a, b in zip(gv, gt))
    assert diff < 1e-12, diff
    return loss_v.data, diff


def test_fk_net_matches_numpy_backprop():
    net = FKNet(hidden=8, seed=0)
    th = np.random.default_rng(0).uniform(-1, 1, (5, 2))
    y = np.random.default_rng(1).uniform(-1, 1, (5, 2))
    out = net.forward(th)
    g, _ = net.backward(2 * (out - y) / 2)                     # ∂ mean((out − y)²) / ∂out, as in FKNet.fit
    P = {k: torch.tensor(v, requires_grad=True) for k, v in net.params.items()}
    x = torch.tensor(th) / 2
    o = torch.tanh(torch.tanh(x @ P["W1"] + P["b1"]) @ P["W2"] + P["b2"]) @ P["W3"] + P["b3"]
    ((o - torch.tensor(y)) ** 2).mean().backward()
    diff = max(float(np.abs(P[k].grad.numpy() - g[k]).max()) for k in g)
    assert diff < 1e-12, diff
    return diff


if __name__ == "__main__":
    loss, d1 = test_mlp_matches_value_engine()
    print(f"✓ nn_torch MLP == grad.py/nn.py MLP: loss {loss:.6f}, max gradient difference {'< 1e-12' if d1 < 1e-12 else d1}")
    d2 = test_fk_net_matches_numpy_backprop()
    print(f"✓ PyTorch autograd == fk_net hand-written backprop: max gradient difference {'< 1e-12' if d2 < 1e-12 else d2}")
