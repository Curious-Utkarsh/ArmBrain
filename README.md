# ArmBrain — a robot arm's brain, built from scratch in 40 days

Kumar Utkarsh's fast-track project. One package that grows every day, from a one-number gradient-descent calibrator (Day 1) to a language-commanded SO-101 arm running a learned policy (Day 36).
Plan and day-by-day modules: [`../CURRICULUM.md`](../CURRICULUM.md) (section "The project spine").

## How the pieces fit (README v0.1, Day 7)
```
sensors ──► calib.py (motor model) ──► kinematics.py (θ → tip, exact) ──► fk_net.py (θ → tip, learned; tip → θ by IK)
                                        grasp.py (current + opening → empty / small / large)
engine:  grad.py (autograd, the reference)  ──►  nn.py (MLP)  ──►  nn_torch.py (PyTorch, Day 8), tested against both
```

| Version | Day | Module | What it does | Status |
|---|---|---|---|---|
| v0.0 | 1 | `armbrain/calib.py` | learns a motor's PWM→speed gain from logged data by gradient descent | ✅ |
| v0.1 | 2 | `calib.py` v1 | `fit_gain_offset`: gain + offset → dead-band, with feature scaling (24 steps) | ✅ |
| v0.2 | 3 | `armbrain/kinematics.py` | planar n-link forward kinematics with rotation matrices, batched (`fk_planar`, `tip`, `workspace`) | ✅ |
| v0.3 | 4 | `armbrain/grasp.py` | empty / small / large object from gripper current + opening: softmax regression with stored mean/std (`make_grasp_log`, `GraspDetector`) | ✅ |
| v0.4 | 5 | `grasp.py` v1 | `split` (60/20/20 train/val/test) + `compare_baselines`: our detector vs sklearn LogisticRegression, k-NN, tree, random forest | ✅ |
| v0.5 | 6 | `armbrain/grad.py` + `armbrain/nn.py` | own autograd engine (`Value`, topological backward, `+=` rule, `numeric_grad`) + Neuron / Layer / MLP / `mse` on top of it | ✅ |
| v0.6 | 7 | `armbrain/fk_net.py` | NumPy MLP 2→64→64→2 with hand-written matrix backprop (identical to `grad.py` up to rounding, < 1e-15) learns the arm's FK from 2,000 poses (1.4 mm test error); `ik()` = gradient descent on the input θ (1.6 mm on the real arm); `ik_analytic` reference | ✅ |
| v0.7 | 8 | `armbrain/nn_torch.py` (= nn v1) + `tests/test_nn_torch.py` | PyTorch versions: `mlp`, `from_value_mlp`, `FKNetTorch`, `train_fk` (5-line loop), `ik_torch` (autograd on θ); test proves PyTorch == `grad.py`/`nn.py` and == `fk_net`'s hand backprop (< 1e-12) | ✅ |
| … | … | see the curriculum | ⏳ |

Run (from the repo root, venv active):
```bash
cd fast-track/armbrain && python -m armbrain.calib
cd fast-track/armbrain && python -m armbrain.kinematics   # Day 3, needs numpy
cd fast-track/armbrain && python -m armbrain.grasp        # Day 4–5 (Day 5 part needs scikit-learn)
python fast-track/code/day06/neural_net.py all            # Day 6: grad.py + nn.py in action (pure Python)
cd fast-track/armbrain && python -m armbrain.fk_net       # Day 7: learned FK + check against grad.py
python fast-track/code/day07/arm_brain_week1.py all       # Day 7: recap, IK, data experiment
cd fast-track/armbrain && python -m tests.test_nn_torch   # Day 8: PyTorch == our engines (needs torch 2.15.0)
python fast-track/code/day08/pytorch_day.py all           # Day 8: tensors, autograd, nn.Module, arm, CPU vs GPU
```
