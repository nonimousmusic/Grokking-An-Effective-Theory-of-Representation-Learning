# Reproduction & Execution Guide

This guide provides step-by-step instructions for replicating all experimental results, figures, mathematical null-space proofs, and phase diagrams from the NeurIPS 2022 paper **"Towards Understanding Grokking: An Effective Theory of Representation Learning"**.

---

## 1. Environment & Dependencies

The codebase requires Python 3.9+ and standard scientific packages:
```bash
pip install torch numpy scipy scikit-learn matplotlib seaborn
```

---

## 2. Automated Figure Reproduction

To reproduce all 7 publication-ready figures from the paper:
```bash
python -m analytics.plot_paper_figures
```

Generated outputs in [`figures/`](file:///c:/Users/admin/Desktop/work/recreating%20the%20research%20papers/grok/Grokking%20An%20Effective%20Theory%20of%20Representation%20Learning/figures/):
1. `figure1_transformer_circle.png`: $\mathbb{Z}_{53}$ 2D embedding circle evolution under Transformer grokking.
2. `figure2_parallelograms.png`: Geometric representation of linear and circular parallelogram manifolds.
3. `figure3_ideal_vs_real_acc.png`: Theoretical upper bound $\overline{\text{Acc}}$ vs empirical test accuracy.
4. `figure4_nullity_phase_transition.png`: Algebraic nullity phase transition and grokking step divergence at $r_c \approx 0.40$.
5. `figure5_grokking_rate_lambda3.png`: Grokking rate $\lambda_3$ vs data fraction and grokking timescale $t_h \sim 1/(\lambda_3 \eta)$.
6. `figure6_phase_diagrams.png`: 4-phase diagrams (Comprehension, Grokking, Memorization, Confusion).
7. `figure7_transformer_grokking_dynamics.png`: Train/test grokking trajectories and Explained Variance Entropy collapse $S(t)$.

---

## 3. Running Unit Tests

To run the automated verification suite:
```bash
python -m unittest discover -s tests
```

---

## 4. Running Custom Experiments in Python

### (A) Fast Toy Addition Experiment
```python
from analytics.toy_experiments import run_addition_experiment

# Run addition experiment with p=10, 80% training data
results = run_addition_experiment(
    p=10,
    train_fraction=0.8,
    eta_reprs=1e-3,
    eta_dec=1e-4,
    weight_decay_dec=0.0,
    steps=5000,
    seed=42,
)

print(f"Phase: {results['phase']}")
print(f"Steps to train acc: {results['iter_train']}")
print(f"Steps to test acc (grokking): {results['iter_test']}")
print(f"Final RQI: {results['rqi'][-1]:.4f}")
```

### (B) Algebraic Null-Space & DOF Analysis
```python
from analytics.effective_theory import (
    generate_addition_dataset,
    build_parallelogram_matrix,
    analyze_representation_geometry,
)
import numpy as np

p = 10
all_num, d0_id, _, _ = generate_addition_dataset(p=p)
p0, p0_id, a_matrix, _ = build_parallelogram_matrix(p=p)

# Select random 45 training samples (r = 45/55 ≈ 0.82)
train_id = np.random.choice(all_num, 45, replace=False)
geom = analyze_representation_geometry(train_id, p0, p0_id, a_matrix, d0_id, all_num)

print(f"Permissible Parallelograms in D: {geom['p0d_count']}")
print(f"Induced Parallelograms: {geom['pd_count']}")
print(f"Degrees of Freedom (DOF): {geom['dof']}")
print(f"Ideal Test Accuracy (Dbar): {geom['acc_ideal_test']*100:.1f}%")
print(f"Grokking Rate lambda_3: {geom['lambda_3']:.4f}")
```

### (C) Transformer Modular Addition ($\mathbb{Z}_{53}$)
```python
from analytics.transformer_grokking import run_modular_grokking_experiment

history = run_modular_grokking_experiment(
    p=53,
    train_fraction=0.5,
    steps=4000,
    lr=1e-3,
    weight_decay_dec=1.0,
    seed=42,
)

print(f"Final Train Acc: {history['acc_train'][-1]:.4f}")
print(f"Final Test Acc: {history['acc_test'][-1]:.4f}")
print(f"Final PCA Entropy: {history['pca_entropy'][-1]:.4f}")
```
