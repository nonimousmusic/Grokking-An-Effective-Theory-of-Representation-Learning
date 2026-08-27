# Towards Understanding Grokking: An Effective Theory of Representation Learning

[![NeurIPS 2022](https://img.shields.io/badge/NeurIPS-2022-blue.svg)](https://arxiv.org/abs/2205.10343)
[![arXiv](https://img.shields.io/badge/arXiv-2205.10343-b31b1b.svg)](https://arxiv.org/abs/2205.10343)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-brightgreen.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An academic reproduction and analytical suite for the paper **"Towards Understanding Grokking: An Effective Theory of Representation Learning"** (NeurIPS 2022) by Ziming Liu, Ouail Kitouni, Niklas Nolte, Eric J. Michaud, Max Tegmark, and Mike Williams.

---

## 🔬 Core Scientific Discoveries

```
                      [Microscopic Theory]                             [Macroscopic Thermodynamics]
                 Parallelogram Constraints                       4-Phase Hyperparameter Diagrams
       E_i + E_j = E_m + E_n  (when i+j = m+n)            Comprehension | Grokking | Memorization | Confusion
                          │                                                       │
                          ▼                                                       ▼
            Null-Space Phase Transition                              The "Goldilocks Zone"
        r_c ≈ 0.40  (DOF drops from >0 to 0)                    η_repr ≥ η_dec + Regularized Decoder
                          │                                                       │
                          ▼                                                       ▼
          Grokking Rate λ_3 & Timescale                          De-delayed Generalization & 2D PCA Ring
           t_h ~ 1 / (λ_3 · η_repr)                                 Entropy Collapse S(t) in Z_53
```

This repository unifies the microscopic physics and macroscopic thermodynamics of neural network grokking:

1. **Origin of Generalization**: Models generalize because training under injective decoders forces **structured parallelogram representations** ($\mathbf{E}_i + \mathbf{E}_j = \mathbf{E}_m + \mathbf{E}_n$).
2. **Critical Dataset Size ($r_c \approx 0.40$)**: The algebraic constraint matrix $\mathbf{A}(P(D))$ undergoes a rank phase transition at $r_c \approx 0.40$. Below $r_c$, the degrees of freedom $\text{DOF} > 0$ (infinitely many degenerate non-linear ground states). Above $r_c$, $\text{DOF} = 0$, proving that the linear structure is the unique algebraic ground state.
3. **Grokking Rate $\lambda_3$**: The embedding dynamics obey gradient flow on an effective potential $\ell_{\text{eff}} = \frac{1}{2}\mathbf{R}^T \mathbf{H} \mathbf{R}$. The smallest non-zero Hessian eigenvalue $\lambda_3$ dictates the grokking timescale $t_h \sim 1/(\lambda_3 \eta_{\text{repr}})$.
4. **The 4 Universal Phases**:
   - **Comprehension**: Fast representation learning ($\eta_{\text{repr}} \ge \eta_{\text{dec}}$) with regularized decoder $\to$ immediate generalization.
   - **Grokking**: Representation learning slower than decoder memorization $\to$ delayed generalization.
   - **Memorization (Overfitting)**: Decoder fits training data, but representation never forms.
   - **Confusion**: Failure to fit even the training set.

---

## 📁 Repository Structure

```
├── analytics/
│   ├── effective_theory.py       # Algebraic constraint matrix, null-space analysis, RQI & Hessian eigenspectrum
│   ├── toy_experiments.py        # PyTorch DEC / NET training with dual optimizers & trajectory tracking
│   ├── transformer_grokking.py   # Transformer modular arithmetic (Z_53), 2D PCA ring & entropy S(t)
│   ├── phase_diagram_engine.py   # 2D sweeps over (η_repr, η_dec) and (η_dec, λ_dec) classifying 4 phases
│   └── plot_paper_figures.py     # Master publication figure generator (Figures 1-7)
├── docs/
│   ├── THEORY_AND_DERIVATIONS.md # Deep mathematical proofs, null-space derivations & conservation laws
│   └── REPRODUCTION_GUIDE.md     # Detailed reproduction instructions and hyperparameter reference
├── figures/                      # High-resolution generated publication figures (PNG / 300 DPI)
├── notebooks/
│   ├── 01_Effective_Theory_and_Phase_Transitions.ipynb # Critical fraction r_c & nullity
│   ├── 02_Representation_Dynamics_and_RQI.ipynb       # Continuous gradient flow vs NN
│   ├── 03_Universal_Phase_Diagrams.ipynb              # 4-phase hyperparameter heatmaps
│   └── 04_Transformer_Modular_Grokking.ipynb          # Modulo-53 addition & PCA circle
├── tests/
│   └── test_grokking.py          # Automated verification test suite
└── toy/, scripts/, phase_diagram_plot/ # Original repository code & baseline datasets
```

---

## 📊 Replicated Paper Figures

All figures can be reproduced directly using:
```bash
python -m analytics.plot_paper_figures
```

| Paper Figure | Scientific Subject | Saved Output |
| :--- | :--- | :--- |
| **Figure 1** | Emergence of 2D Cyclic Representation $\mathbb{Z}_{53}$ During Grokking | [`figures/figure1_transformer_circle.png`](figures/figure1_transformer_circle.png) |
| **Figure 2** | Geometric Parallelogram Representation & Circle Manifold | [`figures/figure2_parallelograms.png`](figures/figure2_parallelograms.png) |
| **Figure 3** | Ideal Upper Bound $\overline{\text{Acc}}$ vs Empirical Test Accuracy | [`figures/figure3_ideal_vs_real_acc.png`](figures/figure3_ideal_vs_real_acc.png) |
| **Figure 4** | Nullity Phase Transition ($r_c \approx 0.40$) & Grokking Steps Divergence | [`figures/figure4_nullity_phase_transition.png`](figures/figure4_nullity_phase_transition.png) |
| **Figure 5** | Grokking Rate $\lambda_3$ & Microscopic Timescale $t_h \sim 1/(\lambda_3 \eta)$ | [`figures/figure5_grokking_rate_lambda3.png`](figures/figure5_grokking_rate_lambda3.png) |
| **Figure 6** | Universal 4-Phase Learning Diagrams & The Goldilocks Zone | [`figures/figure6_phase_diagrams.png`](figures/figure6_phase_diagrams.png) |
| **Figure 7** | Transformer Grokking Dynamics & Explained Variance Entropy $S(t)$ | [`figures/figure7_transformer_grokking_dynamics.png`](figures/figure7_transformer_grokking_dynamics.png) |

---

## 🚀 Quick Start & Usage

### 1. Installation
```bash
git clone https://github.com/ejmichaud/grokking-squared.git
cd grokking-squared
pip install torch numpy scipy scikit-learn matplotlib seaborn
```

### 2. Run Automated Verification Tests
```bash
python -m unittest discover -s tests
```

### 3. Run a Toy Grokking Experiment in Python
```python
from analytics.toy_experiments import run_addition_experiment

# Train toy addition model with delayed generalization
res = run_addition_experiment(
    p=10,
    train_fraction=0.82,
    eta_reprs=1e-3,
    eta_dec=1e-4,
    weight_decay_dec=0.0,
    steps=4000,
    seed=58,
)

print(f"Phase Detected: {res['phase']}")
print(f"Train Convergence Step: {res['iter_train']}")
print(f"Grokking Step: {res['iter_test']}")
print(f"Representation Quality Index (RQI): {res['rqi'][-1]:.4f}")
```

### 4. Interactive Jupyter Notebooks
Launch Jupyter:
```bash
jupyter notebook notebooks/
```
Explore:
- `01_Effective_Theory_and_Phase_Transitions.ipynb`
- `02_Representation_Dynamics_and_RQI.ipynb`
- `03_Universal_Phase_Diagrams.ipynb`
- `04_Transformer_Modular_Grokking.ipynb`

---

## 📚 Detailed Documentation
- [Mathematical Theory & Derivations (`docs/THEORY_AND_DERIVATIONS.md`)](docs/THEORY_AND_DERIVATIONS.md)
- [Reproduction & Execution Guide (`docs/REPRODUCTION_GUIDE.md`)](docs/REPRODUCTION_GUIDE.md)

---

## 📜 Citation
```bibtex
@article{liu2022towards,
  title={Towards Understanding Grokking: An Effective Theory of Representation Learning},
  author={Liu, Ziming and Kitouni, Ouail and Nolte, Niklas and Michaud, Eric J and Tegmark, Max and Williams, Mike},
  journal={Advances in Neural Information Processing Systems (NeurIPS)},
  volume={35},
  year={2022}
}
```
