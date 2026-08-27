# Mathematical Theory & Analytical Derivations

## Towards Understanding Grokking: An Effective Theory of Representation Learning
*NeurIPS 2022 — Ziming Liu, Ouail Kitouni, Niklas Nolte, Eric J. Michaud, Max Tegmark, Mike Williams*

---

## 1. Problem Formulation

Consider an algorithmic binary operation dataset:
$$\circ: \mathcal{S} \times \mathcal{S} \to \mathcal{S}, \quad (a, b) \mapsto c = a \circ b$$
where symbols $a, b \in \{0, 1, \dots, p-1\}$ are mapped to trainable embedding vectors $\mathbf{E}_a, \mathbf{E}_b \in \mathbb{R}^{d_{\text{in}}}$.

### Model Architecture
The network predicts the output vector $\mathbf{Y}_c \in \mathbb{R}^{d_{\text{out}}}$ using an additive composition followed by a nonlinear decoder $\text{Dec}: \mathbb{R}^{d_{\text{in}}} \to \mathbb{R}^{d_{\text{out}}}$:
$$(a, b) \mapsto \text{Dec}(\mathbf{E}_a + \mathbf{E}_b)$$
where both the embedding table $\mathbf{R} = [\mathbf{E}_0, \mathbf{E}_1, \dots, \mathbf{E}_{p-1}] \in \mathbb{R}^{p \times d_{\text{in}}}$ and the parameters $\theta_{\text{dec}}$ of the decoder MLP are trained via gradient descent.

---

## 2. Microscopic Analysis: The Formation of Parallelograms

### Definition 1 ($\delta$-Parallelogram)
A 4-tuple of symbol indices $(i, j, m, n)$ forms a $\delta$-parallelogram in representation $\mathbf{R}$ if:
$$\|(\mathbf{E}_i + \mathbf{E}_j) - (\mathbf{E}_m + \mathbf{E}_n)\|^2 \le \delta$$

### Proposition 1 (Permissible Parallelograms)
When training loss is zero ($\mathcal{L}_{\text{train}} = 0$) and the target output mapping $c \mapsto \mathbf{Y}_c$ is non-degenerate:
$$(\mathbf{E}_i + \mathbf{E}_j = \mathbf{E}_m + \mathbf{E}_n) \implies (i + j = m + n)$$

**Proof:**  
Suppose $\mathbf{E}_i + \mathbf{E}_j = \mathbf{E}_m + \mathbf{E}_n$ but $i + j \ne m + n$. Then:
$$\mathbf{Y}_{i+j} = \text{Dec}(\mathbf{E}_i + \mathbf{E}_j) = \text{Dec}(\mathbf{E}_m + \mathbf{E}_n) = \mathbf{Y}_{m+n}$$
Since $i+j \ne m+n$, the true targets $\mathbf{Y}_{i+j} \ne \mathbf{Y}_{m+n}$ almost surely under random template regression or one-hot classification, leading to a non-zero loss contradiction. $\blacksquare$

### Proposition 2 (Decoder Injectivity Induces Parallelograms)
If a training dataset $D$ contains two pairs $(i, j)$ and $(m, n)$ such that $i + j = m + n$, and the trained decoder $\text{Dec}^*$ is injective on the image of embeddings, then the learned representation $\mathbf{R}^*$ satisfies:
$$\mathbf{E}_i + \mathbf{E}_j = \mathbf{E}_m + \mathbf{E}_n$$

**Proof:**  
Zero training loss implies $\text{Dec}^*(\mathbf{E}_i + \mathbf{E}_j) = \mathbf{Y}_{i+j} = \mathbf{Y}_{m+n} = \text{Dec}^*(\mathbf{E}_m + \mathbf{E}_n)$. By injectivity of $\text{Dec}^*$, $\mathbf{E}_i + \mathbf{E}_j = \mathbf{E}_m + \mathbf{E}_n$. $\blacksquare$

---

## 3. Algebraic Null-Space Theory & Critical Threshold $r_c$

Each permissible parallelogram $(i, j, m, n)$ defines a linear constraint on the embedding matrix:
$$\mathbf{E}_i + \mathbf{E}_j - \mathbf{E}_m - \mathbf{E}_n = 0$$

Let $\mathbf{A}(P_0) \in \mathbb{R}^{|P_0| \times p}$ be the coefficient matrix of all permissible parallelograms. For commutative addition with $p$ symbols, $|P_0| = \frac{p(p-1)(p-2)}{6}$.

Given a training set $D \subset D_0$, let $P_0(D)$ be the set of parallelograms with all 4 samples contained in $D$. The algebraic constraint submatrix is $\mathbf{A}_D = \mathbf{A}(P_0(D))$.

### Degrees of Freedom (DOF)
The null space dimension $n_0 = \text{nullity}(\mathbf{A}_D)$ satisfies $n_0 \ge 2$ because any linear transformation $\mathbf{E}_k = \mathbf{a} + k\mathbf{b}$ satisfies all addition parallelogram constraints ($\mathbf{a}$ provides 1 translation DOF, $\mathbf{b}$ provides 1 scale DOF).

$$\text{DOF} = n_0 - 2 = \text{dim}(\text{Null}(\mathbf{A}_D^T \mathbf{A}_D)) - 2$$

### The $r_c \approx 0.40$ Phase Transition
- When training fraction $r < r_c \approx 0.40$:
  $$\text{DOF} > 0 \implies \text{Infinitely many non-linear, non-generalizing representation ground states exist.}$$
- When training fraction $r \ge r_c \approx 0.40$:
  $$\text{DOF} = 0 \implies \text{The linear representation } \mathbf{E}_k = \mathbf{a} + k\mathbf{b} \text{ is the unique ground state up to affine scaling.}$$

This rigorously explains why neural networks **cannot grok below $r_c$**, regardless of training duration.

---

## 4. Effective Loss Dynamics & Grokking Rate $\lambda_3$

### Effective Potential $\ell_{\text{eff}}$
Normalized embeddings $\tilde{\mathbf{E}}_k = \frac{\mathbf{E}_k - \mu_t}{\sigma_t}$ evolve according to gradient descent on the effective loss:
$$\ell_{\text{eff}}(\mathbf{R}) = \frac{\ell_0(\mathbf{R})}{Z_0(\mathbf{R})} = \frac{1}{2} \mathbf{R}^T \mathbf{H} \mathbf{R}$$
where:
$$\ell_0(\mathbf{R}) = \sum_{(i,j,m,n) \in P_0(D)} \|(\mathbf{E}_i + \mathbf{E}_j) - (\mathbf{E}_m + \mathbf{E}_n)\|^2 = \mathbf{R}^T (\mathbf{A}_D^T \mathbf{A}_D) \mathbf{R}$$
$$Z_0(\mathbf{R}) = \sum_k \|\mathbf{E}_k\|^2 = \text{Tr}(\mathbf{R}^T \mathbf{R})$$
$$\mathbf{H} = \frac{2}{Z_0} \mathbf{A}_D^T \mathbf{A}_D$$

### Eigenspace Decomposition & Timescale
Since $\mathbf{H}$ is symmetric positive semi-definite:
$$\mathbf{H} \bar{\mathbf{v}}_i = \lambda_i \bar{\mathbf{v}}_i, \quad 0 = \lambda_1 = \lambda_2 < \lambda_3 \le \lambda_4 \le \dots \le \lambda_p$$

The continuous gradient flow dynamics decompose as:
$$\mathbf{R}(t) = \sum_{i=1}^p a_i \bar{\mathbf{v}}_i e^{-\lambda_i t}$$
- Modes 1 and 2 ($\lambda_1 = \lambda_2 = 0$) correspond to conserved center-of-mass translation and overall scale.
- Mode 3 ($\lambda_3$) is the slowest decaying non-trivial mode, defined as the **Grokking Rate**.

$$\text{Grokking Timescale } t_h = \frac{1}{\lambda_3}, \quad \text{Steps } n_h = \frac{1}{\lambda_3 \eta_{\text{repr}}}$$

---

## 5. Macroscopic 4-Phase Theory

The high-dimensional interaction between the representation learning rate $\eta_{\text{repr}}$, decoder learning rate $\eta_{\text{dec}}$, and decoder weight decay $\lambda_{\text{dec}}$ creates 4 distinct dynamical phases:

```
+------------------+-------------------------------------------------------------+
| Phase            | Dynamical Mechanism                                         |
+------------------+-------------------------------------------------------------+
| Comprehension    | η_repr ≥ η_dec + regularized decoder: representation        |
|                  | structure forms synchronously with decoder fitting.         |
+------------------+-------------------------------------------------------------+
| Grokking         | η_repr < η_dec, unregularized: decoder quickly memorizes    |
|                  | training points; representation slowly settles at rate λ_3. |
+------------------+-------------------------------------------------------------+
| Memorization     | Fast unregularized decoder permanently overfits; no         |
|                  | incentive for low-rank representation formation.           |
+------------------+-------------------------------------------------------------+
| Confusion        | Under-parameterized or insufficient learning rates prevent   |
|                  | fitting even the training set.                              |
+------------------+-------------------------------------------------------------+
```

---

## 6. Conservation Laws (Appendix F Proof)

Why do embeddings not collapse to $\mathbf{E}_0 = \dots = \mathbf{E}_{p-1} = 0$?

### Conserved Quantities:
1. **Center of Mass Momentum**:
   $$\frac{d}{dt} \left(\sum_{k=0}^{p-1} \mathbf{E}_k\right) = 0$$
   *Proof:* Each row of $\mathbf{A}$ has sum $\sum_j \mathbf{A}_{ij} = 1 + 1 - 1 - 1 = 0$, so $\mathbf{1}^T \mathbf{A}^T = \mathbf{0}$.

2. **Total Variance on Hypersphere**:
   Under scale normalization $\tilde{\mathbf{E}}$, the gradient $\nabla \ell_{\text{eff}}$ is orthogonal to the radial dilation vector $\mathbf{R}$, ensuring the representations remain on the unit variance manifold without collapsing to zero.
