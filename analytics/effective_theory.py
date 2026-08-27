"""
Effective Theory of Representation Learning for Grokking.
Based on Liu et al. (NeurIPS 2022) "Towards Understanding Grokking: An Effective Theory of Representation Learning"
"""

import copy
import numpy as np
import torch


def generate_addition_dataset(p=10):
    """
    Generate dataset for commutative addition a + b (abelian group structure).
    Total unique non-ordered pairs: p * (p + 1) // 2.
    """
    all_num = p * (p + 1) // 2
    d0_id = []
    xx_id = []
    yy_id = []
    for i in range(p):
        for j in range(i, p):
            d0_id.append((i, j))
            xx_id.append(i)
            yy_id.append(j)

    xx_id = np.array(xx_id)
    yy_id = np.array(yy_id)
    inputs_id = np.transpose(np.array([xx_id, yy_id]))
    out_id = xx_id + yy_id

    return all_num, d0_id, inputs_id, out_id


def build_parallelogram_matrix(p=10):
    """
    Construct the full set of permissible parallelograms P0 and the algebraic constraint matrix A.
    Row in A: E_i + E_j - E_m - E_n = 0 when i + j == m + n.
    """
    all_num = p * (p + 1) // 2
    d0_id = []
    for i in range(p):
        for j in range(i, p):
            d0_id.append((i, j))

    p0 = []
    p0_id = []
    ii = 0
    for i in range(all_num):
        for j in range(i + 1, all_num):
            if np.sum(d0_id[i]) == np.sum(d0_id[j]):
                p0.append({d0_id[i], d0_id[j]})
                p0_id.append(ii)
                ii += 1

    p0_num = len(p0_id)
    a_matrix = []
    for i1 in range(p0_num):
        i, j = list(p0[i1])[0]
        m, n = list(p0[i1])[1]
        if i + j == m + n:
            x = np.zeros(p, dtype=float)
            x[i] += 1.0
            x[j] += 1.0
            x[m] -= 1.0
            x[n] -= 1.0
            a_matrix.append(x)

    a_matrix = np.array(a_matrix)
    return p0, p0_id, a_matrix, d0_id


def analyze_representation_geometry(train_id, p0, p0_id, a_matrix, d0_id, all_num):
    """
    Perform null-space analysis, determine induced parallelograms P(D),
    effective degrees of freedom (dof = null_dim - 2), and ideal achievable accuracy Dbar(D).
    """
    # Parallelograms fully contained in training set D
    p0d_id = []
    ii = 0
    for i in range(all_num):
        for j in range(i + 1, all_num):
            if np.sum(d0_id[i]) == np.sum(d0_id[j]):
                if i in train_id and j in train_id:
                    p0d_id.append(ii)
                ii += 1

    p0d_c_id = set(p0_id) - set(p0d_id)

    if len(p0d_id) == 0:
        null_dim = a_matrix.shape[1]
        pd_id = []
        eigs = np.zeros(a_matrix.shape[1])
    else:
        mat = a_matrix[p0d_id]
        eigs = np.linalg.eigh(np.matmul(mat.T, mat))[0]
        null_dim = int(np.sum(eigs < 1e-8))

        pd_id = []
        for i in p0d_c_id:
            p0d_id_aug = copy.deepcopy(p0d_id)
            p0d_id_aug.append(i)
            mat_aug = a_matrix[p0d_id_aug]
            null_dim_aug = int(
                np.sum(np.linalg.eigh(np.matmul(mat_aug.T, mat_aug))[0] < 1e-8)
            )
            if null_dim_aug == null_dim:
                pd_id.append(i)

        pd_id = pd_id + p0d_id

    pd = [p0[i] for i in pd_id]
    test_id = np.array(list(set(np.arange(all_num)) - set(train_id)))

    # Calculate Dbar (generalizable elements given induced representation structure)
    dbar_id = list(copy.deepcopy(train_id))
    for i1 in test_id:
        for j1 in train_id:
            i, j = d0_id[i1]
            m, n = d0_id[j1]
            if {(i, j), (m, n)} in pd:
                dbar_id.append(i1)
                break

    dbar_id = list(set(dbar_id))
    test_count = max(1, len(test_id))
    acc_ideal = len(dbar_id) / all_num
    acc_ideal_test = (len(dbar_id) - len(train_id)) / test_count

    # Grokking rate lambda_3 calculation from Hessian of effective loss
    if len(p0d_id) > 0:
        sorted_eigs = np.sort(eigs)
        lambda_3 = float(sorted_eigs[2]) if len(sorted_eigs) > 2 else 0.0
    else:
        lambda_3 = 0.0

    return {
        "p0d_count": len(p0d_id),
        "pd_count": len(pd_id),
        "null_dim": null_dim,
        "dof": max(0, null_dim - 2),
        "acc_ideal": acc_ideal,
        "acc_ideal_test": acc_ideal_test,
        "lambda_3": lambda_3,
        "pd": pd,
    }


def compute_effective_gradient_flow(a_sub, initial_embeddings, eta=1e-3, steps=5000, log_freq=100):
    """
    Analytical effective theory trajectory via gradient flow:
    dE/dt = -grad(l_eff(E))
    where l_eff(E) = l0(E) / Z0(E), l0 = sum_parallelograms (E_i + E_j - E_m - E_n)^2.
    """
    e = copy.deepcopy(initial_embeddings)
    # Ensure zero mean, unit norm
    e = (e - np.mean(e)) / (np.std(e) + 1e-10)

    trajectories = []
    losses = []

    for step_idx in range(steps):
        trajectories.append(copy.deepcopy(e))
        z0 = np.sum(e ** 2) + 1e-12
        ae = np.matmul(a_sub, e)
        l0 = np.sum(ae ** 2)
        losses.append(float(l0 / z0))

        temp = np.matmul(a_sub.T, ae)
        de = (2 * l0 / (z0 ** 2)) * e - (2 / z0) * temp
        e = e - eta * de

    return np.array(trajectories), np.array(losses)


def calculate_rqi(embeddings, p=10, threshold_p=0.01):
    """
    Calculate Representation Quality Index (RQI) for given p-dimensional embedding matrix.
    RQI = num_real_parallelograms / num_ideal_parallelograms.
    """
    if isinstance(embeddings, np.ndarray):
        embeddings = torch.tensor(embeddings, dtype=torch.float32)

    if embeddings.dim() == 1:
        embeddings = embeddings.unsqueeze(1)

    # Normalize embeddings
    mean = embeddings.mean(dim=0, keepdim=True)
    std = embeddings.std(dim=0, keepdim=True) + 1e-8
    norm_repr = (embeddings - mean) / std

    parallelograms = []
    for i in range(p):
        for j in range(i + 1, p):
            for m in range(j, p):
                for n in range(m + 1, p):
                    if (i + n - j - m) == 0:
                        parallelograms.append([i, n, j, m])

    if len(parallelograms) == 0:
        return 0.0

    p_tensor = torch.tensor(parallelograms, dtype=torch.long)
    v1 = norm_repr[p_tensor[:, 0]] + norm_repr[p_tensor[:, 1]]
    v2 = norm_repr[p_tensor[:, 2]] + norm_repr[p_tensor[:, 3]]
    dists = torch.mean((v1 - v2) ** 2, dim=1)

    num_real = torch.sum(dists < threshold_p).item()
    num_ideal = len(parallelograms)

    return float(num_real / num_ideal)
