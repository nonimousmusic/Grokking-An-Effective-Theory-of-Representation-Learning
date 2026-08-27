"""
Toy Model Neural Network Training & Analysis.
Supports Addition (Regression with random vectors / Classification with Cross Entropy)
and 1D / 2D representation dynamics tracking.
"""

import copy
import numpy as np
import torch
import torch.nn as nn
from .effective_theory import (
    generate_addition_dataset,
    build_parallelogram_matrix,
    analyze_representation_geometry,
    calculate_rqi,
    compute_effective_gradient_flow,
)


class DecoderMLP(nn.Module):
    """2-hidden layer MLP Decoder with Tanh activation"""
    def __init__(self, reprs_dim, output_dim, width=200):
        super(DecoderMLP, self).__init__()
        self.l1 = nn.Linear(reprs_dim, width)
        self.l2 = nn.Linear(width, width)
        self.l3 = nn.Linear(width, output_dim)

    def forward(self, x):
        h1 = torch.tanh(self.l1(x))
        h2 = torch.tanh(self.l2(h1))
        out = self.l3(h2)
        return out


class AddToyModel(nn.Module):
    """Toy model with additive composition: (a, b) -> Dec(E_a + E_b)"""
    def __init__(self, reprs_dim, output_dim, width=200):
        super(AddToyModel, self).__init__()
        self.decoder = DecoderMLP(reprs_dim, output_dim, width)

    def forward(self, reprs, x_indices):
        e1 = reprs[x_indices[:, 0]]
        e2 = reprs[x_indices[:, 1]]
        e_sum = e1 + e2
        return self.decoder(e_sum)


def run_addition_experiment(
    p=10,
    reprs_dim=1,
    output_dim=30,
    train_fraction=0.8,
    seed=58,
    steps=5000,
    eff_steps=5000,
    batch_size=None,
    init_scale_reprs=1.0,
    init_scale_nn=1.0,
    label_scale=1.0,
    eta_reprs=1e-3,
    eta_dec=1e-4,
    log_freq=50,
    width=200,
    weight_decay_reprs=0.0,
    weight_decay_dec=0.0,
    threshold_train_acc=0.9,
    threshold_test_acc=0.9,
    threshold_rqi=0.95,
    threshold_p=0.01,
    loss_type="MSE",
    device="cpu",
):
    """
    Run full training loop and return all trajectories and metrics.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(device)

    all_num, d0_id, inputs_id, out_id = generate_addition_dataset(p=p)
    train_num = max(1, int(round(all_num * train_fraction))) if isinstance(train_fraction, float) else int(train_fraction)
    if batch_size is None or batch_size > train_num:
        batch_size = train_num

    if loss_type == "CE":
        output_dim = 2 * p - 1

    y_templates = np.random.normal(0, 1, size=(2 * p - 1, output_dim)) * label_scale
    y_templates_t = torch.tensor(y_templates, dtype=torch.float32, device=device)

    p0, p0_id, a_matrix, _ = build_parallelogram_matrix(p=p)

    # Train / Test Split
    train_id = np.random.choice(all_num, train_num, replace=False)
    test_id = np.array(list(set(np.arange(all_num)) - set(train_id)))

    # Theoretical geometry analysis
    theory_stats = analyze_representation_geometry(
        train_id, p0, p0_id, a_matrix, d0_id, all_num
    )

    # Initial trainable representations
    reprs = torch.nn.Parameter(
        (torch.rand(p, reprs_dim, device=device) - 0.5) * init_scale_reprs
    )

    labels_train = y_templates_t[out_id[train_id]].clone()
    in_id_train = inputs_id[train_id]
    out_id_train = out_id[train_id]

    labels_test = y_templates_t[out_id[test_id]].clone() if len(test_id) > 0 else None
    in_id_test = inputs_id[test_id] if len(test_id) > 0 else None
    out_id_test = out_id[test_id] if len(test_id) > 0 else None

    # Model & Optimizers
    model = AddToyModel(reprs_dim, output_dim, width).to(device)
    for p_ in model.parameters():
        p_.data = p_.data * init_scale_nn

    optimizer_reprs = torch.optim.AdamW(
        [reprs], lr=eta_reprs, weight_decay=weight_decay_reprs
    )
    optimizer_dec = torch.optim.AdamW(
        model.decoder.parameters(),
        lr=eta_dec,
        weight_decay=weight_decay_dec,
        betas=(0.9, 0.999),
    )

    losses_train, losses_test = [], []
    accs_train, accs_test = [], []
    rqis = []
    repr_history = []
    step_history = []

    reach_acc_train = False
    reach_acc_test = False
    reach_rqi = False
    iter_train, iter_test, iter_rqi = steps, steps, steps

    for step in range(steps):
        optimizer_reprs.zero_grad()
        optimizer_dec.zero_grad()

        choice = np.random.choice(train_num, batch_size, replace=False)
        out_batch = model(reprs, in_id_train[choice])

        if loss_type == "MSE":
            loss_train = torch.mean((out_batch - labels_train[choice]) ** 2)
        else:
            loss_train = nn.CrossEntropyLoss()(
                out_batch, torch.tensor(out_id_train[choice], dtype=torch.long, device=device)
            )

        loss_train.backward()
        optimizer_reprs.step()
        optimizer_dec.step()

        if step % log_freq == 0 or step == steps - 1:
            with torch.no_grad():
                out_full_train = model(reprs, in_id_train)
                if loss_type == "MSE":
                    train_dists = torch.sum((out_full_train.unsqueeze(1) - y_templates_t.unsqueeze(0)) ** 2, dim=2)
                    pred_train_id = torch.argmin(train_dists, dim=1)
                else:
                    pred_train_id = torch.argmax(out_full_train, dim=1)

                acc_train = float(np.mean(pred_train_id.cpu().numpy() == out_id_train))

                if len(test_id) > 0:
                    out_full_test = model(reprs, in_id_test)
                    if loss_type == "MSE":
                        loss_test = torch.mean((out_full_test - labels_test) ** 2).item()
                        test_dists = torch.sum((out_full_test.unsqueeze(1) - y_templates_t.unsqueeze(0)) ** 2, dim=2)
                        pred_test_id = torch.argmin(test_dists, dim=1)
                    else:
                        loss_test = nn.CrossEntropyLoss()(
                            out_full_test, torch.tensor(out_id_test, dtype=torch.long, device=device)
                        ).item()
                        pred_test_id = torch.argmax(out_full_test, dim=1)

                    acc_test = float(np.mean(pred_test_id.cpu().numpy() == out_id_test))
                else:
                    loss_test = 0.0
                    acc_test = 1.0

                current_rqi = calculate_rqi(reprs.cpu().detach(), p=p, threshold_p=threshold_p)

                losses_train.append(loss_train.item())
                losses_test.append(loss_test)
                accs_train.append(acc_train)
                accs_test.append(acc_test)
                rqis.append(current_rqi)
                repr_history.append(reprs.detach().cpu().numpy().copy())
                step_history.append(step)

                if not reach_acc_train and acc_train >= threshold_train_acc:
                    reach_acc_train = True
                    iter_train = step
                if not reach_acc_test and acc_test >= threshold_test_acc:
                    reach_acc_test = True
                    iter_test = step
                if not reach_rqi and current_rqi >= threshold_rqi:
                    reach_rqi = True
                    iter_rqi = step

    # Final representation normalized analysis
    final_repr = reprs.detach().cpu().numpy()
    final_mean = np.mean(final_repr, axis=0, keepdims=True)
    final_std = np.std(final_repr, axis=0, keepdims=True) + 1e-8
    final_repr_norm = (final_repr - final_mean) / final_std

    # Effective Theory Flow from initial embedding
    init_embedding_1d = repr_history[0][:, 0] if len(repr_history) > 0 else np.random.randn(p)
    p0d_id_sub = []
    for i in range(all_num):
        for j in range(i + 1, all_num):
            if np.sum(d0_id[i]) == np.sum(d0_id[j]):
                if i in train_id and j in train_id:
                    p0d_id_sub.append(i)

    a_sub = a_matrix[: len(p0d_id_sub)] if len(p0d_id_sub) > 0 else a_matrix[:1]
    eff_traj, eff_losses = compute_effective_gradient_flow(
        a_sub, init_embedding_1d, eta=eta_reprs, steps=eff_steps
    )

    # Classify phase
    # Phases: Comprehension, Grokking, Memorization, Confusion
    final_train_acc = accs_train[-1] if len(accs_train) > 0 else 0.0
    final_test_acc = accs_test[-1] if len(accs_test) > 0 else 0.0
    delay_gap = iter_test - iter_train

    if final_train_acc < 0.9:
        phase = "Confusion"
    elif final_test_acc < 0.8:
        phase = "Memorization"
    elif delay_gap > 500:
        phase = "Grokking"
    else:
        phase = "Comprehension"

    return {
        "params": {
            "p": p,
            "reprs_dim": reprs_dim,
            "train_fraction": train_fraction,
            "train_num": train_num,
            "test_num": len(test_id),
            "eta_reprs": eta_reprs,
            "eta_dec": eta_dec,
            "weight_decay_dec": weight_decay_dec,
            "seed": seed,
            "steps": steps,
            "loss_type": loss_type,
        },
        "theory": theory_stats,
        "phase": phase,
        "iter_train": iter_train,
        "iter_test": iter_test,
        "iter_rqi": iter_rqi,
        "steps_logged": step_history,
        "loss_train": losses_train,
        "loss_test": losses_test,
        "acc_train": accs_train,
        "acc_test": accs_test,
        "rqi": rqis,
        "final_representations": final_repr.tolist(),
        "final_representations_norm": final_repr_norm.tolist(),
        "repr_trajectory_samples": [r.tolist() for r in repr_history[:: max(1, len(repr_history) // 40)]],
        "eff_trajectory_samples": [e.tolist() for e in eff_traj[:: max(1, len(eff_traj) // 40)]],
        "eff_losses": eff_losses[:: max(1, len(eff_losses) // 40)].tolist(),
    }
