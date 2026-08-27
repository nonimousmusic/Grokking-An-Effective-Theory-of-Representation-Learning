"""
Phase Diagram Engine for Grokking & Learning Regimes.
Sweeps hyperparameter grids to map out the 4 universal phases:
Comprehension, Grokking, Memorization, and Confusion.
"""

import numpy as np
import torch
from .toy_experiments import run_addition_experiment


def classify_phase(iter_train, iter_test, max_steps=10000, delay_threshold=500):
    """
    Classify point in phase diagram:
    - Confusion: iter_train == max_steps (never reaches train acc >= 0.9)
    - Memorization: iter_train < max_steps, but iter_test == max_steps (overfits, never generalizes)
    - Grokking: iter_test < max_steps and (iter_test - iter_train) >= delay_threshold
    - Comprehension: iter_test < max_steps and (iter_test - iter_train) < delay_threshold
    """
    if iter_train >= max_steps * 0.95:
        return "Confusion", 4
    if iter_test >= max_steps * 0.95:
        return "Memorization", 3
    if (iter_test - iter_train) >= delay_threshold:
        return "Grokking", 2
    return "Comprehension", 1


def generate_lr_phase_diagram(
    eta_repr_range=(-5, -2, 8),
    eta_dec_range=(-5, -2, 8),
    p=10,
    train_fraction=0.818, # 45/55
    steps=5000,
    seed=58,
    loss_type="MSE",
):
    """
    Sweep (eta_reprs vs eta_dec) to produce Figure 6(a) style phase diagram.
    """
    log_lrs_repr = np.linspace(eta_repr_range[0], eta_repr_range[1], eta_repr_range[2])
    log_lrs_dec = np.linspace(eta_dec_range[0], eta_dec_range[1], eta_dec_range[2])

    lrs_repr = 10 ** log_lrs_repr
    lrs_dec = 10 ** log_lrs_dec

    grid_results = []
    phase_matrix = np.zeros((len(lrs_dec), len(lrs_repr)))
    train_steps_matrix = np.zeros((len(lrs_dec), len(lrs_repr)))
    test_steps_matrix = np.zeros((len(lrs_dec), len(lrs_repr)))

    for i, dec_lr in enumerate(lrs_dec):
        for j, repr_lr in enumerate(lrs_repr):
            res = run_addition_experiment(
                p=p,
                train_fraction=train_fraction,
                eta_reprs=float(repr_lr),
                eta_dec=float(dec_lr),
                steps=steps,
                seed=seed,
                loss_type=loss_type,
                log_freq=100,
            )
            phase_name, phase_code = classify_phase(res["iter_train"], res["iter_test"], max_steps=steps)
            phase_matrix[i, j] = phase_code
            train_steps_matrix[i, j] = res["iter_train"]
            test_steps_matrix[i, j] = res["iter_test"]

            grid_results.append({
                "eta_repr": float(repr_lr),
                "eta_dec": float(dec_lr),
                "phase": phase_name,
                "phase_code": phase_code,
                "iter_train": res["iter_train"],
                "iter_test": res["iter_test"],
                "rqi": float(res["rqi"][-1]) if len(res["rqi"]) > 0 else 0.0,
            })

    return {
        "x_param": "log10(eta_repr)",
        "y_param": "log10(eta_dec)",
        "x_values": log_lrs_repr.tolist(),
        "y_values": log_lrs_dec.tolist(),
        "phase_matrix": phase_matrix.tolist(),
        "train_steps_matrix": train_steps_matrix.tolist(),
        "test_steps_matrix": test_steps_matrix.tolist(),
        "grid_results": grid_results,
    }


def generate_weight_decay_phase_diagram(
    eta_dec_range=(-5, -2, 8),
    wd_dec_range=(0.0, 10.0, 8),
    eta_repr=1e-3,
    p=10,
    train_fraction=0.818,
    steps=5000,
    seed=58,
    loss_type="MSE",
):
    """
    Sweep (weight_decay_dec vs eta_dec) to produce Figure 6(b, c) style phase diagrams.
    """
    log_lrs_dec = np.linspace(eta_dec_range[0], eta_dec_range[1], eta_dec_range[2])
    wds = np.linspace(wd_dec_range[0], wd_dec_range[1], wd_dec_range[2])
    lrs_dec = 10 ** log_lrs_dec

    grid_results = []
    phase_matrix = np.zeros((len(lrs_dec), len(wds)))
    train_steps_matrix = np.zeros((len(lrs_dec), len(wds)))
    test_steps_matrix = np.zeros((len(lrs_dec), len(wds)))

    for i, dec_lr in enumerate(lrs_dec):
        for j, wd in enumerate(wds):
            res = run_addition_experiment(
                p=p,
                train_fraction=train_fraction,
                eta_reprs=eta_repr,
                eta_dec=float(dec_lr),
                weight_decay_dec=float(wd),
                steps=steps,
                seed=seed,
                loss_type=loss_type,
                log_freq=100,
            )
            phase_name, phase_code = classify_phase(res["iter_train"], res["iter_test"], max_steps=steps)
            phase_matrix[i, j] = phase_code
            train_steps_matrix[i, j] = res["iter_train"]
            test_steps_matrix[i, j] = res["iter_test"]

            grid_results.append({
                "weight_decay_dec": float(wd),
                "eta_dec": float(dec_lr),
                "phase": phase_name,
                "phase_code": phase_code,
                "iter_train": res["iter_train"],
                "iter_test": res["iter_test"],
                "rqi": float(res["rqi"][-1]) if len(res["rqi"]) > 0 else 0.0,
            })

    return {
        "x_param": "weight_decay_dec",
        "y_param": "log10(eta_dec)",
        "x_values": wds.tolist(),
        "y_values": log_lrs_dec.tolist(),
        "phase_matrix": phase_matrix.tolist(),
        "train_steps_matrix": train_steps_matrix.tolist(),
        "test_steps_matrix": test_steps_matrix.tolist(),
        "grid_results": grid_results,
    }
