"""
Transformer Architecture and Modular Addition Grokking (Z_p Group).
Replicates Section 4.2 & Figure 1 / Figure 7 from Liu et al. (2022).
Tracks 2D PCA ring emergence and Explained Variance Entropy S = -sum(sigma_i * log(sigma_i)).
"""

import math
import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA


class SimpleTransformerBlock(nn.Module):
    def __init__(self, d_model=128, nhead=4, d_ff=256, dropout=0.0):
        super(SimpleTransformerBlock, self).__init__()
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + attn_out)
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        return x


class ModularAdditionTransformer(nn.Module):
    """
    Decoder-only architecture for modulo p addition (a + b) mod p.
    Input tokens: [a, b], embedding_dim = d_model.
    """
    def __init__(self, p=53, d_model=128, nhead=4, num_layers=1, d_ff=256, dropout=0.0):
        super(ModularAdditionTransformer, self).__init__()
        self.p = p
        self.d_model = d_model
        self.embeddings = nn.Parameter(torch.randn(p, d_model) / math.sqrt(d_model))
        self.blocks = nn.ModuleList([
            SimpleTransformerBlock(d_model, nhead, d_ff, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.head = nn.Linear(2 * d_model, p)

    def forward(self, pairs):
        # pairs shape: (batch_size, 2)
        e1 = self.embeddings[pairs[:, 0]]
        e2 = self.embeddings[pairs[:, 1]]
        x = torch.stack([e1, e2], dim=1) # (batch, 2, d_model)

        for block in self.blocks:
            x = block(x)

        # Concatenate outputs
        x_flat = x.reshape(x.size(0), -1) # (batch, 2 * d_model)
        logits = self.head(x_flat)
        return logits


def compute_pca_and_entropy(embeddings_np):
    """
    Compute PCA 2D coordinates and Explained Variance Entropy:
    S = - sum_i (sigma_i * log(sigma_i))
    where sigma_i is fractional variance explained by i-th component.
    """
    pca = PCA()
    pca.fit(embeddings_np)
    coords_2d = pca.transform(embeddings_np)[:, :2]
    var_ratios = pca.explained_variance_ratio_

    # Filter out near-zeros for entropy
    valid_ratios = var_ratios[var_ratios > 1e-12]
    entropy = -float(np.sum(valid_ratios * np.log(valid_ratios)))

    return coords_2d, entropy, var_ratios[:10].tolist()


def run_modular_grokking_experiment(
    p=53,
    train_fraction=0.5,
    d_model=64,
    nhead=4,
    num_layers=1,
    steps=6000,
    lr=1e-3,
    weight_decay_dec=1.0,
    weight_decay_emb=0.0,
    seed=42,
    log_freq=50,
    device="cpu",
):
    """
    Run modular addition grokking experiment.
    Demonstrates delayed generalization and formation of 2D circle in PCA space.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device)

    # Generate full dataset for modulo p addition
    pairs = []
    labels = []
    for i in range(p):
        for j in range(p):
            pairs.append([i, j])
            labels.append((i + j) % p)

    pairs = np.array(pairs)
    labels = np.array(labels)
    total_samples = len(pairs)
    train_size = int(round(total_samples * train_fraction))

    perm = np.random.permutation(total_samples)
    train_idx = perm[:train_size]
    test_idx = perm[train_size:]

    train_pairs_t = torch.tensor(pairs[train_idx], dtype=torch.long, device=device)
    train_labels_t = torch.tensor(labels[train_idx], dtype=torch.long, device=device)
    test_pairs_t = torch.tensor(pairs[test_idx], dtype=torch.long, device=device)
    test_labels_t = torch.tensor(labels[test_idx], dtype=torch.long, device=device)

    model = ModularAdditionTransformer(
        p=p, d_model=d_model, nhead=nhead, num_layers=num_layers
    ).to(device)

    # Separate optimizers or parameter groups
    optimizer = torch.optim.AdamW(
        [
            {"params": [model.embeddings], "lr": lr, "weight_decay": weight_decay_emb},
            {
                "params": [param for name, param in model.named_parameters() if name != "embeddings"],
                "lr": lr,
                "weight_decay": weight_decay_dec,
            },
        ],
        betas=(0.9, 0.98),
    )

    criterion = nn.CrossEntropyLoss()

    history = {
        "steps": [],
        "loss_train": [],
        "loss_test": [],
        "acc_train": [],
        "acc_test": [],
        "pca_entropy": [],
        "pca_snapshots": {},
    }

    for step in range(steps):
        model.train()
        optimizer.zero_grad()
        logits = model(train_pairs_t)
        loss = criterion(logits, train_labels_t)
        loss.backward()
        optimizer.step()

        if step % log_freq == 0 or step == steps - 1:
            model.eval()
            with torch.no_grad():
                pred_train = torch.argmax(logits, dim=1)
                acc_train = float((pred_train == train_labels_t).float().mean().item())

                test_logits = model(test_pairs_t)
                loss_test = float(criterion(test_logits, test_labels_t).item())
                pred_test = torch.argmax(test_logits, dim=1)
                acc_test = float((pred_test == test_labels_t).float().mean().item())

                # Embeddings PCA
                emb_np = model.embeddings.detach().cpu().numpy()
                coords_2d, entropy, _ = compute_pca_and_entropy(emb_np)

                history["steps"].append(step)
                history["loss_train"].append(float(loss.item()))
                history["loss_test"].append(loss_test)
                history["acc_train"].append(acc_train)
                history["acc_test"].append(acc_test)
                history["pca_entropy"].append(entropy)

                # Save periodic PCA coordinates for animation
                if step % (log_freq * 4) == 0 or step == steps - 1:
                    history["pca_snapshots"][str(step)] = {
                        "coords": coords_2d.tolist(),
                        "entropy": entropy,
                        "acc_test": acc_test,
                    }

    return history
