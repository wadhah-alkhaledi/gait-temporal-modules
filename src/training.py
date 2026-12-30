"""Subject split and triplet-loss training (Sections 3.1 and 3.3 of the article).

  make_open_set_split    development / evaluation subjects from a fixed permutation (seed 0)
  triplet_loss           L = max(0, ||f(a) - f(p)||_2 - ||f(a) - f(n)||_2 + m), m = 1.0
  sample_triplets        in-batch triplets: every sample with a same-subject partner in the batch is
                         an anchor, with one positive and one negative drawn by a generator that is
                         re-created for every batch (so the draw depends only on the batch)
  train_triplet_encoder  Adam (lr 1e-3), 30 epochs, batch 64, no weight decay, schedule or early
                         stopping; batches from a random permutation ('random') or 16 subjects x 4
                         samples ('pk')
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_open_set_split(labels: np.ndarray, n_eval_subjects: int, seed: int = 0):
    """The last n_eval_subjects of a random permutation of the sorted subject list are the evaluation
    subjects. Returns (dev_mask, eval_mask, dev_subjects, eval_subjects)."""
    subjects = sorted(set(labels.tolist()))
    shuffled = np.random.default_rng(seed).permutation(subjects)
    eval_subjects = set(shuffled[-n_eval_subjects:].tolist())
    dev_subjects = set(shuffled[:-n_eval_subjects].tolist())
    dev_mask = np.isin(labels, list(dev_subjects))
    eval_mask = np.isin(labels, list(eval_subjects))
    return dev_mask, eval_mask, dev_subjects, eval_subjects


def triplet_loss(anchor: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor, margin: float = 1.0) -> torch.Tensor:
    d_pos = F.pairwise_distance(anchor, positive, p=2)
    d_neg = F.pairwise_distance(anchor, negative, p=2)
    return torch.clamp(d_pos - d_neg + margin, min=0.0).mean()


def sample_triplets(labels: torch.Tensor, generator: torch.Generator | None = None):
    """Index tensors (anchor, positive, negative) for one batch of subject labels."""
    labels_np = labels.cpu().numpy()
    n = len(labels_np)
    anchors, positives, negatives = [], [], []
    rng = torch.Generator() if generator is None else generator
    for i in range(n):
        same = [j for j in range(n) if j != i and labels_np[j] == labels_np[i]]
        diff = [j for j in range(n) if labels_np[j] != labels_np[i]]
        if not same or not diff:
            continue
        anchors.append(i)
        positives.append(same[torch.randint(len(same), (1,), generator=rng).item()])
        negatives.append(diff[torch.randint(len(diff), (1,), generator=rng).item()])
    device = labels.device
    return (torch.tensor(anchors, dtype=torch.long, device=device),
            torch.tensor(positives, dtype=torch.long, device=device),
            torch.tensor(negatives, dtype=torch.long, device=device))


def pk_batches(y: np.ndarray, P: int, K: int, rng: np.random.Generator):
    """Batches of P subjects with K samples each (with replacement for subjects with fewer than K);
    len(y) // (P * K) batches per epoch."""
    by = {s: np.where(y == s)[0] for s in np.unique(y)}
    subs = np.array([s for s, idx in by.items() if len(idx) >= 2])
    for _ in range(len(y) // (P * K)):
        chosen = rng.choice(subs, size=min(P, len(subs)), replace=False)
        yield np.concatenate([rng.choice(by[s], size=K, replace=len(by[s]) < K) for s in chosen])


def train_triplet_encoder(build: Callable[[], nn.Module], Xdev: np.ndarray, ydev: np.ndarray, device: str,
                          n_epochs: int = 30, batch_size: int = 64, seed: int = 0, sampler: str = "random",
                          P: int = 16) -> nn.Module:
    """Train the encoder returned by build() on the development samples. The seed sets the weight
    initialization and the batch order."""
    if sampler not in ("random", "pk"):
        raise ValueError(f"sampler must be 'random' or 'pk', got {sampler!r}")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    Xdev_t = torch.tensor(Xdev, dtype=torch.float32, device=device)
    ydev_t = torch.tensor(ydev, dtype=torch.long, device=device)
    n = Xdev_t.shape[0]
    for epoch in range(n_epochs):
        model.train()
        if sampler == "random":
            perm = torch.randperm(n, device=device)
            batches = (perm[i:i + batch_size] for i in range(0, n, batch_size))
        else:
            batches = (torch.tensor(b, device=device) for b in pk_batches(ydev, P, batch_size // P, rng))
        total_loss, n_batches = 0.0, 0
        for idx in batches:
            batch_x, batch_y = Xdev_t[idx], ydev_t[idx]
            anc, pos, neg = sample_triplets(batch_y)
            if len(anc) == 0:
                continue
            z = model.encode(batch_x)
            loss = triplet_loss(z[anc], z[pos], z[neg], margin=1.0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
            n_batches += 1
        if n_batches > 0 and (epoch + 1) % 5 == 0:
            print(f"  epoch {epoch + 1}/{n_epochs}: mean triplet loss = {total_loss / n_batches:.4f}")
    return model


def encode_in_chunks(model: nn.Module, X: np.ndarray, device: str, chunk: int | None = None) -> np.ndarray:
    """Embeddings of all samples in X, without gradients. chunk=None encodes X in one call; a chunk
    size encodes it in parts (needed for 128-step inputs and NJUPT on the GPU). Each sample is
    encoded independently in eval mode, so the result does not depend on the chunking."""
    model.eval()
    with torch.no_grad():
        if chunk is None:
            return model.encode(torch.tensor(X, dtype=torch.float32, device=device)).cpu().numpy()
        return np.concatenate([model.encode(torch.tensor(X[i:i + chunk], dtype=torch.float32, device=device)).cpu().numpy()
                               for i in range(0, len(X), chunk)])
