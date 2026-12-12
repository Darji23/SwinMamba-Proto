"""Loss functions."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def prototypical_loss(support_emb, support_labels, query_emb, query_labels, num_classes=4):
    """Cross-entropy over negative squared Euclidean distance to class prototypes.
    Returns (loss, episode_accuracy, prototypes)."""
    prototypes = torch.stack([support_emb[support_labels == c].mean(0) for c in range(num_classes)])
    dists = torch.cdist(query_emb, prototypes, p=2).pow(2)
    loss = F.nll_loss(F.log_softmax(-dists, dim=1), query_labels)
    with torch.no_grad():
        acc = ((-dists).argmax(dim=1) == query_labels).float().mean().item()
    return loss, acc, prototypes


def prototype_separation_loss(prototypes, margin=2.0):
    """Hinge penalty when any two class prototypes are closer than `margin`.
    The .squeeze() is the fix that turned crashed job 25891 into working StageTwo.py."""
    n = prototypes.size(0)
    loss = torch.tensor(0.0, device=prototypes.device)
    for i in range(n):
        for j in range(i + 1, n):
            dist = F.pairwise_distance(prototypes[i].unsqueeze(0), prototypes[j].unsqueeze(0)).squeeze()
            loss = loss + F.relu(margin - dist)
    return loss


class SupConLoss(nn.Module):
    """Supervised contrastive loss (Khosla et al., 2020) on L2-normalised embeddings."""
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, embeddings, labels):
        N, device = embeddings.shape[0], embeddings.device
        emb = F.normalize(embeddings, dim=1)
        sim = emb @ emb.T / self.temperature
        pos_mask = (labels.unsqueeze(1) == labels.unsqueeze(0)).float()
        pos_mask.fill_diagonal_(0)
        sim = sim - sim.max(dim=1, keepdim=True)[0].detach()
        self_mask = torch.ones(N, N, device=device)
        self_mask.fill_diagonal_(0)
        log_prob = sim - torch.log((torch.exp(sim) * self_mask).sum(dim=1, keepdim=True) + 1e-8)
        n_pos = pos_mask.sum(dim=1)
        valid = n_pos > 0
        if not valid.any():
            return torch.tensor(0.0, device=device, requires_grad=True)
        loss = -(pos_mask * log_prob).sum(dim=1)
        return (loss[valid] / n_pos[valid]).mean()


class FocalLossPerClass(nn.Module):
    """Stage 1 focal loss with a separate gamma per class (no-dmg 1, minor 4, major 3, destroyed 2)."""
    def __init__(self, weight=None, gamma_per_class=(1.0, 4.0, 3.0, 2.0)):
        super().__init__()
        self.weight = weight
        self.gamma_per_class = list(gamma_per_class)

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction='none')
        pt = torch.exp(-ce)
        gamma_t = torch.tensor(self.gamma_per_class, device=targets.device, dtype=torch.float32)[targets]
        return (((1 - pt) ** gamma_t) * ce).mean()
