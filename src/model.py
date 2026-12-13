"""Axis-aligned boxes, differentiable rule penalties and shared experiment I/O."""
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DIMS = (8, 16, 32, 64)
MODES = ("baseline", "debiased")


class NeurosymbolicBoxModel(nn.Module):
    def __init__(self, num_concepts, dim):
        super().__init__()
        self.z_min = nn.Parameter(0.2 * torch.randn(num_concepts, dim))
        self.raw_delta = nn.Parameter(torch.zeros(num_concepts, dim))

    def forward(self):
        z_max = self.z_min + F.softplus(self.raw_delta) + 1e-4
        return self.z_min, z_max


def containment_loss(z_min, z_max, child_idx, parent_idx):
    """Mean total boundary violation per pair. Equal boundaries are valid."""
    lower = F.relu(z_min[parent_idx] - z_min[child_idx])
    upper = F.relu(z_max[child_idx] - z_max[parent_idx])
    return (lower + upper).sum(dim=-1).mean()


def separation_gap(z_min, z_max, a_idx, b_idx):
    """Largest signed gap across axes and both possible orderings."""
    left = z_min[a_idx] - z_max[b_idx]
    right = z_min[b_idx] - z_max[a_idx]
    return torch.cat((left, right), dim=-1).max(dim=-1).values


def disjoint_debias_loss(z_min, z_max, a_idx, b_idx, margin=0.05):
    """A single separating axis suffices, including for nested boxes."""
    gap = separation_gap(z_min, z_max, a_idx, b_idx)
    return F.relu(margin - gap).mean()


def load_rules():
    return json.loads((ROOT / "data" / "rules.json").read_text(encoding="utf-8"))


def vocabulary(rules):
    # Evaluation pairs never determine the vocabulary or parameter order.
    names = {name for key in ("subclass_of", "disjoint_with")
             for pair in rules[key] for name in pair}
    return {name: i for i, name in enumerate(sorted(names))}


def pair_indices(pairs, ids):
    return torch.tensor([[ids[a], ids[b]] for a, b in pairs], dtype=torch.long).T


def training_digest(rules):
    payload = [rules["subclass_of"], rules["disjoint_with"]]
    return hashlib.sha256(json.dumps(payload).encode()).hexdigest()


def checkpoint_path(dim, mode):
    return RESULTS / f"{mode}_d{dim}.pt"


@torch.no_grad()
def load_boxes(dim, mode, rules):
    path = checkpoint_path(dim, mode)
    if not path.exists():
        raise FileNotFoundError(f"Missing {path.name}. Run python src/train.py first.")
    state = torch.load(path, map_location="cpu", weights_only=True)
    ids = vocabulary(rules)
    expected = (dim, mode, ids, training_digest(rules))
    if (state["dim"], state["mode"], state["ids"], state["digest"]) != expected:
        raise ValueError(f"Incompatible {path.name}. Run python src/train.py again.")
    model = NeurosymbolicBoxModel(len(ids), dim)
    model.load_state_dict(state["model"])
    return model.eval()()
