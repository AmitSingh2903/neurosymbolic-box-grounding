"""Fit matched baseline and disjointness-regularized CPU models."""
import argparse

import torch

if __package__:
    from . import model as box
else:
    import model as box


def train_one(rules, dim, mode, args):
    torch.manual_seed(args.seed)
    ids = box.vocabulary(rules)
    model = box.NeurosymbolicBoxModel(len(ids), dim)
    edges = box.pair_indices(rules["subclass_of"], ids)
    debiased = mode == "debiased"
    if debiased:
        disjoint = box.pair_indices(rules["disjoint_with"], ids)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)

    for epoch in range(1, args.epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        lo, hi = model()
        loss = box.containment_loss(lo, hi, *edges)
        if debiased:
            loss = loss + args.weight * box.disjoint_debias_loss(lo, hi, *disjoint)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at epoch {epoch}")
        if epoch == 1 or epoch % 200 == 0 or epoch == args.epochs or loss.item() == 0:
            print(f"d={dim:2} {mode:8} | epoch {epoch:4} | loss {loss.item():.8f}")
        if loss.item() == 0:
            break
        loss.backward()
        optimizer.step()
        schedule.step()

    path = box.checkpoint_path(dim, mode)
    torch.save({
        "model": model.state_dict(), "dim": dim, "mode": mode, "ids": ids,
        "digest": box.training_digest(rules), "args": vars(args), "epoch": epoch,
    }, path)
    print(f"Saved {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--lambda", dest="weight", type=float, default=1.0)
    args = parser.parse_args()
    if args.epochs < 1 or args.lr <= 0 or args.weight <= 0:
        parser.error("epochs, lr and lambda must be positive")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rules = box.load_rules()
    box.RESULTS.mkdir(exist_ok=True)
    print(f"CPU | seed={args.seed} | lr={args.lr} | lambda={args.weight}")
    for dim in box.DIMS:
        for mode in box.MODES:
            train_one(rules, dim, mode, args)


if __name__ == "__main__":
    main()
