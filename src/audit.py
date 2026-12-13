"""Evaluate closed boxes without optimization margins or numerical tolerances."""
import csv

import torch

if __package__:
    from . import model as box
else:
    import model as box

METRICS = ("Containment Consistency (%)", "Disjoint Faithfulness (%)",
           "Held-Out Multi-Hop Accuracy (%)")


def is_contained(z_min, z_max, child_idx, parent_idx):
    lower = z_min[child_idx] >= z_min[parent_idx]
    upper = z_max[child_idx] <= z_max[parent_idx]
    return (lower & upper).all(dim=-1)


def is_disjoint(z_min, z_max, a_idx, b_idx):
    # Closed boxes sharing even a corner intersect.
    return box.separation_gap(z_min, z_max, a_idx, b_idx) > 0


@torch.no_grad()
def evaluate(z_min, z_max, rules, ids):
    checks = (
        is_contained(z_min, z_max, *box.pair_indices(rules["subclass_of"], ids)),
        is_disjoint(z_min, z_max, *box.pair_indices(rules["disjoint_with"], ids)),
        is_contained(z_min, z_max, *box.pair_indices(rules["held_out_transitive"], ids)),
    )
    return {key: 100 * mask.sum().item() / mask.numel()
            for key, mask in zip(METRICS, checks)}


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), sharey=True)
    fig.subplots_adjust(left=0.055, right=0.99, top=0.76, bottom=0.16, wspace=0.1)
    fig.suptitle("Box geometry by embedding dimension", fontsize=17, weight="bold")
    for ax, metric in zip(axes, METRICS):
        ax.set_title(metric.removesuffix(" (%)"), fontsize=12, pad=10)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce4ea", linewidth=0.8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_ylim(0, 111)
        ax.set_yticks(range(0, 101, 20))
        ax.set_xticks(range(len(box.DIMS)), box.DIMS)
        ax.set_xlabel("Dimensions")
        for mode, offset, color in zip(box.MODES, (-0.20, 0.20), ("#435682", "#008477")):
            values = [r[metric] for r in rows if r["mode"] == mode]
            bars = ax.bar([i + offset for i in range(len(values))], values,
                          width=0.37, color=color, label=mode.title())
            labels = [f"{v:.1f}".removesuffix(".0") for v in values]
            ax.bar_label(bars, labels=labels, padding=3, fontsize=8)
    axes[0].set_ylabel("Pairs satisfying the relation (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, frameon=False,
               loc="upper center", bbox_to_anchor=(0.5, 0.915))
    fig.savefig(path, dpi=160)
    plt.close(fig)


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    rules = box.load_rules()
    ids = box.vocabulary(rules)
    rows = []
    for dim in box.DIMS:
        for mode in box.MODES:
            metrics = evaluate(*box.load_boxes(dim, mode, rules), rules, ids)
            rows.append({"dim": dim, "mode": mode, **metrics})

    path = box.RESULTS / "metrics_table.csv"
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=["dim", "mode", *METRICS])
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, **{k: f"{row[k]:.2f}" for k in METRICS}})
    chart = box.RESULTS / "dimension_comparison.png"
    plot(rows, chart)
    print(f"Wrote {path} and {chart.name}")


if __name__ == "__main__":
    main()
