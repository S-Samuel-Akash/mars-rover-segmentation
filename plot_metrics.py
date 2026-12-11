import os
import json
import matplotlib.pyplot as plt


def main():
    metrics_path = os.path.join("models", "training_metrics.json")
    if not os.path.exists(metrics_path):
        print("Run upgraded train.py first to generate models/training_metrics.json")
        return

    with open(metrics_path, "r") as f:
        history = json.load(f)

    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    val_miou = [h["val_miou"] for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, train_loss, marker="o", label="Train Loss (CE + Dice)")
    axes[0].plot(epochs, val_loss, marker="s", label="Validation Loss")
    axes[0].set_title("Hybrid Loss Convergence")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, val_miou, marker="o", color="#2ecc71", linewidth=2, label="Mean IoU")
    for cls_name in ["Soil", "Bedrock", "Sand", "Big Rock"]:
        cls_vals = [h["per_class_iou"][cls_name] for h in history]
        axes[1].plot(epochs, cls_vals, linestyle="--", alpha=0.8, label=cls_name)
    axes[1].set_title("Validation IoU by Martian Terrain Class")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("IoU")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=200)
    print("Saved training_curves.png")


if __name__ == "__main__":
    main()