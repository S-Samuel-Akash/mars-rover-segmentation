import os
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
import segmentation_models_pytorch as smp
from tqdm import tqdm
from dataset import MarsTerrainDataset


CLASS_NAMES = ["Soil", "Bedrock", "Sand", "Big Rock"]


class HybridSegmentationLoss(nn.Module):
    def __init__(self, ignore_index=255):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.dice = smp.losses.DiceLoss(mode="multiclass", ignore_index=ignore_index, from_logits=True)

    def forward(self, logits, targets):
        return 0.5 * self.ce(logits, targets) + 0.5 * self.dice(logits, targets)


def compute_class_ious(preds, masks, num_classes=4, ignore_index=255):
    preds = torch.argmax(preds, dim=1).cpu()
    masks = masks.cpu()
    valid = masks != ignore_index
    preds = preds[valid]
    masks = masks[valid]

    class_ious = {}
    for cls in range(num_classes):
        pred_inds = preds == cls
        target_inds = masks == cls
        intersection = (pred_inds & target_inds).sum().item()
        union = (pred_inds | target_inds).sum().item()
        class_ious[cls] = (intersection / union) if union > 0 else None
    return class_ious


def main():
    base_dir = os.path.join("data", "ai4mars-dataset-merged-0.6", "msl", "ncam")
    image_dir = os.path.join(base_dir, "images", "edr")
    label_dir = os.path.join(base_dir, "labels", "train")

    all_labels = [f[:-4] for f in os.listdir(label_dir) if f.endswith(".png")]
    valid_ids = [
        fid for fid in all_labels
        if os.path.exists(os.path.join(image_dir, f"{fid}.JPG"))
    ]
    print(f"Matched {len(valid_ids)} image-mask pairs.")

    train_ids, val_ids = train_test_split(valid_ids, test_size=0.2, random_state=42)

    train_dataset = MarsTerrainDataset(image_dir, label_dir, train_ids, img_size=256, is_train=True)
    val_dataset = MarsTerrainDataset(image_dir, label_dir, val_ids, img_size=256, is_train=False)

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=2, pin_memory=False)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=2, pin_memory=False)

    device = torch.device("xpu" if torch.xpu.is_available() else "cpu")
    print(f"Training on device: {device}")

    model = smp.Unet(
        encoder_name="resnet18",
        encoder_weights="imagenet",
        in_channels=3,
        classes=4,
    ).to(device)

    criterion = HybridSegmentationLoss(ignore_index=255)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs = 8
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    os.makedirs("models", exist_ok=True)
    best_miou = 0.0
    history = []

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for images, masks in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]"):
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        scheduler.step()
        if device.type == "xpu":
            torch.xpu.empty_cache()

        model.eval()
        val_loss = 0.0
        iou_sums = {c: 0.0 for c in range(4)}
        iou_counts = {c: 0 for c in range(4)}

        with torch.no_grad():
            for images, masks in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]"):
                images, masks = images.to(device), masks.to(device)
                outputs = model(images)
                loss = criterion(outputs, masks)
                val_loss += loss.item()
                batch_ious = compute_class_ious(outputs, masks)
                for c, val in batch_ious.items():
                    if val is not None:
                        iou_sums[c] += val
                        iou_counts[c] += 1

        if device.type == "xpu":
            torch.xpu.empty_cache()

        per_class_miou = {
            CLASS_NAMES[c]: round(iou_sums[c] / iou_counts[c], 4) if iou_counts[c] > 0 else 0.0
            for c in range(4)
        }
        avg_val_miou = sum(per_class_miou.values()) / 4.0
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)

        print(f"Epoch {epoch+1}: Train Loss={avg_train_loss:.4f} | Val Loss={avg_val_loss:.4f} | Val mIoU={avg_val_miou:.4f}")
        print(f"Per-Class IoU: {per_class_miou}")

        history.append({
            "epoch": epoch + 1,
            "train_loss": round(avg_train_loss, 4),
            "val_loss": round(avg_val_loss, 4),
            "val_miou": round(avg_val_miou, 4),
            "per_class_iou": per_class_miou,
        })

        if avg_val_miou > best_miou:
            best_miou = avg_val_miou
            torch.save(model.state_dict(), os.path.join("models", "best_mars_unet_v2.pth"))
            print(f"Saved upgraded model (mIoU: {best_miou:.4f})")

    with open(os.path.join("models", "training_metrics.json"), "w") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()