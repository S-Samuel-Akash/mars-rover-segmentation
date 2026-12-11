import os
import random
import cv2
import numpy as np
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


COLOR_MAP = np.array([
    [139, 90, 43],
    [46, 204, 113],
    [241, 196, 15],
    [231, 76, 60],
], dtype=np.uint8)

CLASS_LABELS = ["Soil (Safe)", "Bedrock (Safe)", "Sand (Slip Hazard)", "Big Rock (Obstacle)"]


def mask_to_rgb(mask):
    rgb = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    for cls_idx in range(4):
        rgb[mask == cls_idx] = COLOR_MAP[cls_idx]
    return rgb


def main():
    base_dir = os.path.join("data", "ai4mars-dataset-merged-0.6", "msl", "ncam")
    image_dir = os.path.join(base_dir, "images", "edr")
    label_dir = os.path.join(base_dir, "labels", "train")

    valid_ids = [
        f[:-4] for f in os.listdir(label_dir)
        if f.endswith(".png") and os.path.exists(os.path.join(image_dir, f"{f[:-4]}.JPG"))
    ]
    sample_id = random.choice(valid_ids)

    raw_bgr = cv2.imread(os.path.join(image_dir, f"{sample_id}.JPG"))
    raw_rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)
    gt_mask = cv2.imread(os.path.join(label_dir, f"{sample_id}.png"), cv2.IMREAD_GRAYSCALE)

    resized_rgb = cv2.resize(raw_rgb, (256, 256))
    resized_gt = cv2.resize(gt_mask, (256, 256), interpolation=cv2.INTER_NEAREST)

    transform = A.Compose([
        A.Resize(256, 256),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    input_tensor = transform(image=raw_rgb)["image"].unsqueeze(0)

    weights_path = os.path.join("models", "best_mars_unet_v2.pth")
    if not os.path.exists(weights_path):
        weights_path = os.path.join("models", "best_mars_unet.pth")

    device = torch.device("xpu" if torch.xpu.is_available() else "cpu")
    model = smp.Unet(encoder_name="resnet18", encoder_weights=None, in_channels=3, classes=4).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()

    with torch.no_grad():
        logits = model(input_tensor.to(device))
        pred_mask = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()

    total_pixels = pred_mask.size
    safe_pct = ((pred_mask == 0) | (pred_mask == 1)).sum() / total_pixels * 100
    sand_pct = (pred_mask == 2).sum() / total_pixels * 100
    rock_pct = (pred_mask == 3).sum() / total_pixels * 100

    gt_color = mask_to_rgb(resized_gt)
    pred_color = COLOR_MAP[pred_mask]
    overlay = cv2.addWeighted(resized_rgb, 0.55, pred_color, 0.45, 0)

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    axes[0].imshow(resized_rgb)
    axes[0].set_title(f"Curiosity NavCam ({sample_id})")
    axes[0].axis("off")

    axes[1].imshow(gt_color)
    axes[1].set_title("Human Ground Truth")
    axes[1].axis("off")

    axes[2].imshow(pred_color)
    axes[2].set_title("U-Net Prediction")
    axes[2].axis("off")

    axes[3].imshow(overlay)
    axes[3].set_title(f"Traversable: {safe_pct:.1f}% | Sand: {sand_pct:.1f}% | Rock: {rock_pct:.1f}%")
    axes[3].axis("off")

    patches = [mpatches.Patch(color=COLOR_MAP[i] / 255.0, label=CLASS_LABELS[i]) for i in range(4)]
    fig.legend(handles=patches, loc="lower center", ncol=4, frameon=False, fontsize=10)

    plt.tight_layout(rect=[0, 0.08, 1, 1])
    plt.savefig("mars_prediction_upgraded.png", dpi=220)
    print(f"Saved mars_prediction_upgraded.png | Safe: {safe_pct:.1f}%, Sand: {sand_pct:.1f}%, Rock: {rock_pct:.1f}%")
    plt.show()


if __name__ == "__main__":
    main()