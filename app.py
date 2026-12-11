import os
import random
import cv2
import numpy as np
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp
import gradio as gr
from src.planner import find_safe_path, draw_path_on_image


COLOR_MAP = np.array([
    [139, 90, 43],
    [46, 204, 113],
    [241, 196, 15],
    [231, 76, 60],
], dtype=np.uint8)

DEVICE = torch.device("xpu" if torch.xpu.is_available() else "cpu")

WEIGHTS_PATH = os.path.join("models", "best_mars_unet_v2.pth")
if not os.path.exists(WEIGHTS_PATH):
    WEIGHTS_PATH = os.path.join("models", "best_mars_unet.pth")

MODEL = smp.Unet(encoder_name="resnet18", encoder_weights=None, in_channels=3, classes=4).to(DEVICE)
MODEL.load_state_dict(torch.load(WEIGHTS_PATH, map_location=DEVICE))
MODEL.eval()

TRANSFORM = A.Compose([
    A.Resize(256, 256),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])


def analyze_terrain(input_image):
    if input_image is None:
        return None, None, "Upload or select a rover image."

    resized_rgb = cv2.resize(input_image, (256, 256))
    tensor = TRANSFORM(image=input_image)["image"].unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = MODEL(tensor)
        pred_mask = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()

    pred_color = COLOR_MAP[pred_mask]
    overlay = cv2.addWeighted(resized_rgb, 0.55, pred_color, 0.45, 0)

    path, status = find_safe_path(pred_mask)
    nav_overlay = draw_path_on_image(overlay, path)

    total = pred_mask.size
    soil_pct = (pred_mask == 0).sum() / total * 100
    bedrock_pct = (pred_mask == 1).sum() / total * 100
    sand_pct = (pred_mask == 2).sum() / total * 100
    rock_pct = (pred_mask == 3).sum() / total * 100
    safe_pct = soil_pct + bedrock_pct

    report = (
        f"Navigation Status: {status}\n"
        f"Safe Traversable Terrain: {safe_pct:.1f}% (Soil: {soil_pct:.1f}%, Bedrock: {bedrock_pct:.1f}%)\n"
        f"Slip Hazard (Sand): {sand_pct:.1f}%\n"
        f"Obstacle Hazard (Big Rock): {rock_pct:.1f}%"
    )
    return pred_color, nav_overlay, report


def load_random_curiosity():
    image_dir = os.path.join("data", "ai4mars-dataset-merged-0.6", "msl", "ncam", "images", "edr")
    files = [f for f in os.listdir(image_dir) if f.endswith(".JPG")]
    sample = random.choice(files)
    bgr = cv2.imread(os.path.join(image_dir, sample))
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


with gr.Blocks(title="Mars Rover Terrain & Path Planner") as demo:
    gr.Markdown("# Mars Rover Autonomous Terrain Segmentation & A* Path Planner")
    gr.Markdown("U-Net (ResNet-18) semantic segmentation paired with A* obstacle-avoidance trajectory planning.")

    with gr.Row():
        input_img = gr.Image(label="Curiosity NavCam Input", type="numpy")
        mask_img = gr.Image(label="Segmented Terrain Mask", type="numpy")
        nav_img = gr.Image(label="Hazard Overlay + A* Safe Trajectory", type="numpy")

    with gr.Row():
        sample_btn = gr.Button("Load Random Curiosity Image")
        run_btn = gr.Button("Analyze Terrain & Plan Path", variant="primary")

    telemetry_box = gr.Textbox(label="Rover Navigation Telemetry", lines=4)

    sample_btn.click(fn=load_random_curiosity, outputs=input_img)
    run_btn.click(fn=analyze_terrain, inputs=input_img, outputs=[mask_img, nav_img, telemetry_box])


if __name__ == "__main__":
    demo.launch()
