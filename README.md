# Mars Rover Autonomous Terrain Segmentation & A* Path Planner

An end-to-end computer vision and autonomous navigation pipeline trained on NASA JPL's **AI4Mars (Curiosity NavCam)** dataset. The system segments Martian surface imagery into traversable terrain and hazards using a **U-Net (ResNet-18)** model and computes collision-free driving trajectories using **A* path planning**.

![Demo Interface](demo_screenshot.png)

## Key Features
- **Pixel-Wise Terrain Segmentation:** Classifies rover camera frames into **Soil** (safe), **Bedrock** (safe), **Sand** (high-slip hazard), and **Big Rock** (impassable obstacle) while masking unlabeled sky/rover hardware (`ignore_index=255`).
- **A* Autonomous Trajectory Planner (`src/planner.py`):** Converts predicted masks into movement cost maps with morphological safety-margin inflation around boulders, plotting optimal driving routes in real time.
- **Interactive Telemetry Web App (`app.py`):** Gradio interface displaying live segmentation overlays, A* trajectories, and traversability percentages.
- **Local Intel Arc Acceleration:** Optimized for Intel Arc integrated graphics via PyTorch `xpu` with CPU-offloaded mIoU validation to prevent Level Zero resource exhaustion.

## Benchmark Results
- **Dataset:** 16,064 matched Curiosity NavCam images and masks (80/20 train/validation split)
- **Architecture:** U-Net with ImageNet-pretrained ResNet-18 encoder (`256x256` input)
- **Validation Performance:** **0.6616 mIoU** (`0.1803` validation loss)

## Project Structure
```text
mars-rover-segmentation/
├── app.py                  # Interactive Gradio demo & telemetry dashboard
├── src/
│   ├── dataset.py          # Albumentations preprocessing & PyTorch Dataset
│   ├── train.py            # Training pipeline with mIoU checkpointing
│   ├── planner.py          # Cost-map builder & A* obstacle-avoidance planner
│   ├── predict.py          # CLI 4-panel visualization generator
│   └── plot_metrics.py     # Training loss & per-class IoU plotter
├── requirements.txt
└── README.md