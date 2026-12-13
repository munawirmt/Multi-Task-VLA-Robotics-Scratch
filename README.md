# End-to-End Multi-Task Vision-Language-Action (VLA) Robotics Policy

An Embodied AI robotics project built **from scratch in PyTorch** that maps raw RGB visual observations and natural language instructions directly to continuous 4-DoF robotic arm control actions in a 3D physics simulator (`MuJoCo` / `Gymnasium-Robotics`).

## Live Telemetry & Action Demo
![VLA Robot Demo](robot_demo.gif)


*(Note: After uploading `robot_demo.mp4` to your repo, drag and drop it directly into this README editor on GitHub to auto-embed the video player!)*

## Project Highlights
* **Custom Multimodal Architecture:** Built from scratch without pre-trained APIs, combining a **3-Layer Convolutional Neural Network (CNN)** for visual feature extraction, a **GRU Language Encoder** for instruction tokenization, and a **Multi-Layer Perceptron (MLP)** action head.
* **Multi-Task Generalization:** Trained on 7,500 behavioral cloning trajectories across 3 distinct manipulation tasks:
  1. `pick and place block`
  2. `push block to target`
  3. `reach the red target`
* **Closed-Loop Sim Inference:** Executes real-time closed-loop control with a live OpenCV telemetry dashboard.

## Training Performance (MSE Loss Curve)
![Training Loss Curve](multitask_loss_curve.png)

## System Architecture
```text
RGB Camera (64x64x3) ──► [3-Layer CNN Encoder] ──┐
                                                  ├──► [Concatenation] ──► [MLP Policy Head] ──► 4-DoF Action (dx, dy, dz, gripper)
Text Command         ──► [Embedding + GRU]     ──┘
```

## How to Run Locally
1. **Install Dependencies:**
   ```bash
   pip install torch gymnasium gymnasium-robotics mujoco opencv-python matplotlib
   ```
2. **Collect Multi-Task Dataset:**
   ```bash
   python pro_1_collect_multitask.py
   ```
3. **Train VLA Model from Scratch:**
   ```bash
   python pro_2_train_multitask.py
   ```
4. **Run Live AI Dashboard:**
   ```bash
   python pro_3_live_dashboard.py
   ```
