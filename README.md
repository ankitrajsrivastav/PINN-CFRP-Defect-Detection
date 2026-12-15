# Physics-Informed Neural Networks for Unsupervised Defect Detection in CFRP Thermography

An end-to-end physics-informed deep learning framework for subsurface delamination and void segmentation in **Carbon Fiber-Reinforced Polymer (CFRP)** laminates using **Optical Pulsed Thermography (PT)**.

> **M.Tech Dissertation Research**  
> **Author:** Ankitraj Srivastav (`P25CS019`)  
> **Supervisor:** Dr. Sourajit Behera, Assistant Professor  
> **Institution:** Department of Computer Science & Engineering, Sardar Vallabhbhai National Institute of Technology (SVNIT), Surat

---

## Overview

Conventional deep segmentation networks treat infrared thermograms as static statistical pixel arrays, often misclassifying non-uniform optical flash illumination as defects and overfitting rapidly on small experimental datasets. This repository implements a three-stage physics-guided pipeline that overcomes both limitations:

1. **Adaptive Generative Augmentation (`StyleGAN2-ADA`):**  
   Expands the 1,034-frame ($234 \times 234$) Mendeley CFRP pulsed thermography sequence up to **2,400 samples** using non-leaking stochastic geometric and intensity augmentations controlled by an overfitting heuristic ($r_t$), preventing discriminator memorization.
2. **Dual-Network 3D Physics-Informed Neural Network (`Dual-PINN`):**  
   Models defect-free transient background cooling under Fourier's 3D heat diffusion equation without requiring subsurface depth ($z$) sensors:
   - **$\text{NN}_1$ ($8 \times 30$, $\tanh$):** Reconstructs the smooth surface background cooling field $\hat{u}(x,y,t)$.
   - **$\text{NN}_2$ ($2 \times 20$, $\tanh$):** Estimates the unmeasured through-thickness diffusion term $h(x,y,t) \approx \partial^2 u / \partial z^2$.
   - Trained via two-stage optimization (**Adam $\rightarrow$ L-BFGS**) using `tf.GradientTape` automatic differentiation to enforce governing PDE residuals and zero-flux boundary conditions.
3. **Thermal Residual Isolation & Pixel Classification (`8-Layer MLP`):**  
   Subtracts the reconstructed background from raw thermograms to isolate subsurface defect signatures:
   $$R(x,y,t) = I(x,y,t) - \hat{u}(x,y,t)$$
   and classifies pixels into defective vs. intact regions via an **8-layer MLP ($8 \times 30$)** with sigmoid thresholding.

---

## System Architecture

### 1. Project Pipeline
![Project ](image/pipeline_diagram(1).png)

### 2. StyleGAN2-ADA Data Augmentation Pipeline
![StyleGAN2-ADA Architecture](image/sgan.png)

### 3. Qualitative PINN Background Reconstruction & Residual Extraction
![PINN Residual Extraction](image/pinn_result.png)

---

## Repository Structure

```text
PINN-CFRP-Defect-Detection/
├── README.md                     # Project documentation, methodology, and benchmark results
├── .gitignore                    # Excludes large datasets, model checkpoints, and LaTeX temp files
├── requirements.txt              # Python package dependencies
├── src/
│   ├── preprocess.py             # Frame normalization [0,1] & chronological sequence preparation
│   ├── stylegan2_ada/            # StyleGAN2-ADA training & synthetic frame generation (1,034 -> 2,400)
│   ├── pinn_model.py             # Dual-Network PINN (NN1 8x30 + NN2 2x20) & composite PDE loss
│   ├── mlp_classifier.py         # 8-layer MLP (8x30) pixel-wise binary defect segmentation
│   └── evaluate.py               # 3D Heat Diffusion vs. 2D Thermal Diffusion F1 benchmarking
└── assets/
    ├── sgan.png                  # StyleGAN2-ADA architecture diagram
    └── pinn_residual_results.jpg # Original vs. PINN background vs. residual maps
