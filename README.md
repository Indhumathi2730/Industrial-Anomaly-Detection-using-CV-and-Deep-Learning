# 🧠 MDTM46B — Industrial Anomaly Detection using Classical CV and Deep Learning

### 🌙 Author: Luna  
📚 Course: MDTM46B — Data Science Project  
🏫 Project Type: Image-Based Anomaly Detection (Industrial Products)

---

## 🧩 Project Overview

This project focuses on **detecting defects and anomalies** in industrial product images such as **toothbrush, hazelnut, bottle, cable, and transistor**.  
The goal is to build a full anomaly detection pipeline — starting from classical computer vision methods to advanced deep learning architectures — and analyze model performance across multiple product categories.

---

## 🎯 Objectives

- Build a robust **anomaly detection system** using both **Classical CV** and **Deep Learning** techniques.  
- Automate dataset loading, preprocessing, and visualization.  
- Evaluate multiple feature extraction methods and compare results using **AUC scores**.  
- Visualize final insights through an interactive **Streamlit dashboard**.

---

## ⚙️ Tech Stack

| Category | Tools & Libraries |
|-----------|------------------|
| 🧩 **Core** | Python, NumPy, Pandas |
| 🎨 **Visualization** | Matplotlib, Seaborn, Plotly |
| 🖼️ **Image Processing** | OpenCV, scikit-image, Pillow |
| 🧠 **Machine Learning** | scikit-learn (HOG, ORB, BoVW) |
| 🤖 **Deep Learning** | PyTorch, TorchVision, timm (ResNet18, ViT) |
| 🌐 **Dashboard** | Streamlit |
| 📓 **Reports** | Jupyter Notebooks |

---

## 🚀 Phases Completed

| Phase | Description |
|--------|--------------|
| **1️⃣ Dataset Preview** | Loaded product categories and displayed sample images. |
| **2️⃣ Classical CV Baselines** | Used HOG, ORB, and BoVW for unsupervised anomaly detection. |
| **3️⃣ Deep Learning Models** | Applied ResNet18 and Vision Transformer (ViT) for feature-based classification. |
| **4️⃣ Result Analysis** | Compared models using AUC and visualized trends. |
| **5️⃣ Streamlit Dashboard** | Built a full interactive dashboard summarizing all phases and showing per-category results. |

---

## 📊 Results Summary

| Model | Description | Avg. AUC |
|--------|--------------|----------|
| 🧩 HOG | Texture & edge-based classical features | ~0.78 |
| 🧠 ORB + BoVW | Visual word clustering | ~0.82 |
| ⚡ ResNet18 | Deep CNN-based feature extraction | ~0.91 |
| 🚀 ViT | Vision Transformer (modern deep baseline) | ~0.93 |

✅ **Best Performing Model:** Vision Transformer (ViT)

---

## 🌐 Streamlit Dashboard

Run the dashboard locally to explore categories and results interactively:

```bash
streamlit run app.py


Final_1/
│
├── notebooks/
│   ├── step_2_dataset_preview.ipynb
│   ├── classical_baseline.ipynb
│   ├── deep_vit_baseline.ipynb
│   └── project_summary.ipynb
│
├── results/
│   ├── final_unified_report.csv
│   ├── final_report_summary.csv
│
├── Dataset/
│   ├── toothbrush/
│   ├── hazelnut/
│   ├── cable/
│   ├── bottle/
│   └── transistor/
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
