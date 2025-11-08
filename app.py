# ==========================================================
# 🌙 Luna — MDTM46B Project 1: Anomaly Detection Dashboard
# Streamlit App (Classical CV + Deep Learning Summary)
# ==========================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path
from PIL import Image

# ----------------------------------------------------------
# 🧩 Page Configuration
# ----------------------------------------------------------
st.set_page_config(
    page_title="Anomaly Detection Dashboard - Luna 🌙",
    page_icon="🧠",
    layout="wide"
)

# ----------------------------------------------------------
# 📁 Path Setup
# ----------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
DATASET_DIR = PROJECT_ROOT / "Dataset"
SUMMARY_PATH = RESULTS_DIR / "final_unified_report.csv"

# ----------------------------------------------------------
# 🏠 Header Section
# ----------------------------------------------------------
st.title("🧠 Anomaly Detection Project Dashboard — Luna 🌙")
st.markdown("""
### MDTM46B — Final Project  
A complete end-to-end **Anomaly Detection System** for industrial images.  
Built using **Classical CV (HOG, BoVW)** and **Deep Learning (ResNet18, ViT)**.
""")

# ----------------------------------------------------------
# 📘 Project Overview
# ----------------------------------------------------------
with st.expander("📖 Project Overview", expanded=True):
    st.markdown("""
    **Goal:**  
    Detect defects or anomalies in industrial products (like **toothbrush**, **hazelnut**, **bottle**, etc.)  
    using both traditional and modern techniques.

    **Workflow:**
    1. 📂 **Dataset Preparation:** Loaded structured folders of normal & defective images.  
    2. 🧩 **Classical CV Baselines:** HSV histograms, HOG features, and ORB + BoVW representations.  
    3. 🧠 **Deep Learning Models:** Feature extraction with ResNet18 and Vision Transformer (ViT).  
    4. 📊 **Evaluation:** Compared AUC scores to determine the best model per category.  
    5. 🎯 **Final Summary Report:** Generated `final_unified_report.csv` with all results.
    """)

# ----------------------------------------------------------
# 📊 Load and Display Summary Results
# ----------------------------------------------------------
st.subheader("📊 Model Comparison Summary")

if SUMMARY_PATH.exists():
    df = pd.read_csv(SUMMARY_PATH)
    st.success("✅ Results loaded successfully!")
    st.dataframe(df)
else:
    st.error("❌ Results file not found! Please make sure `results/final_unified_report.csv` exists.")
    st.stop()

# Melt data for visualization
if "category" in df.columns:
    df_plot = df.melt(id_vars="category", var_name="Model", value_name="AUC")
    df_plot["AUC"] = pd.to_numeric(df_plot["AUC"], errors="coerce")

    fig = px.bar(
        df_plot,
        x="category",
        y="AUC",
        color="Model",
        barmode="group",
        text_auto=".3f",
        title="AUC Score Comparison Across Categories"
    )
    fig.update_layout(xaxis_title="Category", yaxis_title="AUC Score", title_x=0.3)
    st.plotly_chart(fig, use_container_width=True)
else:
    st.warning("⚠️ No 'category' column found in results CSV. Please recheck the summary file.")

# ----------------------------------------------------------
# 📈 Average Model Performance Summary
# ----------------------------------------------------------
st.subheader("📈 Average Model Performance")
if "AUC" in df_plot.columns:
    avg_scores = df_plot.groupby("Model")["AUC"].mean().reset_index().sort_values("AUC", ascending=False)
    st.dataframe(avg_scores.style.highlight_max(color="lightgreen", subset=["AUC"]))
    best_model = avg_scores.iloc[0]["Model"]
    st.success(f"🏆 Best Performing Model: **{best_model}**")
else:
    st.warning("No valid AUC values found in the dataset.")

# ----------------------------------------------------------
# 🔍 CATEGORY EXPLORATION (toothbrush, hazelnut, etc.)
# ----------------------------------------------------------
st.subheader("🔍 Explore Individual Categories")

if DATASET_DIR.exists():
    categories = [p.name for p in sorted(DATASET_DIR.iterdir()) if p.is_dir()]
    selected_cat = st.selectbox("Select a category to explore:", categories)

    cat_path = DATASET_DIR / selected_cat
    good_dir = cat_path / "train" / "good"
    test_dir = cat_path / "test"

    st.markdown(f"### 📂 Category: `{selected_cat}`")

    col1, col2 = st.columns(2)

    # GOOD IMAGES
    with col1:
        st.markdown("#### ✅ Normal (Good) Samples")
        good_imgs = list(good_dir.rglob("*.png")) + list(good_dir.rglob("*.jpg"))
        if len(good_imgs) > 0:
            for img_path in good_imgs[:3]:
                st.image(Image.open(img_path), caption=f"Good: {img_path.name}", use_container_width=True)
        else:
            st.warning("No good images found in train/good.")

    # DEFECTIVE IMAGES
    with col2:
        st.markdown("#### ❌ Defective (Anomalous) Samples")
        defect_imgs = []
        if test_dir.exists():
            for defect_type in sorted(test_dir.iterdir()):
                if defect_type.is_dir():
                    imgs = list(defect_type.glob("*.png")) + list(defect_type.glob("*.jpg"))
                    if imgs:
                        defect_imgs.append((defect_type.name, imgs[0]))
            for defect_label, img_path in defect_imgs[:3]:
                st.image(Image.open(img_path), caption=f"Defect: {defect_label}", use_container_width=True)
        else:
            st.info("No test folder found for this category.")

    # AUC Score Chart for selected category
    if "category" in df.columns and selected_cat in df["category"].values:
        auc_data = df[df["category"] == selected_cat].iloc[0].to_dict()
        auc_df = pd.DataFrame(auc_data.items(), columns=["Model", "AUC"]).iloc[1:]
        auc_df["AUC"] = pd.to_numeric(auc_df["AUC"], errors="coerce")
        st.markdown(f"### 📈 Model AUC for `{selected_cat}`")
        st.bar_chart(auc_df.set_index("Model"))
    else:
        st.warning(f"No AUC data found for {selected_cat} in results CSV.")
else:
    st.error("❌ Dataset folder not found. Please ensure `Dataset/` exists in project root.")

# ----------------------------------------------------------
# 📄 Footer Section
# ----------------------------------------------------------
st.markdown("---")
st.markdown("""
### 🧾 Project Summary  
- **Author:** Indhumathi   
- **Course:** MDTM46B — Data Science Project  
- **Tech Stack:** Python, OpenCV, scikit-learn, PyTorch, Streamlit  
- **Models:** HOG, ORB-BoVW, ResNet18, ViT  
- **Goal:** Build a full anomaly detection pipeline to detect visual defects across multiple product categories.

📂 *Results automatically update from your `results/final_unified_report.csv` file.*

💡 Tip: You can zip this folder as `Final_1.zip` for submission or upload to GitHub.
""")

st.balloons()
