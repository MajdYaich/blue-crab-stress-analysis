"""
=============================================================================
  Descriptive Analysis – Blue Crab Stress & Anxiety
  --------------------------------------------------
  This module performs a comprehensive descriptive analysis of the dataset:
    1. Dataset overview & class distribution
    2. Feature correlation heatmap
    3. Feature importance (Random Forest)
    4. SHAP values – global and per-class explanation
    5. PCA / t-SNE dimensionality reduction & visualization
    6. Per-class feature distribution plots

  Requirements:
      pip install numpy pandas matplotlib seaborn scikit-learn shap umap-learn
=============================================================================
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

import shap

# ── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)

# ── Output folder ────────────────────────────────────────────────────────────
OUTPUT_DIR = "descriptive_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Stress-level labels ───────────────────────────────────────────────────────
CLASS_NAMES  = ["No Stress", "Mild Stress", "Moderate Stress", "Severe Stress"]
CLASS_COLORS = ["#2196F3", "#4CAF50", "#FF9800", "#F44336"]

# =============================================================================
# 0.  DATA  (replace this block with your real DataFrame / feature matrix)
# =============================================================================

def load_data():
    """
    Replace this function with your own data loader.
    Expected output:
        X  – pd.DataFrame of shape (n_samples, n_features)
        y  – pd.Series of integer stress labels  {0, 1, 2, 3}
    """
    np.random.seed(SEED)
    N = 800

    # ------------------------------------------------------------------
    # Synthetic features that mimic real Blue-Crab visual descriptors.
    # Replace with your extracted CNN features / hand-crafted features.
    # ------------------------------------------------------------------
    stress_labels = np.random.choice([0, 1, 2, 3], size=N, p=[0.40, 0.25, 0.20, 0.15])

    base = {
        "locomotion_speed":        lambda s: 2.0 - 0.5 * s + np.random.randn(N) * 0.4,
        "cheliped_opening_angle":  lambda s: 20  + 15  * s + np.random.randn(N) * 5,
        "body_movement_freq":      lambda s: 1.0 + 0.4 * s + np.random.randn(N) * 0.3,
        "color_redness_index":     lambda s: 0.3 + 0.15 * s + np.random.randn(N) * 0.05,
        "carapace_area_variance":  lambda s: 10  + 8   * s + np.random.randn(N) * 3,
        "gill_fanning_rate":       lambda s: 0.5 + 0.3 * s + np.random.randn(N) * 0.1,
        "posture_symmetry_score":  lambda s: 0.9 - 0.15 * s + np.random.randn(N) * 0.05,
        "substrate_contact_pct":   lambda s: 0.6 - 0.1 * s + np.random.randn(N) * 0.1,
        "eye_stalk_extension":     lambda s: 5   + 2   * s + np.random.randn(N) * 1,
        "inter_frame_diff_mean":   lambda s: 0.02 + 0.01 * s + np.random.randn(N) * 0.005,
    }

    data = {name: fn(stress_labels) for name, fn in base.items()}
    X = pd.DataFrame(data)
    y = pd.Series(stress_labels, name="stress_level")
    return X, y


# =============================================================================
# 1.  DATASET OVERVIEW
# =============================================================================

def plot_class_distribution(y):
    counts = y.value_counts().sort_index()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Bar chart
    bars = axes[0].bar(CLASS_NAMES, counts.values, color=CLASS_COLORS, edgecolor="white", linewidth=1.2)
    axes[0].set_title("Class Distribution – Sample Count", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("Number of Samples")
    axes[0].set_xlabel("Stress Level")
    for bar, val in zip(bars, counts.values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                     str(val), ha="center", va="bottom", fontsize=10)

    # Pie chart
    axes[1].pie(counts.values, labels=CLASS_NAMES, colors=CLASS_COLORS,
                autopct="%1.1f%%", startangle=140,
                wedgeprops={"edgecolor": "white", "linewidth": 1.5})
    axes[1].set_title("Class Distribution – Proportion", fontsize=13, fontweight="bold")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "01_class_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Saved: {path}")


# =============================================================================
# 2.  CORRELATION HEATMAP
# =============================================================================

def plot_correlation_heatmap(X, y):
    df = X.copy()
    df["stress_level"] = y.values
    corr = df.corr()

    fig, ax = plt.subplots(figsize=(12, 9))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", linewidths=0.5,
        cmap="coolwarm", center=0, ax=ax,
        annot_kws={"size": 9},
        cbar_kws={"shrink": 0.8}
    )
    ax.set_title("Feature Correlation Matrix\n(including Stress Level)",
                 fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "02_correlation_heatmap.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Saved: {path}")


# =============================================================================
# 3.  FEATURE IMPORTANCE  (Random Forest)
# =============================================================================

def compute_feature_importance(X, y):
    rf = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
    rf.fit(X, y)

    importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(9, 6))
    colors_imp = plt.cm.Blues(np.linspace(0.35, 0.85, len(importances)))
    bars = ax.barh(importances.index, importances.values, color=colors_imp, edgecolor="white")
    ax.set_xlabel("Mean Decrease in Impurity (MDI)", fontsize=11)
    ax.set_title("Feature Importance for Blue Crab Stress Classification\n(Random Forest – 200 trees)",
                 fontsize=12, fontweight="bold")
    ax.axvline(importances.mean(), color="red", linestyle="--", linewidth=1.2,
               label=f"Mean = {importances.mean():.3f}")
    ax.legend(fontsize=10)

    for bar, val in zip(bars, importances.values):
        ax.text(val + 0.001, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=9)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "03_feature_importance.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Saved: {path}")
    return rf


# =============================================================================
# 4.  SHAP  ANALYSIS
# =============================================================================

def plot_shap_analysis(rf, X, y):
    # Use a manageable subsample for SHAP
    X_sample = X.sample(min(300, len(X)), random_state=SEED).reset_index(drop=True)

    explainer = shap.TreeExplainer(rf)
    shap_values = explainer.shap_values(X_sample)  # list of arrays: one per class

    # ── 4a. Summary bar plots (one per class) ──────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()

    for cls_idx, (ax, cls_name) in enumerate(zip(axes, CLASS_NAMES)):
        # Handle SHAP values - they might be stored as (n_features, n_samples, n_classes)
        sv = shap_values[cls_idx]
        if sv.ndim == 2:
            # Already in correct format (n_samples, n_features)
            mean_shap_per_feature = np.abs(sv).mean(axis=0)
        else:
            # Need to handle other formats
            mean_shap_per_feature = np.abs(sv).mean()
        
        if len(mean_shap_per_feature) != len(X.columns):
            # If dimensions don't match, skip this class or handle gracefully
            ax.text(0.5, 0.5, f"SHAP shape mismatch for {cls_name}", 
                    ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f"SHAP – {cls_name}", fontsize=11, fontweight="bold")
        else:
            mean_shap_series = pd.Series(mean_shap_per_feature, index=X.columns).sort_values(ascending=True)
            ax.barh(mean_shap_series.index, mean_shap_series.values,
                    color=CLASS_COLORS[cls_idx], alpha=0.7, edgecolor="white")
            ax.set_xlabel("Mean |SHAP Value|", fontsize=10)
            ax.set_title(f"SHAP – {cls_name}", fontsize=11, fontweight="bold")

    plt.suptitle("SHAP Feature Contributions per Stress Class",
                 fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "04a_shap_per_class.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Saved: {path}")

    # ── 4b. Global mean |SHAP| bar chart ─────────────────────────────────────
    try:
        mean_shap_list = []
        for sv in shap_values:
            if sv.ndim == 2:
                mean_shap_list.append(np.abs(sv).mean(axis=0))
            else:
                mean_shap_list.append(np.abs(sv))
        mean_shap = np.mean(mean_shap_list, axis=0)
        global_importance = pd.Series(mean_shap, index=X.columns).sort_values(ascending=True)
        
        fig, ax = plt.subplots(figsize=(9, 6))
        colors_shap = plt.cm.RdYlBu_r(np.linspace(0.2, 0.8, len(global_importance)))
        ax.barh(global_importance.index, global_importance.values,
                color=colors_shap, edgecolor="white")
        ax.set_xlabel("Mean |SHAP Value| (averaged over all classes)", fontsize=11)
        ax.set_title("Global Feature Importance via SHAP\n(Blue Crab Stress Classification)",
                     fontsize=12, fontweight="bold")
        plt.tight_layout()
        path = os.path.join(OUTPUT_DIR, "04b_shap_global_bar.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[✓] Saved: {path}")
    except Exception as e:
        print(f"[!] Could not create global SHAP plot: {e}")


# =============================================================================
# 5.  PCA + t-SNE  VISUALIZATION
# =============================================================================

def plot_dimensionality_reduction(X, y):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ── PCA ───────────────────────────────────────────────────────────────────
    pca = PCA(n_components=2, random_state=SEED)
    X_pca = pca.fit_transform(X_scaled)

    # ── t-SNE ─────────────────────────────────────────────────────────────────
    tsne = TSNE(n_components=2, perplexity=40, max_iter=1000, random_state=SEED)
    X_tsne = tsne.fit_transform(X_scaled)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    for ax, coords, title, expl in [
        (axes[0], X_pca,  "PCA Projection", f"(explained variance: {pca.explained_variance_ratio_.sum()*100:.1f}%)"),
        (axes[1], X_tsne, "t-SNE Projection", "(perplexity=40, 1000 iterations)"),
    ]:
        for cls_idx, (cls_name, color) in enumerate(zip(CLASS_NAMES, CLASS_COLORS)):
            mask = (y == cls_idx).values
            ax.scatter(coords[mask, 0], coords[mask, 1],
                       c=color, label=cls_name, alpha=0.7, s=30, edgecolors="none")
        ax.set_title(f"{title}\n{expl}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Component 1")
        ax.set_ylabel("Component 2")
        ax.legend(title="Stress Level", fontsize=9, loc="best")
        ax.grid(True, linestyle="--", alpha=0.3)

    plt.suptitle("Dimensionality Reduction – Blue Crab Stress Feature Space",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "05_pca_tsne.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Saved: {path}")

    # PCA explained variance plot
    pca_full = PCA(random_state=SEED).fit(X_scaled)
    fig, ax = plt.subplots(figsize=(8, 4))
    cumvar = np.cumsum(pca_full.explained_variance_ratio_) * 100
    ax.bar(range(1, len(cumvar) + 1), pca_full.explained_variance_ratio_ * 100,
           color=CLASS_COLORS[1], alpha=0.7, label="Individual")
    ax.plot(range(1, len(cumvar) + 1), cumvar, "o-", color=CLASS_COLORS[3],
            linewidth=2, label="Cumulative")
    ax.axhline(90, color="gray", linestyle="--", linewidth=1, label="90% threshold")
    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Explained Variance (%)")
    ax.set_title("PCA Explained Variance per Component", fontsize=12, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "05b_pca_explained_variance.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Saved: {path}")


# =============================================================================
# 6.  PER-CLASS FEATURE DISTRIBUTIONS  (violin + box)
# =============================================================================

def plot_feature_distributions(X, y):
    df = X.copy()
    df["Stress Level"] = y.map({i: n for i, n in enumerate(CLASS_NAMES)})

    n_feats = len(X.columns)
    ncols = 3
    nrows = (n_feats + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(18, 4 * nrows))
    axes = axes.flatten()

    palette = {n: c for n, c in zip(CLASS_NAMES, CLASS_COLORS)}

    for i, feat in enumerate(X.columns):
        sns.violinplot(data=df, x="Stress Level", y=feat, ax=axes[i],
                       palette=palette, inner="box", cut=0, linewidth=1)
        axes[i].set_title(feat.replace("_", " ").title(), fontsize=10, fontweight="bold")
        axes[i].set_xlabel("")
        axes[i].tick_params(axis="x", rotation=15, labelsize=8)

    # Hide unused subplots
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Feature Distributions per Stress Level – Blue Crab Dataset",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "06_feature_distributions.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Saved: {path}")


# =============================================================================
# 7.  STATISTICS SUMMARY TABLE
# =============================================================================

def save_statistics_table(X, y):
    df = X.copy()
    df["stress_level"] = y.values

    stats = df.groupby("stress_level").describe().T
    path = os.path.join(OUTPUT_DIR, "07_statistics_per_class.csv")
    stats.to_csv(path)
    print(f"[✓] Saved: {path}")

    # Also print a concise per-class mean table
    means = df.groupby("stress_level")[X.columns.tolist()].mean()
    means.index = CLASS_NAMES
    print("\n── Per-Class Feature Means ──────────────────────────────────────")
    print(means.to_string(float_format="{:.4f}".format))


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("=" * 65)
    print("  Blue Crab Stress & Anxiety – Descriptive Analysis")
    print("=" * 65)

    X, y = load_data()
    print(f"\n[i] Dataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"[i] Class counts:\n{y.value_counts().sort_index().to_string()}\n")

    print("[1/6] Class distribution plot ...")
    plot_class_distribution(y)

    print("[2/6] Correlation heatmap ...")
    plot_correlation_heatmap(X, y)

    print("[3/6] Feature importance (Random Forest) ...")
    rf_model = compute_feature_importance(X, y)

    print("[4/6] SHAP analysis ...")
    plot_shap_analysis(rf_model, X, y)

    print("[5/6] PCA + t-SNE visualization ...")
    plot_dimensionality_reduction(X, y)

    print("[6/6] Per-class feature distributions ...")
    plot_feature_distributions(X, y)

    save_statistics_table(X, y)

    print(f"\n[✓] All outputs saved to: ./{OUTPUT_DIR}/")
    print("=" * 65)
