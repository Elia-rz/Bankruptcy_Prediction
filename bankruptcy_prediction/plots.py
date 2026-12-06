"""Exploratory plots and evaluation figures saved with reproducible filenames."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay

from .preprocessing import FinancialPreprocessor


def save_figures(X, y, comparison, y_holdout, predictions, scores, output_dir, random_state=42):
    out = Path(output_dir)
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

    fig, ax = plt.subplots(figsize=(6, 4))
    counts = np.bincount(y, minlength=2)
    ax.bar(["Not bankrupt", "Bankrupt"], counts, color=["#315b7d", "#b85942"])
    for i, count in enumerate(counts):
        ax.text(i, count, f"{count:,}", ha="center", va="bottom")
    ax.set(ylabel="Companies", title="Training labels: bankruptcy is rare")
    fig.tight_layout()
    fig.savefig(figs / "class_distribution.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, max(3, len(comparison) * 0.5)))
    table = comparison.iloc[::-1]
    ax.barh(table["model"], table["cv_recall"], xerr=table["cv_recall_std"], color="#315b7d")
    ax.set(xlabel="Mean development CV recall (error bars: fold SD)", xlim=(0, 1),
           title="Model comparison before holdout evaluation")
    fig.tight_layout()
    fig.savefig(figs / "model_comparison.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_holdout, predictions, labels=[0, 1], display_labels=["Not bankrupt", "Bankrupt"],
        colorbar=False, cmap="Blues", ax=axes[0],
    )
    PrecisionRecallDisplay.from_predictions(y_holdout, scores, ax=axes[1])
    axes[0].set_title("Selected model: reserved holdout")
    axes[1].axhline(np.mean(y_holdout), color="#888888", linestyle="--", label="Positive prevalence")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figs / "holdout_evaluation.png", dpi=160)
    plt.close(fig)

    # Exploratory only: this is fitted after selection and never used to score models.
    prepared = FinancialPreprocessor().fit_transform(X)
    pca = PCA(n_components=0.95, svd_solver="full").fit(prepared)
    pcs = pca.transform(prepared)
    groups = KMeans(n_clusters=6, n_init=10, random_state=random_state).fit_predict(pcs)
    pd.DataFrame({"cluster": groups, "bankrupt": np.asarray(y)}).groupby("cluster").agg(
        companies=("bankrupt", "size"), bankrupt_companies=("bankrupt", "sum"),
        bankruptcy_rate=("bankrupt", "mean"),
    ).to_csv(out / "exploratory_cluster_summary.csv")
    profile = X.assign(cluster=groups).groupby("cluster").mean()
    profile.to_csv(out / "exploratory_cluster_financial_means.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(np.arange(1, len(pca.explained_variance_ratio_) + 1),
                 np.cumsum(pca.explained_variance_ratio_), marker=".", color="#315b7d")
    axes[0].axhline(0.95, color="#b85942", linestyle="--")
    axes[0].set(xlabel="Principal components", ylabel="Cumulative explained variance")
    if pcs.shape[1] >= 2:
        scatter = axes[1].scatter(pcs[:, 0], pcs[:, 1], c=groups, s=6, alpha=0.5, cmap="tab10")
        axes[1].legend(*scatter.legend_elements(), title="Cluster", fontsize=7)
        axes[1].set(xlabel="PC1", ylabel="PC2")
    fig.suptitle("Exploratory clustering of all labeled companies (not evaluation)")
    fig.tight_layout()
    fig.savefig(figs / "exploratory_clusters.png", dpi=160)
    plt.close(fig)
