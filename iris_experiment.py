# -*- coding: utf-8 -*-
"""
鸢尾花（Iris）数据集机器学习基础实验
=====================================

实验内容
--------
1. 基础监督学习：KNN、决策树、逻辑回归 —— 用混淆矩阵观察分类效果
2. 模型对比：加入随机森林、SVM，与上面三个模型横向比较
3. 无监督视角：PCA 降维可视化 + K-means 聚类

运行方式
--------
    python iris_experiment.py

输出
----
    控制台：各模型的准确率、分类报告、5 折交叉验证结果
    figures/：混淆矩阵、模型对比、PCA、K-means 共 5 张图
"""

import os
import platform

import numpy as np
import sklearn
import matplotlib

matplotlib.use("Agg")  # 使用非交互后端，图片直接保存到文件
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    adjusted_rand_score,
    silhouette_score,
)

# ----------------------------------------------------------------------------
# 全局设置
# ----------------------------------------------------------------------------
RANDOM_STATE = 42
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BASE_DIR, "figures")

# 让图中的中文正常显示（Windows 自带微软雅黑/黑体）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120

CLASS_NAMES_CN = ["山鸢尾", "变色鸢尾", "维吉尼亚鸢尾"]


def print_title(text: str) -> None:
    """在控制台打印一个醒目的分隔标题。"""
    print()
    print("=" * 68)
    print(text)
    print("=" * 68)


def build_models() -> dict:
    """构造本实验用到的 5 个分类模型。

    需要按特征尺度计算的模型（KNN、逻辑回归、SVM）统一放进 Pipeline，
    先做标准化再训练，避免量纲影响。
    """
    return {
        "KNN": make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=5),
        ),
        "决策树": DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE),
        "逻辑回归": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        ),
        "随机森林": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
        "SVM": make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", C=1.0, gamma="scale", random_state=RANDOM_STATE),
        ),
    }


def plot_confusion_matrices(results: dict, filename: str, suptitle: str) -> None:
    """把若干模型的混淆矩阵画在一张图里并存盘。"""
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(4.3 * n, 3.9), constrained_layout=True)
    if n == 1:
        axes = [axes]

    for i, (ax, (name, item)) in enumerate(zip(axes, results.items())):
        disp = ConfusionMatrixDisplay(
            confusion_matrix=item["cm"], display_labels=CLASS_NAMES_CN
        )
        disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set_title(f"{name}（准确率 {item['acc']:.3f}）", fontsize=11)
        ax.set_xlabel("预测类别", fontsize=9)
        ax.set_ylabel("真实类别" if i == 0 else "", fontsize=9)
        ax.tick_params(labelsize=8)

    fig.suptitle(suptitle, fontsize=13)
    path = os.path.join(FIG_DIR, filename)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print(f"[图片已保存] {path}")


def evaluate(name: str, model, X_train, X_test, y_train, y_test) -> dict:
    """训练一个模型并输出准确率、分类报告和混淆矩阵。"""
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])

    print(f"\n----- {name} -----")
    print(f"测试集准确率：{acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES_CN, digits=4))

    return {"model": model, "acc": acc, "cm": cm, "y_pred": y_pred}


def basic_supervised(X_train, X_test, y_train, y_test) -> dict:
    """第一部分：三个基础模型的训练与混淆矩阵。"""
    print_title("一、基础模型：KNN / 决策树 / 逻辑回归")
    base_names = ["KNN", "决策树", "逻辑回归"]
    models = build_models()
    results = {}
    for name in base_names:
        results[name] = evaluate(name, models[name], X_train, X_test, y_train, y_test)

    print("\n【三个基础模型的混淆矩阵对比】")
    plot_confusion_matrices(results, "fig1_confusion_base.png", "基础模型混淆矩阵（测试集 45 个样本）")
    return results


def compare_all_models(X, y, X_train, X_test, y_train, y_test, base_results) -> dict:
    """第二部分：加入随机森林和 SVM，做 5 折交叉验证并横向对比。"""
    print_title("二、模型对比：加入随机森林与 SVM")
    models = build_models()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    all_results = {}
    rows = []

    for name, model in models.items():
        item = base_results.get(name) or evaluate(
            name, model, X_train, X_test, y_train, y_test
        )
        # 5 折交叉验证使用全部 150 个样本，结果比单次划分更稳定
        scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
        item["cv_mean"] = scores.mean()
        item["cv_std"] = scores.std()
        all_results[name] = item
        rows.append((name, item["acc"], scores.mean(), scores.std()))

    print("\n【五个模型汇总】")
    print(f"{'模型':<10}{'测试集准确率':>14}{'5折CV均值':>14}{'CV标准差':>12}")
    print("-" * 50)
    for name, acc, cv_mean, cv_std in rows:
        print(f"{name:<10}{acc:>14.4f}{cv_mean:>14.4f}{cv_std:>12.4f}")

    # 随机森林的特征重要性，可以解释"哪朵花的哪个部位最有区分度"
    rf = all_results["随机森林"]["model"]
    print("\n【随机森林特征重要性】")
    for fname, imp in sorted(
        zip(load_iris().feature_names, rf.feature_importances_), key=lambda x: -x[1]
    ):
        print(f"  {fname:<20}{imp:.4f}")

    # 图 2：五个模型的交叉验证准确率对比
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    names = [r[0] for r in rows]
    means = [r[2] for r in rows]
    stds = [r[3] for r in rows]
    colors = ["#8fbcd4", "#8fbcd4", "#8fbcd4", "#f0a15a", "#f0a15a"]
    bars = ax.bar(names, means, yerr=stds, capsize=5, color=colors, edgecolor="#4a4a4a")
    ax.set_ylim(0.80, 1.02)
    ax.set_ylabel("5 折交叉验证准确率")
    ax.set_title("五个分类模型的交叉验证准确率对比（误差棒为标准差）")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, m, s in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2, m + s + 0.006, f"{m:.3f}",
                ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "fig2_model_compare.png")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print(f"\n[图片已保存] {path}")

    print("\n【随机森林与 SVM 的混淆矩阵】")
    plot_confusion_matrices(
        {"随机森林": all_results["随机森林"], "SVM": all_results["SVM"]},
        "fig3_confusion_rf_svm.png",
        "随机森林与 SVM 的混淆矩阵（测试集）",
    )
    return all_results


def unsupervised_view(X, y) -> None:
    """第三部分：PCA 降维可视化 + K-means 聚类。"""
    print_title("三、无监督视角：PCA 降维与 K-means 聚类")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ---- PCA ----
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)
    ratios = pca.explained_variance_ratio_
    print(f"PCA 前两个主成分的方差解释率：{ratios[0]:.4f}, {ratios[1]:.4f}")
    print(f"累计解释率：{ratios.sum():.4f}")

    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    markers = ["o", "s", "^"]
    colors = ["#4c72b0", "#dd8452", "#55a868"]
    for i, (name, marker, color) in enumerate(zip(CLASS_NAMES_CN, markers, colors)):
        ax.scatter(X_pca[y == i, 0], X_pca[y == i, 1], s=45, marker=marker,
                   c=color, edgecolor="white", linewidth=0.6, label=name)
    ax.set_xlabel(f"第一主成分（{ratios[0]:.1%}）")
    ax.set_ylabel(f"第二主成分（{ratios[1]:.1%}）")
    ax.set_title("PCA 降维后的鸢尾花样本分布（按真实类别着色）")
    ax.legend()
    ax.grid(linestyle="--", alpha=0.4)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "fig4_pca.png")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print(f"[图片已保存] {path}")

    # ---- K-means ----
    kmeans = KMeans(n_clusters=3, n_init=10, random_state=RANDOM_STATE)
    cluster_labels = kmeans.fit_predict(X_scaled)
    ari = adjusted_rand_score(y, cluster_labels)
    sil = silhouette_score(X_scaled, cluster_labels)
    print(f"K-means 聚类数 k=3")
    print(f"调整兰德指数 ARI（聚类结果与真实标签的一致性）：{ari:.4f}")
    print(f"轮廓系数：{sil:.4f}")

    print("\n聚类结果交叉表（行=真实类别，列=聚类编号）：")
    print(f"{'':<12}" + "".join([f"{'簇' + str(c):>8}" for c in range(3)]))
    for i, name in enumerate(CLASS_NAMES_CN):
        counts = [int(np.sum((y == i) & (cluster_labels == c))) for c in range(3)]
        print(f"{name:<12}" + "".join([f"{c:>8}" for c in counts]))

    # 把聚类中心和样本点一起画到 PCA 平面上
    centers_pca = pca.transform(kmeans.cluster_centers_)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8), constrained_layout=True)

    for i, (name, marker, color) in enumerate(zip(CLASS_NAMES_CN, markers, colors)):
        axes[0].scatter(X_pca[y == i, 0], X_pca[y == i, 1], s=42, marker=marker,
                        c=color, edgecolor="white", linewidth=0.6, label=name)
    axes[0].set_title("真实类别")
    axes[0].legend(fontsize=8)

    scatter = axes[1].scatter(X_pca[:, 0], X_pca[:, 1], s=42,
                              c=cluster_labels, cmap="viridis",
                              edgecolor="white", linewidth=0.6)
    axes[1].scatter(centers_pca[:, 0], centers_pca[:, 1], s=220, marker="X",
                    c="red", edgecolor="black", linewidth=1.0, label="聚类中心")
    axes[1].set_title(f"K-means 聚类结果（ARI = {ari:.3f}）")
    axes[1].legend(fontsize=8)
    fig.colorbar(scatter, ax=axes[1], ticks=[0, 1, 2], label="簇编号")

    for ax in axes:
        ax.set_xlabel(f"第一主成分（{ratios[0]:.1%}）")
        ax.set_ylabel(f"第二主成分（{ratios[1]:.1%}）")
        ax.grid(linestyle="--", alpha=0.35)

    fig.suptitle("无监督聚类与真实类别的对比（PCA 平面上展示）", fontsize=12)
    path = os.path.join(FIG_DIR, "fig5_kmeans.png")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print(f"[图片已保存] {path}")


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)

    print_title("鸢尾花数据集机器学习基础实验")
    print(f"Python 版本：{platform.python_version()}")
    print(f"scikit-learn 版本：{sklearn.__version__}")
    print(f"NumPy 版本：{np.__version__}")
    print(f"操作系统：{platform.system()} {platform.release()}")

    # ---- 数据加载与划分 ----
    iris = load_iris()
    X, y = iris.data, iris.target

    print_title("零、数据集概览")
    print(f"样本数：{X.shape[0]}，特征数：{X.shape[1]}，类别数：{len(np.unique(y))}")
    print(f"特征：{', '.join(iris.feature_names)}")
    print(f"类别：{', '.join(CLASS_NAMES_CN)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=RANDOM_STATE, stratify=y
    )
    print(f"训练集：{X_train.shape[0]} 个样本，测试集：{X_test.shape[0]} 个样本"
          f"（7:3 分层抽样）")

    # ---- 三部分实验 ----
    base_results = basic_supervised(X_train, X_test, y_train, y_test)
    compare_all_models(X, y, X_train, X_test, y_train, y_test, base_results)
    unsupervised_view(X, y)

    print_title("实验结束，所有图片已保存到 figures/ 目录")


if __name__ == "__main__":
    main()