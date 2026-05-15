# -*- coding: utf-8 -*-
"""
FAST REAL CSV VERSION
Epileptic Seizure Detection using Logistic Regression

Use with these files in the same Colab folder:
1. Epileptic Seizure Recognition.csv
2. BEED_Data.csv
3. data.csv

This version is optimized for Colab CPU and avoids long 30+ minute runs.
It still covers the assignment requirements:
- 3 real CSV datasets
- 2 preprocessing pipelines
- preprocessing order comparison
- Logistic Regression baseline
- L1, L2, Elastic Net comparison
- sparsity analysis
- SMOTE, class weighting, undersampling
- overfitting and underfitting demonstration
- Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, confusion matrix
- CSV result tables and PNG graphs
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix
)

from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Keeps runtime manageable. You can increase later if needed.
MAX_ROWS_PER_DATASET = 6000


# ---------------------------------------------------------
# 1. DATA LOADING
# ---------------------------------------------------------

def detect_label_column(df):
    """Detect label column safely."""
    possible = ["y", "Y", "label", "Label", "class", "Class", "target", "Target"]
    for col in possible:
        if col in df.columns:
            return col
    return df.columns[-1]


def binarize_labels(y):
    """
    Converts labels to binary.
    Common seizure CSV format:
    - y = 1 means seizure
    - y = 2,3,4,5 means non-seizure
    If labels are already 0/1, keeps them.
    """
    y = pd.Series(y).copy()

    # Convert text labels if present
    if y.dtype == "object":
        y_lower = y.astype(str).str.lower().str.strip()
        seizure_words = ["seizure", "ictal", "epileptic", "yes", "true", "1"]
        y = y_lower.apply(lambda v: 1 if any(w in v for w in seizure_words) else 0)
        return y.astype(int)

    unique_vals = set(pd.Series(y).dropna().unique().tolist())

    if unique_vals.issubset({0, 1}):
        return y.astype(int)

    # UCI/Bonn style: 1 = seizure, all other classes = non-seizure
    return y.apply(lambda v: 1 if v == 1 else 0).astype(int)


def load_csv_dataset(path, dataset_name):
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    df = pd.read_csv(path)
    label_col = detect_label_column(df)

    y_raw = df[label_col]
    y = binarize_labels(y_raw)

    X = df.drop(columns=[label_col])

    # Drop text/id columns such as Unnamed, patient IDs, filenames, etc.
    # Keep only columns that can become numeric.
    X = X.apply(pd.to_numeric, errors="coerce")

    # Remove columns that are completely empty after conversion.
    X = X.dropna(axis=1, how="all")

    # Drop columns with only one unique value.
    nunique = X.nunique(dropna=True)
    X = X.loc[:, nunique > 1]

    # Optional row sampling for speed while preserving class ratio.
    if len(X) > MAX_ROWS_PER_DATASET:
        temp = X.copy()
        temp["_target_"] = y.values
        sampled = (
            temp.groupby("_target_", group_keys=False)
            .apply(lambda g: g.sample(
                n=min(len(g), max(1, int(MAX_ROWS_PER_DATASET * len(g) / len(temp)))),
                random_state=RANDOM_STATE
            ))
            .sample(frac=1, random_state=RANDOM_STATE)
        )
        y = sampled["_target_"].astype(int)
        X = sampled.drop(columns=["_target_"])

    print(f"\n==============================")
    print(f"Loaded: {dataset_name}")
    print(f"File: {path}")
    print(f"Samples: {X.shape[0]}")
    print(f"Features: {X.shape[1]}")
    print(f"Label column used: {label_col}")
    print("Class distribution:")
    print(y.value_counts().sort_index())
    print(f"Seizure ratio: {y.mean():.4f}")

    return X.reset_index(drop=True), y.reset_index(drop=True)


# ---------------------------------------------------------
# 2. EVALUATION
# ---------------------------------------------------------

def evaluate_model(model, X_test, y_test, dataset_name, experiment_name):
    y_pred = model.predict(X_test)

    try:
        y_prob = model.predict_proba(X_test)[:, 1]
    except Exception:
        y_prob = y_pred

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    try:
        roc = roc_auc_score(y_test, y_prob)
    except Exception:
        roc = np.nan

    try:
        pr = average_precision_score(y_test, y_prob)
    except Exception:
        pr = np.nan

    cm = confusion_matrix(y_test, y_pred)

    print(f"\n--- {dataset_name}: {experiment_name} ---")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")
    print(f"ROC-AUC  : {roc:.4f}")
    print(f"PR-AUC   : {pr:.4f}")
    print("Confusion Matrix:")
    print(cm)

    return {
        "Dataset": dataset_name,
        "Experiment": experiment_name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-score": f1,
        "ROC-AUC": roc,
        "PR-AUC": pr,
        "Confusion_Matrix": cm.tolist()
    }


def safe_k(X, requested):
    return max(1, min(requested, X.shape[1]))


def base_lr(**kwargs):
    defaults = dict(max_iter=1000, random_state=RANDOM_STATE)
    defaults.update(kwargs)
    return LogisticRegression(**defaults)


# ---------------------------------------------------------
# 3. PREPROCESSING PIPELINES
# ---------------------------------------------------------

def preprocessing_order_study(X_train, X_test, y_train, y_test, dataset_name):
    rows = []

    # Pipeline A: Feature Selection -> Scaling
    pipe_a = ImbPipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("feature_selection", SelectKBest(f_classif, k=safe_k(X_train, 20))),
        ("scaler", StandardScaler()),
        ("classifier", base_lr(solver="liblinear"))
    ])
    pipe_a.fit(X_train, y_train)
    rows.append(evaluate_model(pipe_a, X_test, y_test, dataset_name,
                               "Pipeline A: Feature Selection -> Scaling"))

    # Pipeline B: Scaling -> PCA
    pipe_b = ImbPipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.95)),
        ("classifier", base_lr(solver="liblinear"))
    ])
    pipe_b.fit(X_train, y_train)
    rows.append(evaluate_model(pipe_b, X_test, y_test, dataset_name,
                               "Pipeline B: Scaling -> PCA"))

    # Order test: PCA -> Scaling
    pipe_wrong_order = ImbPipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("pca", PCA(n_components=0.95)),
        ("scaler", StandardScaler()),
        ("classifier", base_lr(solver="liblinear"))
    ])
    pipe_wrong_order.fit(X_train, y_train)
    rows.append(evaluate_model(pipe_wrong_order, X_test, y_test, dataset_name,
                               "Order Test: PCA -> Scaling"))

    # Order test: Scaling -> Feature Selection
    pipe_scale_fs = ImbPipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("feature_selection", SelectKBest(f_classif, k=safe_k(X_train, 20))),
        ("classifier", base_lr(solver="liblinear"))
    ])
    pipe_scale_fs.fit(X_train, y_train)
    rows.append(evaluate_model(pipe_scale_fs, X_test, y_test, dataset_name,
                               "Order Test: Scaling -> Feature Selection"))

    return rows


# ---------------------------------------------------------
# 4. REGULARIZATION STUDY
# ---------------------------------------------------------

def regularization_study(X_train, X_test, y_train, y_test, dataset_name):
    rows = []
    cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=RANDOM_STATE)

    configs = [
        ("L1", base_lr(penalty="l1", solver="liblinear"), {"classifier__C": [0.1, 1]}),
        ("L2", base_lr(penalty="l2", solver="liblinear"), {"classifier__C": [0.1, 1]}),
        # Elastic Net is the slow part, so keep it tiny but valid.
        ("Elastic Net", base_lr(penalty="elasticnet", solver="saga", max_iter=800),
         {"classifier__C": [0.1, 1], "classifier__l1_ratio": [0.5]}),
    ]

    for reg_name, clf, grid in configs:
        pipe = ImbPipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", clf)
        ])

        search = GridSearchCV(
            pipe,
            param_grid=grid,
            scoring="average_precision",
            cv=cv,
            n_jobs=-1,
            error_score="raise"
        )

        search.fit(X_train, y_train)

        row = evaluate_model(search.best_estimator_, X_test, y_test, dataset_name,
                             f"Regularization - {reg_name}")
        row["Regularization"] = reg_name
        row["Best_Params"] = str(search.best_params_)

        coef = search.best_estimator_.named_steps["classifier"].coef_[0]
        non_zero = int(np.sum(np.abs(coef) > 1e-8))
        total = len(coef)
        row["Non_Zero_Coefficients"] = non_zero
        row["Sparsity_Percent"] = round(100 * (1 - non_zero / total), 2)

        rows.append(row)

    return rows


# ---------------------------------------------------------
# 5. CLASS IMBALANCE STUDY
# ---------------------------------------------------------

def imbalance_study(X_train, X_test, y_train, y_test, dataset_name):
    rows = []

    baseline = ImbPipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", base_lr(solver="liblinear"))
    ])
    baseline.fit(X_train, y_train)
    rows.append(evaluate_model(baseline, X_test, y_test, dataset_name, "Imbalance - Baseline"))

    minority_count = int(pd.Series(y_train).value_counts().min())
    k_neighbors = max(1, min(3, minority_count - 1))

    smote = ImbPipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=k_neighbors)),
        ("scaler", StandardScaler()),
        ("classifier", base_lr(solver="liblinear"))
    ])
    smote.fit(X_train, y_train)
    rows.append(evaluate_model(smote, X_test, y_test, dataset_name, "Imbalance - SMOTE"))

    class_weight = ImbPipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", base_lr(solver="liblinear", class_weight="balanced"))
    ])
    class_weight.fit(X_train, y_train)
    rows.append(evaluate_model(class_weight, X_test, y_test, dataset_name, "Imbalance - Class Weighting"))

    undersample = ImbPipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("undersampler", RandomUnderSampler(random_state=RANDOM_STATE)),
        ("scaler", StandardScaler()),
        ("classifier", base_lr(solver="liblinear"))
    ])
    undersample.fit(X_train, y_train)
    rows.append(evaluate_model(undersample, X_test, y_test, dataset_name, "Imbalance - Random Undersampling"))

    return rows


# ---------------------------------------------------------
# 6. OVERFITTING / UNDERFITTING
# ---------------------------------------------------------

def complexity_study(X_train, X_test, y_train, y_test, dataset_name):
    rows = []

    # Underfit: very few features + very strong regularization
    underfit = ImbPipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("feature_selection", SelectKBest(f_classif, k=safe_k(X_train, 5))),
        ("scaler", StandardScaler()),
        ("classifier", base_lr(C=0.0001, solver="liblinear"))
    ])
    underfit.fit(X_train, y_train)
    rows.append(evaluate_model(underfit, X_test, y_test, dataset_name,
                               "Underfitting: Strong Regularization + Few Features"))

    # Overfit: polynomial expansion but kept manageable
    overfit = ImbPipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("feature_selection", SelectKBest(f_classif, k=safe_k(X_train, 25))),
        ("scaler", StandardScaler()),
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ("feature_selection_2", SelectKBest(f_classif, k=80)),
        ("classifier", base_lr(C=1000, solver="liblinear"))
    ])
    overfit.fit(X_train, y_train)
    rows.append(evaluate_model(overfit, X_test, y_test, dataset_name,
                               "Overfitting: Polynomial Features + Weak Regularization"))

    return rows


# ---------------------------------------------------------
# 7. PLOTS AND OUTPUTS
# ---------------------------------------------------------

def make_plots(results_df):
    sns.set_theme(style="whitegrid")

    results_df.to_csv(os.path.join(OUTPUT_DIR, "all_experiment_results.csv"), index=False)

    reg_df = results_df[results_df["Experiment"].str.contains("Regularization", na=False)].copy()
    imb_df = results_df[results_df["Experiment"].str.contains("Imbalance", na=False)].copy()
    prep_df = results_df[results_df["Experiment"].str.contains("Pipeline|Order Test", na=False)].copy()
    comp_df = results_df[results_df["Experiment"].str.contains("Underfitting|Overfitting", na=False)].copy()

    reg_df.to_csv(os.path.join(OUTPUT_DIR, "regularization_comparison.csv"), index=False)
    imb_df.to_csv(os.path.join(OUTPUT_DIR, "imbalance_handling_comparison.csv"), index=False)
    prep_df.to_csv(os.path.join(OUTPUT_DIR, "preprocessing_order_comparison.csv"), index=False)
    comp_df.to_csv(os.path.join(OUTPUT_DIR, "overfitting_underfitting_comparison.csv"), index=False)

    if not reg_df.empty:
        plt.figure(figsize=(11, 6))
        sns.barplot(data=reg_df, x="Dataset", y="PR-AUC", hue="Regularization")
        plt.title("Regularization Comparison using PR-AUC")
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "regularization_prauc_comparison.png"), dpi=200)
        plt.close()

        plt.figure(figsize=(11, 6))
        sns.barplot(data=reg_df, x="Dataset", y="Sparsity_Percent", hue="Regularization")
        plt.title("Sparsity Effect of L1, L2, and Elastic Net")
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "regularization_sparsity_comparison.png"), dpi=200)
        plt.close()

    if not imb_df.empty:
        temp = imb_df.copy()
        temp["Method"] = temp["Experiment"].str.replace("Imbalance - ", "", regex=False)

        plt.figure(figsize=(11, 6))
        sns.barplot(data=temp, x="Dataset", y="F1-score", hue="Method")
        plt.title("Impact of Imbalance Handling on F1-score")
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "imbalance_f1_comparison.png"), dpi=200)
        plt.close()

        plt.figure(figsize=(11, 6))
        sns.barplot(data=temp, x="Dataset", y="Recall", hue="Method")
        plt.title("Impact of Imbalance Handling on Recall")
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "imbalance_recall_comparison.png"), dpi=200)
        plt.close()

    if not prep_df.empty:
        plt.figure(figsize=(11, 6))
        sns.barplot(data=prep_df, x="Dataset", y="PR-AUC", hue="Experiment")
        plt.title("Preprocessing Order Comparison using PR-AUC")
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "preprocessing_order_prauc_comparison.png"), dpi=200)
        plt.close()

    # Conceptual bias-variance plot
    x = np.linspace(0.1, 10, 100)
    train_error = 1 / (x + 1) + 0.1
    val_error = 1 / (x + 1) + 0.1 + (x - 2.5) ** 2 / 22
    val_error[x < 2.5] = 1 / (x[x < 2.5] + 1) + 0.18

    plt.figure(figsize=(8, 5))
    plt.plot(x, train_error, label="Training Error")
    plt.plot(x, val_error, label="Validation Error")
    plt.axvline(x=2.5, linestyle="--", label="Optimal Complexity")
    plt.text(0.6, 0.78, "Underfitting")
    plt.text(7.0, 0.78, "Overfitting")
    plt.xlabel("Model Complexity / Lower Regularization")
    plt.ylabel("Error")
    plt.title("Bias-Variance Tradeoff")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "bias_variance_tradeoff.png"), dpi=200)
    plt.close()


# ---------------------------------------------------------
# 8. MAIN
# ---------------------------------------------------------

def run_for_dataset(X, y, dataset_name):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE
    )

    rows = []
    rows.extend(preprocessing_order_study(X_train, X_test, y_train, y_test, dataset_name))
    rows.extend(regularization_study(X_train, X_test, y_train, y_test, dataset_name))
    rows.extend(imbalance_study(X_train, X_test, y_train, y_test, dataset_name))
    rows.extend(complexity_study(X_train, X_test, y_train, y_test, dataset_name))

    return rows


def main():
    datasets = {
        "UCI Epileptic Seizure Recognition": "Epileptic Seizure Recognition.csv",
        "BEED": "BEED_Data.csv",
        "Third CSV Seizure Dataset": "data.csv",
    }

    all_rows = []

    for dataset_name, path in datasets.items():
        X, y = load_csv_dataset(path, dataset_name)
        if y.nunique() < 2:
            print(f"Skipping {dataset_name}: only one class found after label conversion.")
            continue

        all_rows.extend(run_for_dataset(X, y, dataset_name))

    results_df = pd.DataFrame(all_rows)
    make_plots(results_df)

    print("\nDONE ✅")
    print("Check the outputs folder. Generated:")
    for file in sorted(os.listdir(OUTPUT_DIR)):
        print(" -", os.path.join(OUTPUT_DIR, file))


if __name__ == "__main__":
    main()
