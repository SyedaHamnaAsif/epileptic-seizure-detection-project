import pandas as pd
import json
import numpy as np

def parse_confusion_matrix(cm_str):
    # Remove outer brackets and split into rows
    rows = cm_str.strip("[]").split("], [")
    parsed_cm = []
    for row in rows:
        # Remove inner brackets and split by comma, then convert to int
        parsed_cm.append([int(x) for x in row.strip("[]").split(", ")])
    return np.array(parsed_cm)

def calculate_metrics_from_cm(cm):
    tn, fp, fn, tp = cm.ravel()
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    return accuracy, precision, recall, f1

df = pd.read_csv("/home/ubuntu/upload/all_experiment_results.csv")

# Convert Confusion_Matrix string to numpy array
df["Confusion_Matrix_Parsed"] = df["Confusion_Matrix"].apply(parse_confusion_matrix)

# --- General Overview Table ---
overview_cols = ["Dataset", "Experiment", "Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "PR-AUC"]
overview_table = df[overview_cols].to_markdown(index=False)

# --- Preprocessing Pipeline Analysis ---
pipeline_analysis = df[df["Experiment"].str.contains("Pipeline|Order Test")]
pipeline_table = pipeline_analysis[overview_cols].to_markdown(index=False)

# --- Regularization Study ---
regularization_analysis = df[df["Experiment"].str.contains("Regularization - (L1|L2|Elastic Net)")]
regularization_table = regularization_analysis[["Dataset", "Experiment", "Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "PR-AUC", "Non_Zero_Coefficients", "Sparsity_Percent"]].to_markdown(index=False)

# --- Class Imbalance Handling Analysis ---
imbalance_analysis = df[df["Experiment"].str.contains("Imbalance")]
imbalance_table = imbalance_analysis[overview_cols].to_markdown(index=False)

# --- Overfitting vs Underfitting Discussion ---
fitting_analysis = df[df["Experiment"].str.contains("fitting")]
fitting_table = fitting_analysis[overview_cols].to_markdown(index=False)

# --- Extract Confusion Matrices for specific experiments ---
# Baseline (from Imbalance - Baseline)
baseline_cm_uci = df[(df["Dataset"] == "UCI Epileptic Seizure Recognition") & (df["Experiment"] == "Imbalance - Baseline")]["Confusion_Matrix_Parsed"].iloc[0]
baseline_cm_beed = df[(df["Dataset"] == "BEED") & (df["Experiment"] == "Imbalance - Baseline")]["Confusion_Matrix_Parsed"].iloc[0]

# SMOTE
smote_cm_uci = df[(df["Dataset"] == "UCI Epileptic Seizure Recognition") & (df["Experiment"] == "Imbalance - SMOTE")]["Confusion_Matrix_Parsed"].iloc[0]
smote_cm_beed = df[(df["Dataset"] == "BEED") & (df["Experiment"] == "Imbalance - SMOTE")]["Confusion_Matrix_Parsed"].iloc[0]

# Overfitting
overfitting_cm_uci = df[(df["Dataset"] == "UCI Epileptic Seizure Recognition") & (df["Experiment"] == "Overfitting: Polynomial Features + Weak Regularization")]["Confusion_Matrix_Parsed"].iloc[0]
overfitting_cm_beed = df[(df["Dataset"] == "BEED") & (df["Experiment"] == "Overfitting: Polynomial Features + Weak Regularization")]["Confusion_Matrix_Parsed"].iloc[0]

# Underfitting
underfitting_cm_uci = df[(df["Dataset"] == "UCI Epileptic Seizure Recognition") & (df["Experiment"] == "Underfitting: Strong Regularization + Few Features")]["Confusion_Matrix_Parsed"].iloc[0]
underfitting_cm_beed = df[(df["Dataset"] == "BEED") & (df["Experiment"] == "Underfitting: Strong Regularization + Few Features")]["Confusion_Matrix_Parsed"].iloc[0]


# Save tables and confusion matrices to files
with open("overview_table.md", "w") as f:
    f.write(overview_table)

with open("pipeline_table.md", "w") as f:
    f.write(pipeline_table)

with open("regularization_table.md", "w") as f:
    f.write(regularization_table)

with open("imbalance_table.md", "w") as f:
    f.write(imbalance_table)

with open("fitting_table.md", "w") as f:
    f.write(fitting_table)

with open("confusion_matrices.txt", "w") as f:
    f.write("Baseline UCI:\n" + str(baseline_cm_uci) + "\n\n")
    f.write("Baseline BEED:\n" + str(baseline_cm_beed) + "\n\n")
    f.write("SMOTE UCI:\n" + str(smote_cm_uci) + "\n\n")
    f.write("SMOTE BEED:\n" + str(smote_cm_beed) + "\n\n")
    f.write("Overfitting UCI:\n" + str(overfitting_cm_uci) + "\n\n")
    f.write("Overfitting BEED:\n" + str(overfitting_cm_beed) + "\n\n")
    f.write("Underfitting UCI:\n" + str(underfitting_cm_uci) + "\n\n")
    f.write("Underfitting BEED:\n" + str(underfitting_cm_beed) + "\n\n")


# Identify unique datasets
unique_datasets = df["Dataset"].unique().tolist()
with open("unique_datasets.txt", "w") as f:
    f.write(json.dumps(unique_datasets))

# Robust duplication check for 'Third CSV Seizure Dataset' vs 'UCI Epileptic Seizure Recognition'
# Compare only the relevant metric columns for all experiments
comparison_cols = ["Experiment", "Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "PR-AUC"]
uci_subset = df[df["Dataset"] == "UCI Epileptic Seizure Recognition"][comparison_cols].reset_index(drop=True)
third_subset = df[df["Dataset"] == "Third CSV Seizure Dataset"][comparison_cols].reset_index(drop=True)

is_duplicate_robust = uci_subset.equals(third_subset)
with open("dataset_duplication_check.txt", "w") as f:
    f.write(f"Is 'Third CSV Seizure Dataset' a duplicate of 'UCI Epileptic Seizure Recognition' (robust check)? {is_duplicate_robust}")


print("Analysis complete. Tables and confusion matrices saved to files.")
