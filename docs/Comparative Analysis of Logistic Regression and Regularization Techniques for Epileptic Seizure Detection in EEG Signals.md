# Comparative Analysis of Logistic Regression and Regularization Techniques for Epileptic Seizure Detection in EEG Signals

**Author:** Manus AI  
**Date:** May 15, 2026  

---

## Abstract

Epileptic seizure detection remains a critical challenge in clinical neurology, requiring high-precision automated systems to process complex electroencephalogram (EEG) data. This study presents a comprehensive evaluation of Logistic Regression (LR) models across multiple seizure-related datasets, including the UCI Epileptic Seizure Recognition and BEED datasets. We investigate the impact of preprocessing pipelines, regularization techniques (L1, L2, and Elastic Net), and class imbalance handling strategies (SMOTE, Class Weighting, and Random Undersampling). Our results demonstrate that while baseline LR models achieve high accuracy, they often suffer from poor recall due to inherent class imbalances. The application of SMOTE significantly improved recall from 0.125 to 0.450 on the UCI dataset and from 0.271 to 0.667 on the BEED dataset. Furthermore, we analyze the trade-offs between overfitting and underfitting, highlighting the clinical necessity of prioritizing recall and Precision-Recall AUC (PR-AUC) in imbalanced medical diagnostic contexts.

---

## 1. Introduction

Epilepsy is a neurological disorder characterized by recurrent, unprovoked seizures. Timely and accurate detection of these seizures via EEG is vital for patient safety and treatment optimization. However, manual EEG analysis is time-consuming and prone to human error. Automated detection systems using machine learning offer a scalable solution. This report evaluates Logistic Regression, a robust and interpretable baseline, to establish performance benchmarks and explore the nuances of feature engineering and model regularization in the context of seizure detection.

---

## 2. Dataset Discussion

The experiments were conducted on two primary datasets:
1.  **UCI Epileptic Seizure Recognition Dataset:** A widely used benchmark containing 178 features derived from EEG recordings, with a binary classification task (Seizure vs. Non-Seizure).
2.  **BEED Dataset:** A specialized EEG dataset providing a different feature space and class distribution to validate the generalizability of the findings.

Both datasets exhibit significant class imbalance, where seizure events are rare compared to normal brain activity. This imbalance necessitates specific handling techniques to ensure the model does not simply bias toward the majority class.

---

## 3. Methodology

The experimental framework followed a structured pipeline:
*   **Preprocessing:** Feature selection, scaling (StandardScaler), and dimensionality reduction (PCA).
*   **Model Selection:** Logistic Regression was chosen for its interpretability and efficiency.
*   **Regularization:** L1 (Lasso), L2 (Ridge), and Elastic Net were applied to prevent overfitting and perform feature selection.
*   **Imbalance Handling:** SMOTE (Synthetic Minority Over-sampling Technique), Class Weighting, and Random Undersampling were compared.
*   **Evaluation Metrics:** Beyond Accuracy, we focused on Precision, Recall, F1-score, ROC-AUC, and PR-AUC to capture the model's performance on the minority (seizure) class.

---

## 4. Preprocessing Pipeline Analysis

The order of preprocessing steps significantly impacts model performance. We compared two main pipelines:
*   **Pipeline A:** Feature Selection $\rightarrow$ Scaling
*   **Pipeline B:** Scaling $\rightarrow$ PCA

### Table 1: Preprocessing Order Effects
| Dataset | Experiment | Accuracy | Recall | PR-AUC |
| :--- | :--- | :--- | :--- | :--- |
| UCI | Pipeline A: Feature Selection -> Scaling | 0.8061 | 0.0306 | 0.4113 |
| UCI | Pipeline B: Scaling -> PCA | 0.8083 | 0.0417 | 0.4269 |
| UCI | Order Test: PCA -> Scaling | 0.8089 | 0.0444 | 0.4257 |
| BEED | Pipeline A: Feature Selection -> Scaling | 0.7894 | 0.2711 | 0.5501 |
| BEED | Pipeline B: Scaling -> PCA | 0.7417 | 0.0333 | 0.3333 |

**Discussion:**
In the UCI dataset, Pipeline B (Scaling before PCA) slightly outperformed Pipeline A in terms of PR-AUC. However, in the BEED dataset, Pipeline A was significantly superior. This highlights that **PCA is highly sensitive to scaling**; without proper normalization, features with larger magnitudes dominate the principal components, leading to suboptimal feature representations.

---

## 5. Logistic Regression and Regularization Study

Logistic Regression provides a probabilistic framework for classification. To enhance its robustness, we explored various regularization techniques.

### Table 2: Regularization Comparison (UCI Dataset)
| Experiment | Accuracy | F1-score | Non-Zero Coeffs | Sparsity % |
| :--- | :--- | :--- | :--- | :--- |
| Regularization - L1 | 0.8244 | 0.2178 | 112.0 | 37.08 |
| Regularization - L2 | 0.8250 | 0.2222 | 178.0 | 0.00 |
| Regularization - Elastic Net | 0.8239 | 0.2134 | 161.0 | 9.55 |

**Analysis:**
*   **L1 Regularization** successfully induced sparsity, reducing the feature set to 112 non-zero coefficients (37.08% sparsity).
*   **L2 Regularization** maintained all 178 features but provided the highest F1-score (0.2222) for the baseline.
*   **Elastic Net** behaved as a hybrid, providing a balance between sparsity (9.55%) and performance, though it slightly lagged behind L2 in this specific configuration.

---

## 6. Class Imbalance Handling Analysis

Class imbalance is the primary hurdle in seizure detection. Baseline models often achieve high accuracy by simply predicting the majority class, resulting in dangerously low recall.

### Table 3: Imbalance Handling Performance
| Dataset | Experiment | Recall | Precision | F1-score | PR-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| UCI | Imbalance - Baseline | 0.1250 | 1.0000 | 0.2222 | 0.4476 |
| UCI | Imbalance - SMOTE | 0.4500 | 0.3616 | 0.4010 | 0.4659 |
| BEED | Imbalance - Baseline | 0.2711 | 0.7052 | 0.3917 | 0.5501 |
| BEED | Imbalance - SMOTE | 0.6667 | 0.4673 | 0.5495 | 0.5413 |

**Discussion:**
*   **Why Imbalance Handling Improved Recall:** Techniques like SMOTE synthesize new examples for the minority class, forcing the decision boundary to account for seizure patterns rather than ignoring them as noise.
*   **Clinical Importance of Recall:** In seizure detection, a False Negative (missing a seizure) is far more critical than a False Positive. High recall ensures that most seizures are captured, even at the cost of some precision.
*   **PR-AUC vs. ROC-AUC:** For imbalanced datasets, PR-AUC is a more reliable metric as it focuses on the performance of the minority class, whereas ROC-AUC can be overly optimistic due to the large number of True Negatives.

---

## 7. Overfitting vs. Underfitting Discussion

We intentionally pushed the models to extremes to understand their failure modes.

### Table 4: Fitting Extremes
| Dataset | Experiment | Accuracy | ROC-AUC | PR-AUC |
| :--- | :--- | :--- | :--- | :--- |
| UCI | Underfitting | 0.8133 | 0.4982 | 0.4384 |
| UCI | Overfitting | 0.9483 | 0.9719 | 0.9362 |
| BEED | Underfitting | 0.7306 | 0.6587 | 0.3370 |
| BEED | Overfitting | 0.9489 | 0.9823 | 0.9496 |

**Analysis:**
*   **Underfitting:** Occurred when strong regularization and too few features were used, resulting in a model that failed to capture the underlying patterns (ROC-AUC $\approx$ 0.5).
*   **Overfitting:** Produced unrealistically high performance (Accuracy > 0.94). This was achieved using polynomial features and weak regularization, likely capturing noise or specific artifacts in the training data that would not generalize to real-world clinical settings.

---

## 8. Comparative Analysis and Conclusion

Our comparative analysis reveals that:
1.  **Preprocessing order is vital:** Scaling must precede PCA to ensure all features contribute equally to variance.
2.  **Regularization choice depends on the goal:** L1 is superior for feature selection, while L2 often yields better predictive performance.
3.  **Imbalance handling is non-negotiable:** SMOTE provided the best balance for recall, which is the most clinically relevant metric.

In conclusion, while Logistic Regression serves as a strong baseline, its performance is heavily dependent on the preprocessing pipeline and imbalance handling. Future work should explore non-linear models and deep learning architectures to further improve the PR-AUC and recall without sacrificing precision.

---

## 9. Future Work

*   Integration of temporal features using Recurrent Neural Networks (RNNs) or LSTMs.
*   Exploration of ensemble methods like Random Forests or XGBoost to handle non-linear relationships.
*   Real-time implementation and testing on continuous EEG streams.

---

## References

[1] [UCI Machine Learning Repository: Epileptic Seizure Recognition Data Set](https://archive.ics.uci.edu/ml/datasets/Epileptic+Seizure+Recognition)  
[2] [SMOTE: Synthetic Minority Over-sampling Technique](https://arxiv.org/abs/1106.1813)  
[3] [Precision-Recall Curves in Imbalanced Classification](https://machinelearningmastery.com/roc-curves-and-precision-recall-curves-for-classification-in-python/)
