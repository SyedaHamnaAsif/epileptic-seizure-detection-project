# Presentation: Logistic Regression for Epileptic Seizure Detection

## Slide 1: Title Slide
*   **Title:** Comparative Analysis of Logistic Regression and Regularization for Epileptic Seizure Detection
*   **Subtitle:** A Data-Driven Study on Preprocessing, Imbalance, and Model Robustness
*   **Presenter:** Manus AI
*   **Context:** Semester Project Presentation

## Slide 2: The Clinical Challenge of Seizure Detection
*   **Insight:** Automated EEG analysis is essential for timely intervention in epilepsy management.
*   Manual EEG review is labor-intensive and prone to subjectivity.
*   Seizure events are rare (class imbalance), making detection a "needle in a haystack" problem.
*   **Clinical Priority:** High Recall is vital—missing a seizure (False Negative) has severe patient safety implications.

## Slide 3: Experimental Methodology & Datasets
*   **Insight:** Robust evaluation requires diverse datasets and a structured pipeline.
*   **Datasets:** UCI Epileptic Seizure Recognition and BEED datasets.
*   **Pipeline:** Preprocessing (Scaling, PCA) $\rightarrow$ Logistic Regression $\rightarrow$ Regularization $\rightarrow$ Imbalance Handling.
*   **Metrics:** Focus on PR-AUC and F1-score over simple Accuracy.

## Slide 4: Preprocessing Order: Why Scaling Must Precede PCA
*   **Insight:** Suboptimal preprocessing sequences lead to significant information loss.
*   **Finding:** Pipeline B (Scaling $\rightarrow$ PCA) outperformed Pipeline A in the UCI dataset (PR-AUC: 0.4269 vs 0.4113).
*   **Technical Reason:** PCA is variance-driven; unscaled features with large magnitudes dominate the components.
*   **Conclusion:** Proper normalization ensures all EEG channels contribute equally to the feature space.

## Slide 5: Regularization: Balancing Sparsity and Performance
*   **Insight:** L1 and L2 regularization offer distinct advantages for EEG feature management.
*   **L1 (Lasso):** Achieved 37.08% sparsity (112/178 features), identifying the most relevant EEG markers.
*   **L2 (Ridge):** Provided the best baseline F1-score (0.2222) by retaining all features with reduced weights.
*   **Elastic Net:** Acted as a hybrid, balancing feature selection (9.55% sparsity) and predictive power.

## Slide 6: Tackling Class Imbalance: The Impact of SMOTE
*   **Insight:** Synthetic oversampling is the most effective strategy for improving seizure recall.
*   **UCI Results:** SMOTE increased Recall from 0.125 to 0.450.
*   **BEED Results:** SMOTE increased Recall from 0.271 to 0.666.
*   **Trade-off:** Improved Recall comes at the cost of Precision, but this is clinically acceptable in diagnostics.

## Slide 7: Why PR-AUC is the Gold Standard for Seizure Data
*   **Insight:** Standard Accuracy and ROC-AUC can be misleading in imbalanced contexts.
*   **The Problem:** High Accuracy (e.g., 82.5%) can be achieved by never predicting a seizure.
*   **The Solution:** PR-AUC focuses on the Positive (Seizure) class, providing a realistic view of model utility.
*   **Observation:** SMOTE improved PR-AUC (0.4659) compared to the baseline (0.4476).

## Slide 8: Overfitting vs. Underfitting: The Danger of Unreal Performance
*   **Insight:** High accuracy in training often masks a failure to generalize.
*   **Overfitting:** Achieved 94.8% accuracy using polynomial features, but likely captured noise.
*   **Underfitting:** Strong regularization (ROC-AUC $\approx$ 0.5) resulted in a model no better than random guessing.
*   **Takeaway:** Interpretable models with moderate performance are more defendable than "black-box" overfitting.

## Slide 9: Comparative Summary of Findings
*   **Insight:** Model performance is a product of the entire pipeline, not just the classifier.
*   **Key Comparisons:**
    *   Preprocessing: Scaling $\rightarrow$ PCA is the most stable sequence.
    *   Regularization: L2 for performance, L1 for interpretability.
    *   Imbalance: SMOTE is superior to Class Weighting and Undersampling for Recall.

## Slide 10: Conclusion & Future Directions
*   **Insight:** Logistic Regression is a powerful baseline, but non-linear approaches are the next step.
*   **Summary:** We successfully improved seizure detection recall through targeted imbalance handling.
*   **Future Work:**
    *   Transition to Deep Learning (LSTMs/CNNs) for temporal patterns.
    *   Real-time deployment on wearable EEG devices.
    *   Ensemble methods to combine the strengths of multiple classifiers.
