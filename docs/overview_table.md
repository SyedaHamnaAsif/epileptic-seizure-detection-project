| Dataset                           | Experiment                                             |   Accuracy |   Precision |    Recall |   F1-score |   ROC-AUC |   PR-AUC |
|:----------------------------------|:-------------------------------------------------------|-----------:|------------:|----------:|-----------:|----------:|---------:|
| UCI Epileptic Seizure Recognition | Pipeline A: Feature Selection -> Scaling               |   0.806111 |    1        | 0.0305556 |  0.0592992 |  0.491636 | 0.411319 |
| UCI Epileptic Seizure Recognition | Pipeline B: Scaling -> PCA                             |   0.808333 |    1        | 0.0416667 |  0.08      |  0.484502 | 0.426877 |
| UCI Epileptic Seizure Recognition | Order Test: PCA -> Scaling                             |   0.808889 |    1        | 0.0444444 |  0.0851064 |  0.483997 | 0.425744 |
| UCI Epileptic Seizure Recognition | Order Test: Scaling -> Feature Selection               |   0.806111 |    1        | 0.0305556 |  0.0592992 |  0.491636 | 0.411319 |
| UCI Epileptic Seizure Recognition | Regularization - L1                                    |   0.824444 |    1        | 0.122222  |  0.217822  |  0.51282  | 0.45363  |
| UCI Epileptic Seizure Recognition | Regularization - L2                                    |   0.825    |    1        | 0.125     |  0.222222  |  0.511015 | 0.447648 |
| UCI Epileptic Seizure Recognition | Regularization - Elastic Net                           |   0.823889 |    1        | 0.119444  |  0.2134    |  0.505152 | 0.459282 |
| UCI Epileptic Seizure Recognition | Imbalance - Baseline                                   |   0.825    |    1        | 0.125     |  0.222222  |  0.511015 | 0.447648 |
| UCI Epileptic Seizure Recognition | Imbalance - SMOTE                                      |   0.731111 |    0.361607 | 0.45      |  0.40099   |  0.530353 | 0.46592  |
| UCI Epileptic Seizure Recognition | Imbalance - Class Weighting                            |   0.730556 |    0.35012  | 0.405556  |  0.375804  |  0.519508 | 0.437747 |
| UCI Epileptic Seizure Recognition | Imbalance - Random Undersampling                       |   0.751667 |    0.384615 | 0.402778  |  0.393487  |  0.51625  | 0.458729 |
| UCI Epileptic Seizure Recognition | Underfitting: Strong Regularization + Few Features     |   0.813333 |    0.961538 | 0.0694444 |  0.129534  |  0.498181 | 0.438396 |
| UCI Epileptic Seizure Recognition | Overfitting: Polynomial Features + Weak Regularization |   0.948333 |    0.913313 | 0.819444  |  0.863836  |  0.971911 | 0.936245 |
| BEED                              | Pipeline A: Feature Selection -> Scaling               |   0.789444 |    0.705202 | 0.271111  |  0.391653  |  0.738593 | 0.55007  |
| BEED                              | Pipeline B: Scaling -> PCA                             |   0.741667 |    0.333333 | 0.0333333 |  0.0606061 |  0.635891 | 0.333327 |
| BEED                              | Order Test: PCA -> Scaling                             |   0.745    |    0.434783 | 0.0666667 |  0.115607  |  0.644505 | 0.368457 |
| BEED                              | Order Test: Scaling -> Feature Selection               |   0.789444 |    0.705202 | 0.271111  |  0.391653  |  0.738593 | 0.55007  |
| BEED                              | Regularization - L1                                    |   0.789444 |    0.705202 | 0.271111  |  0.391653  |  0.738283 | 0.549816 |
| BEED                              | Regularization - L2                                    |   0.789444 |    0.705202 | 0.271111  |  0.391653  |  0.738593 | 0.55007  |
| BEED                              | Regularization - Elastic Net                           |   0.789444 |    0.705202 | 0.271111  |  0.391653  |  0.738512 | 0.55005  |
| BEED                              | Imbalance - Baseline                                   |   0.789444 |    0.705202 | 0.271111  |  0.391653  |  0.738593 | 0.55007  |
| BEED                              | Imbalance - SMOTE                                      |   0.726667 |    0.46729  | 0.666667  |  0.549451  |  0.742653 | 0.54126  |
| BEED                              | Imbalance - Class Weighting                            |   0.721667 |    0.460949 | 0.668889  |  0.545784  |  0.741756 | 0.53698  |
| BEED                              | Imbalance - Random Undersampling                       |   0.712778 |    0.449624 | 0.664444  |  0.536323  |  0.735858 | 0.528204 |
| BEED                              | Underfitting: Strong Regularization + Few Features     |   0.730556 |    0.289157 | 0.0533333 |  0.0900563 |  0.658686 | 0.336977 |
| BEED                              | Overfitting: Polynomial Features + Weak Regularization |   0.948889 |    0.91055  | 0.882222  |  0.896163  |  0.982276 | 0.949599 |
| Third CSV Seizure Dataset         | Pipeline A: Feature Selection -> Scaling               |   0.806111 |    1        | 0.0305556 |  0.0592992 |  0.491636 | 0.411319 |
| Third CSV Seizure Dataset         | Pipeline B: Scaling -> PCA                             |   0.808333 |    1        | 0.0416667 |  0.08      |  0.484502 | 0.426877 |
| Third CSV Seizure Dataset         | Order Test: PCA -> Scaling                             |   0.808889 |    1        | 0.0444444 |  0.0851064 |  0.483997 | 0.425744 |
| Third CSV Seizure Dataset         | Order Test: Scaling -> Feature Selection               |   0.806111 |    1        | 0.0305556 |  0.0592992 |  0.491636 | 0.411319 |
| Third CSV Seizure Dataset         | Regularization - L1                                    |   0.824444 |    1        | 0.122222  |  0.217822  |  0.51282  | 0.45363  |
| Third CSV Seizure Dataset         | Regularization - L2                                    |   0.825    |    1        | 0.125     |  0.222222  |  0.511015 | 0.447648 |
| Third CSV Seizure Dataset         | Regularization - Elastic Net                           |   0.823889 |    1        | 0.119444  |  0.2134    |  0.505152 | 0.459282 |
| Third CSV Seizure Dataset         | Imbalance - Baseline                                   |   0.825    |    1        | 0.125     |  0.222222  |  0.511015 | 0.447648 |
| Third CSV Seizure Dataset         | Imbalance - SMOTE                                      |   0.731111 |    0.361607 | 0.45      |  0.40099   |  0.530353 | 0.46592  |
| Third CSV Seizure Dataset         | Imbalance - Class Weighting                            |   0.730556 |    0.35012  | 0.405556  |  0.375804  |  0.519508 | 0.437747 |
| Third CSV Seizure Dataset         | Imbalance - Random Undersampling                       |   0.751667 |    0.384615 | 0.402778  |  0.393487  |  0.51625  | 0.458729 |
| Third CSV Seizure Dataset         | Underfitting: Strong Regularization + Few Features     |   0.813333 |    0.961538 | 0.0694444 |  0.129534  |  0.498181 | 0.438396 |
| Third CSV Seizure Dataset         | Overfitting: Polynomial Features + Weak Regularization |   0.948333 |    0.913313 | 0.819444  |  0.863836  |  0.971911 | 0.936245 |