# Binary Classification Evaluation Report

**Telco Customer Churn Dataset \| Logistic Regression, Class Imbalance
and Model Comparison**

## 1. Project Overview

This notebook focuses on predicting customer churn using the Telco
Customer Churn dataset. The data was cleaned and prepared using binary
mapping, median imputation, standard scaling, and one-hot encoding.
Three classification models were evaluated: baseline Logistic
Regression, balanced Logistic Regression, and Decision Tree Classifier.
Model performance was compared using accuracy, confusion matrix,
precision, recall, F1-score, and ROC-AUC analysis.

## 2. Data Preparation

-   The target variable **Churn** was encoded as **0 for non-churn** and
    **1 for churn**.
-   The dataset was split into **5,634 training rows** and **1,409
    testing rows**.
-   Missing `TotalCharges` values were handled using median imputation
    learned from the training data.
-   `tenure`, `MonthlyCharges`, and `TotalCharges` were standardized
    using `StandardScaler`.
-   Remaining categorical features were one-hot encoded, resulting in
    **40 final input features**.

## 3. Metric Selection

Accuracy alone is not enough for this dataset because the classes are
imbalanced: the test set contains **1,036 non-churn customers** and only
**373 churn customers**. A model could obtain high accuracy by mostly
predicting the majority class while still missing many actual churners.

Therefore, precision, recall, and F1-score were also used. For churn
prediction, recall for class 1 is especially important because it tells
us what percentage of actual churners were correctly identified.
F1-score gives a balanced view of precision and recall. The ROC curve
and AUC score were also used to evaluate how well the baseline model
separates churners from non-churners across different thresholds.

## 4. Baseline Logistic Regression

The baseline Logistic Regression achieved **82.11% accuracy**. For
churned customers (class 1), it achieved **69% precision**, **60%
recall**, and an **F1-score of 64%**.

**Confusion Matrix:**

``` text
[[933, 103],
 [149, 224]]
```

This means the model correctly identified **224 actual churners** but
missed **149 churners**. Its overall performance was strong, but the
**60% churn recall** showed that many customers likely to leave were not
detected.

## 5. Imbalance Handling

To handle class imbalance, a second Logistic Regression model was
trained using `class_weight="balanced"`. This gives more importance to
the minority class during training.

The balanced model achieved **74.95% accuracy**, with **52% precision**,
**83% recall**, and a **64% F1-score** for churners.

**Confusion Matrix:**

``` text
[[748, 288],
 [ 65, 308]]
```

The most important improvement was in churn recall, which increased from
**60% to 83%**. False negatives dropped from **149 to only 65**, so the
balanced model identified many more actual churners. However, this came
with lower overall accuracy and more false positives.

## 6. Model Comparison

| Model | Accuracy | Churn Precision | Churn Recall | Churn F1-score |
| :--- | :---: | :---: | :---: | :---: |
| Baseline Logistic Regression | **82.11%** | **0.69** | 0.60 | **0.64** |
| Balanced Logistic Regression | 74.95% | 0.52 | **0.83** | **0.64** |
| Decision Tree | 71.68% | 0.47 | 0.50 | 0.48 |

The baseline Logistic Regression gave the best overall accuracy and the
strongest general performance. The balanced Logistic Regression gave the
highest recall for churners, making it the best choice when the main
goal is to detect as many customers at risk of leaving as possible. The
Decision Tree performed worst, with **71.68% accuracy** and only **50%
recall for churners**.

## 7. Logistic Regression vs Decision Tree

The baseline Logistic Regression performed better than the Decision
Tree: **82.11% accuracy versus 71.68%**, and a churn-class **F1-score of
0.64 versus 0.48**. Logistic Regression is generally more stable, while
a Decision Tree can change significantly with small changes in training
data. Both are interpretable: Logistic Regression uses feature
coefficients, while Decision Trees use simple if-else rules.

Decision Trees are also more likely to overfit when allowed to grow
without restrictions such as `max_depth`. The notebook used an
unrestricted `DecisionTreeClassifier` with `random_state=42`, and its
lower test performance shows that it did not generalize as well as
Logistic Regression on this dataset.

## 8. Final Model Decision

For overall predictive performance, the **baseline Logistic Regression**
is selected as the final model because it achieved the highest accuracy
(**82.11%**), the highest precision for churners (**0.69**), and a
strong F1-score of **0.64**.

However, if the business priority is to identify as many potential
churners as possible, the **balanced Logistic Regression** is preferable
because its churn recall is much higher at **83%**, compared with
**60%** for the baseline model. This reduces the number of missed
churners from **149 to 65**.

## 9. Final Takeaway

This notebook demonstrated a complete binary classification workflow,
including preprocessing, model training, confusion matrix
interpretation, classification metrics, ROC-AUC evaluation, class
imbalance handling, and model comparison. The baseline Logistic
Regression gave the best overall performance, while class balancing
greatly improved the ability to detect actual churners. The final model
choice therefore depends on whether overall accuracy or churn detection
recall is the main business priority.
