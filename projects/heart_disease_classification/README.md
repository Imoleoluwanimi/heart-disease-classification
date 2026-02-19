# Heart Disease Classification Project 🫀
### Project Overview

Predicting heart disease risk from clinical data using machine learning. The goal is to identify high-risk patients while minimizing false negatives—crucial for healthcare decision-making.

### Dataset

Patient clinical measurements (age, blood pressure, cholesterol, etc.)

Nominal categorical features encoded numerically (e.g., sex, cp, thal)

Target: 1 = heart disease, 0 = no heart disease

Challenge: Some numeric features are actually categorical. Linear models can misinterpret these without proper encoding.

### Workflow

- Exploration & Cleaning: Inspect data, remove duplicates, check distributions.

Preprocessing:

- One-Hot Encode nominal features (sex, cp, fbs, restecg, exang, slope, ca, thal)

- Correct skewed numerical features with PowerTransformer

- Standardize features for linear models

- Handle class imbalance with RandomOverSampler

Model Training: Evaluate multiple models (Logistic Regression, KNN, Random Forest, XGBoost, Decision Tree) using cross-validation with recall as the metric.

Hyperparameter Tuning: RandomizedSearchCV to optimize Logistic Regression’s regularization and solver.

Evaluation: Test set evaluation, confusion matrix, precision, recall, F1-score.

Feature Importance: Identify which features most influence predictions.

### Key Results

Cross-validation recall (top 3 models):

Model	Recall
Logistic Regression	0.87
KNN	0.85
Random Forest	0.83

### Test Set Performance (Logistic Regression):

Accuracy: 0.82

Recall: 0.82

Precision: 0.82

F1-score: 0.82

### Confusion Matrix:

[[23  5]
 [ 6 27]]


### Top Influential Features (Logistic Regression):

ca_4 (number of major vessels colored) → increases risk

cp_0 (chest pain type 0) → decreases risk

ca_2, ca_0, cp_3 → strong positive influence

(Red bars = increase risk, Green bars = decrease risk in feature importance plot)

## Insights & Learnings

Nominal features encoded as integers must be One-Hot encoded to avoid misleading linear models.

Skewed numerical features can be transformed for better model performance.

Logistic Regression performed best for this dataset, showing meaningful patterns aligned with clinical expectations.

Feature importance provides interpretable insights for healthcare decision-making.

## How to Use

Clone this repository.

Open the Jupyter notebook to follow preprocessing, training, evaluation, and plotting steps.

Use the saved pipeline for predictions on new patient data:

import joblib
model = joblib.load("logistic_heart_model.pkl")
predictions = model.predict(new_data)

## Next Steps

Collect more patient data to improve generalization

Explore additional feature engineering (interaction terms, polynomial features)

Try ensemble methods or advanced hyperparameter tuning with Optuna