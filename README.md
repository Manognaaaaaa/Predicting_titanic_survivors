# Titanic Survival Prediction

A machine learning project built for the [Kaggle Titanic Competition](https://www.kaggle.com/competitions/titanic).

## Purpose

Predict whether a passenger survived the Titanic disaster based on features like age, sex, passenger class, and family size. The target variable is binary: `0 = died, 1 = survived`.

## Datasets

| File | Description |
|---|---|
| `train.csv` | 891 passengers with known survival outcomes — used to train the model |
| `test.csv` | 418 passengers without survival labels — the model predicts these |
| `gender_submission.csv` | Sample submission file showing the required output format |

## Pipeline

The full pipeline is documented step by step in `titanic.ipynb`:

1. **Load & First Look** — understand shape, columns, and missing values
2. **EDA** — explore survival rates by sex, class, and embarkation port
3. **Feature Engineering** — extract Title from Name, create FamilySize, IsAlone, and Deck from Cabin
4. **Handle Missing Values** — fill Age by median per Title group, Embarked by mode
5. **Encode Categoricals** — convert strings to integers using Label Encoding
6. **Select Features** — drop noise columns (PassengerId, Ticket, raw Name/Cabin)
7. **Model Selection** — 5-fold stratified cross-validation across Logistic Regression, Random Forest, and XGBoost
8. **Train & Evaluate** — confusion matrix and classification report on the best model
9. **Feature Importance** — which features the model relied on most

## Best Model

The final Kaggle submission uses a **soft-voting ensemble** of four tuned models:

- XGBoost
- Random Forest
- Extra Trees
- Gradient Boosting

The ensemble is trained on 19 engineered features including ticket frequency, fare per person, age group, and interaction terms (Sex × Pclass, Age × Pclass). Predictions are saved to `submission.csv` in the format required by Kaggle.