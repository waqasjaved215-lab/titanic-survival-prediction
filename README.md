# Titanic Survival Prediction

A machine learning project that predicts whether a passenger survived the Titanic disaster, based on passenger information such as class, sex, age and fare.

## Dataset

Kaggle Titanic `train.csv`: 891 passengers, 12 columns. Overall survival rate is 38.4%.

Download it from [Kaggle](https://www.kaggle.com/c/titanic/data) and place `train.csv` in the same folder as the script.

## Approach

1. **Missing values**
   - Age (177 missing): filled with the median
   - Embarked (2 missing): filled with the most frequent port
   - Cabin (687 missing): dropped
2. **Feature engineering**: created `FamilySize` (SibSp + Parch + 1) and `IsAlone`
3. **Encoding**: mapped Sex to 0/1 and one-hot encoded Embarked
4. **Split**: 80% training / 20% test, stratified (`random_state=1`)
5. **Models**: Logistic Regression and Random Forest (100 trees)

## Results (test set: 179 passengers)

| Model | Accuracy |
|---|---|
| Logistic Regression | 81.0% |
| Random Forest | 82.1% |

Random Forest confusion matrix:

| | Predicted: died | Predicted: survived |
|---|---|---|
| **Actual: died** | 94 | 16 |
| **Actual: survived** | 16 | 53 |

## Insights

- Women survived at 74.2% versus 18.9% for men
- Survival fell with class: 63.0% (1st), 47.3% (2nd), 24.2% (3rd)
- The most important features for the Random Forest were Fare, Sex and Age

Results come from a single train/test split, so they may vary slightly with a different split. Cross-validation would give a more reliable estimate.

## Possible improvements

- Extract the title (Mr, Mrs, Miss, ...) from the Name column
- Tune hyperparameters with cross-validation
- Try gradient boosting models

## Tech stack

Python, pandas, scikit-learn, matplotlib

## How to run

```
pip install pandas scikit-learn matplotlib
python titanic_survival.py
```

The script prints the results and saves two plots: `survival_by_sex.png` and `feature_importance.png`.
