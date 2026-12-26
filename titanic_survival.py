"""
Titanic Survival Prediction

Predicts whether a passenger survived the Titanic disaster using
passenger information such as class, sex, age and fare.

Data: Kaggle Titanic train.csv (place it in the same folder as this script).
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

DATA_PATH = "train.csv"
RANDOM_STATE = 1

# 1. Load the data
df = pd.read_csv(DATA_PATH)
print(df.head())
print("\nShape (rows, columns):", df.shape)
print("\nMissing values per column:")
print(df.isnull().sum())

# 2. Exploratory analysis
print("\nOverall survival rate:", round(df["Survived"].mean(), 3))
print("\nSurvival rate by sex:")
print(df.groupby("Sex")["Survived"].mean())
print("\nSurvival rate by passenger class:")
print(df.groupby("Pclass")["Survived"].mean())

df.groupby("Sex")["Survived"].mean().plot(kind="bar", title="Survival rate by sex")
plt.ylabel("Survival rate")
plt.tight_layout()
plt.savefig("survival_by_sex.png", dpi=120)
plt.show()

# 3. Data cleaning
# Age: fill missing values with the median
df["Age"] = df["Age"].fillna(df["Age"].median())

# Embarked: only 2 values missing, fill with the most common port
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Drop Cabin (mostly missing) and identifier-like columns with little predictive value
df = df.drop(columns=["Cabin", "Name", "Ticket", "PassengerId"])

# 4. Feature engineering
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

# 5. Encode categorical variables
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
df = pd.get_dummies(df, columns=["Embarked"], drop_first=True)

print("\nFeatures after preprocessing:")
print(df.columns.drop("Survived").tolist())

# 6. Train/test split (80% / 20%)
X = df.drop(columns=["Survived"])
y = df["Survived"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# 7. Train and compare two models
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)
log_accuracy = accuracy_score(y_test, log_model.predict(X_test))

rf_model = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
rf_model.fit(X_train, y_train)
rf_predictions = rf_model.predict(X_test)
rf_accuracy = accuracy_score(y_test, rf_predictions)

print(f"\nLogistic Regression accuracy: {log_accuracy:.3f}")
print(f"Random Forest accuracy:       {rf_accuracy:.3f}")

# 8. Confusion matrix for the Random Forest
print("\nConfusion matrix (Random Forest):")
print(confusion_matrix(y_test, rf_predictions))

# 9. Feature importance
importance = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nFeature importance:")
print(importance.round(3))

importance.plot(kind="bar", title="Feature importance (Random Forest)")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=120)
plt.show()

# 10. Predict for a new passenger:
# 25-year-old woman, 1st class, travelling alone, fare 80, embarked at Southampton
new_passenger = pd.DataFrame([{
    "Pclass": 1, "Sex": 1, "Age": 25, "SibSp": 0, "Parch": 0,
    "Fare": 80, "FamilySize": 1, "IsAlone": 1,
    "Embarked_Q": 0, "Embarked_S": 1,
}])[X.columns]

result = rf_model.predict(new_passenger)[0]
print("\nNew passenger prediction:", "Survived" if result == 1 else "Did not survive")
