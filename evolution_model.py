import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve
)

# Create output folder
os.makedirs("week6_outputs", exist_ok=True)

# Load dataset
df = pd.read_csv("cleaned_beauty_data.csv")

print("Dataset Shape:", df.shape)
print(df.head())

# Check event types
print("\nEvent Types:")
print(df["event_type"].value_counts(dropna=False))

# Create target variable
# 1 = Purchase, 0 = Other event
df = df.dropna(subset=["event_type"]).copy()

df["target"] = (
    df["event_type"].astype(str).str.lower() == "purchase"
).astype(int)

print("\nTarget Distribution:")
print(df["target"].value_counts())

if df["target"].nunique() < 2:
    raise ValueError(
        "Only one target class found. Check whether the dataset contains purchase events."
    )

# Feature engineering
df["event_time"] = pd.to_datetime(
    df["event_time"], errors="coerce"
)

df["event_hour"] = df["event_time"].dt.hour
df["day_of_week"] = df["event_time"].dt.dayofweek

df["price"] = pd.to_numeric(df["price"], errors="coerce")

# Select features
features = [
    "price",
    "event_hour",
    "day_of_week",
    "brand",
    "category_code"
]

X = df[features]
y = df["target"]

# Identify numerical and categorical columns
numeric_features = ["price", "event_hour", "day_of_week"]
categorical_features = ["brand", "category_code"]

# Preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=5, random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42
    )
}

results = []
roc_data = {}

# Train and evaluate models
for name, model in models.items():

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )
    auc = roc_auc_score(y_test, probabilities)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": auc
    })

    # Save confusion matrix
    cm = confusion_matrix(y_test, predictions)

    plt.figure(figsize=(6, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues"
    )
    plt.title(name + " - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()

    filename = name.lower().replace(" ", "_")
    plt.savefig(
        f"week6_outputs/{filename}_confusion_matrix.png"
    )
    plt.close()

    # ROC curve data
    fpr, tpr, thresholds = roc_curve(
        y_test, probabilities
    )
    roc_data[name] = (fpr, tpr, auc)

    print("\n", name)
    print(classification_report(
        y_test, predictions, zero_division=0
    ))

# Save results
results_df = pd.DataFrame(results)

results_df.to_csv(
    "week6_outputs/model_evaluation_results.csv",
    index=False
)

print("\nMODEL COMPARISON")
print(results_df)

# Model comparison chart
results_df.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"]
].plot(kind="bar", figsize=(11, 6))

plt.title("Model Performance Comparison")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("week6_outputs/model_comparison.png")
plt.close()

# ROC curve
plt.figure(figsize=(8, 6))

for name, (fpr, tpr, auc) in roc_data.items():
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")

plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.tight_layout()
plt.savefig("week6_outputs/roc_curve_comparison.png")
plt.close()

print("\nWeek 6 evaluation completed!")
print("Check the week6_outputs folder.")