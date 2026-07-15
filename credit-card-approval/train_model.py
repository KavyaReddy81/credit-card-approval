"""
train_model.py
----------------
End-to-end training pipeline for the Credit Card Approval Prediction System.

Steps performed:
1. Load dataset (or generate a realistic synthetic one if not found).
2. Exploratory Data Analysis (EDA) with count/distribution plots.
3. Data cleaning: missing values, duplicates.
4. Feature engineering & encoding.
5. Train Logistic Regression, Decision Tree, Random Forest, XGBoost.
6. Evaluate (accuracy, confusion matrix, classification report).
7. Save the best model + preprocessing pipeline with joblib.
"""

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "credit_card.csv")
MODEL_DIR = os.path.join(BASE_DIR, "model")
PLOTS_DIR = os.path.join(BASE_DIR, "static", "plots")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)


# ----------------------------------------------------------------------------
# 1. Load / generate dataset
# ----------------------------------------------------------------------------
NUMERIC_FEATURES = [
    "CNT_CHILDREN",
    "AMT_INCOME_TOTAL",
    "AGE_YEARS",
    "YEARS_EMPLOYED",
    "CNT_FAM_MEMBERS",
]

CATEGORICAL_FEATURES = [
    "CODE_GENDER",
    "FLAG_OWN_CAR",
    "FLAG_OWN_REALTY",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE",
    "OCCUPATION_TYPE",
]

TARGET = "Approved"


def generate_synthetic_dataset(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic synthetic credit-card-approval dataset."""
    rng = np.random.default_rng(seed)

    gender = rng.choice(["M", "F"], size=n, p=[0.45, 0.55])
    own_car = rng.choice(["Y", "N"], size=n, p=[0.4, 0.6])
    own_realty = rng.choice(["Y", "N"], size=n, p=[0.65, 0.35])
    cnt_children = rng.integers(0, 5, size=n)
    income = rng.normal(180000, 90000, size=n).clip(30000, 1_500_000)
    income_type = rng.choice(
        ["Working", "Commercial associate", "Pensioner", "State servant", "Student"],
        size=n,
        p=[0.55, 0.22, 0.15, 0.07, 0.01],
    )
    education = rng.choice(
        [
            "Secondary / secondary special",
            "Higher education",
            "Incomplete higher",
            "Lower secondary",
            "Academic degree",
        ],
        size=n,
        p=[0.55, 0.28, 0.10, 0.06, 0.01],
    )
    family_status = rng.choice(
        ["Married", "Single / not married", "Civil marriage", "Separated", "Widow"],
        size=n,
        p=[0.60, 0.20, 0.10, 0.06, 0.04],
    )
    housing = rng.choice(
        [
            "House / apartment",
            "With parents",
            "Municipal apartment",
            "Rented apartment",
            "Office apartment",
            "Co-op apartment",
        ],
        size=n,
        p=[0.75, 0.10, 0.06, 0.05, 0.02, 0.02],
    )
    age = rng.integers(21, 68, size=n)
    years_employed = np.where(
        income_type == "Pensioner",
        0,
        rng.integers(0, 40, size=n),
    )
    cnt_fam = cnt_children + rng.integers(1, 3, size=n)
    occupation = rng.choice(
        [
            "Laborers", "Core staff", "Sales staff", "Managers", "Drivers",
            "High skill tech staff", "Accountants", "Medicine staff",
            "Cooking staff", "Security staff", "Cleaning staff", "Private service staff",
            "Low-skill Laborers", "Waiters/barmen staff", "Secretaries", "Realty agents",
            "HR staff", "IT staff",
        ],
        size=n,
    )

    # Approval logic: higher income, more education, stable employment => higher approval
    score = (
        (income / 200000)
        + (years_employed / 20)
        + (age / 60)
        + np.where(education == "Higher education", 0.5, 0)
        + np.where(education == "Academic degree", 0.7, 0)
        + np.where(own_realty == "Y", 0.3, 0)
        + np.where(own_car == "Y", 0.2, 0)
        - (cnt_children * 0.1)
        + rng.normal(0, 0.5, size=n)
    )
    approved = (score > np.median(score)).astype(int)

    df = pd.DataFrame({
        "CODE_GENDER": gender,
        "FLAG_OWN_CAR": own_car,
        "FLAG_OWN_REALTY": own_realty,
        "CNT_CHILDREN": cnt_children,
        "AMT_INCOME_TOTAL": income.round(2),
        "NAME_INCOME_TYPE": income_type,
        "NAME_EDUCATION_TYPE": education,
        "NAME_FAMILY_STATUS": family_status,
        "NAME_HOUSING_TYPE": housing,
        "AGE_YEARS": age,
        "YEARS_EMPLOYED": years_employed,
        "OCCUPATION_TYPE": occupation,
        "CNT_FAM_MEMBERS": cnt_fam,
        TARGET: approved,
    })

    # Inject some missing values in OCCUPATION_TYPE for realism
    mask = rng.choice([True, False], size=n, p=[0.1, 0.9])
    df.loc[mask, "OCCUPATION_TYPE"] = np.nan
    return df


def load_dataset() -> pd.DataFrame:
    if os.path.exists(DATA_PATH):
        print(f"[INFO] Loading dataset from {DATA_PATH}")
        df = pd.read_csv(DATA_PATH)
    else:
        print("[INFO] No dataset found. Generating synthetic dataset...")
        df = generate_synthetic_dataset()
        df.to_csv(DATA_PATH, index=False)
        print(f"[INFO] Synthetic dataset saved to {DATA_PATH}")
    return df


# ----------------------------------------------------------------------------
# 2. EDA
# ----------------------------------------------------------------------------
def run_eda(df: pd.DataFrame) -> None:
    print("\n[EDA] Dataset shape:", df.shape)
    print("[EDA] Missing values:\n", df.isnull().sum())
    print("[EDA] Target distribution:\n", df[TARGET].value_counts())

    sns.set_style("whitegrid")

    # Count plot: target
    plt.figure(figsize=(6, 4))
    sns.countplot(x=TARGET, data=df, palette="Set2")
    plt.title("Credit Card Approval Distribution")
    plt.xticks([0, 1], ["Rejected", "Approved"])
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "target_distribution.png"))
    plt.close()

    # Count plot: gender vs approval
    plt.figure(figsize=(6, 4))
    sns.countplot(x="CODE_GENDER", hue=TARGET, data=df, palette="Set1")
    plt.title("Approval by Gender")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "gender_vs_approval.png"))
    plt.close()

    # Distribution: income
    plt.figure(figsize=(7, 4))
    sns.histplot(df["AMT_INCOME_TOTAL"], kde=True, bins=40, color="steelblue")
    plt.title("Annual Income Distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "income_distribution.png"))
    plt.close()

    # Distribution: age
    plt.figure(figsize=(7, 4))
    sns.histplot(df["AGE_YEARS"], kde=True, bins=30, color="darkorange")
    plt.title("Applicant Age Distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "age_distribution.png"))
    plt.close()

    # Education vs approval
    plt.figure(figsize=(9, 4))
    sns.countplot(y="NAME_EDUCATION_TYPE", hue=TARGET, data=df, palette="viridis")
    plt.title("Approval by Education Level")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "education_vs_approval.png"))
    plt.close()

    print(f"[EDA] Plots saved to {PLOTS_DIR}")


# ----------------------------------------------------------------------------
# 3. Preprocessing
# ----------------------------------------------------------------------------
def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline([("scaler", StandardScaler())])
    categorical_pipeline = Pipeline(
        [("ohe", OneHotEncoder(handle_unknown="ignore"))]
    )
    return ColumnTransformer(
        [
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates().copy()
    df["OCCUPATION_TYPE"] = df["OCCUPATION_TYPE"].fillna("Unknown")
    for col in NUMERIC_FEATURES:
        df[col] = df[col].fillna(df[col].median())
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].fillna(df[col].mode()[0])
    return df


# ----------------------------------------------------------------------------
# 4. Train & evaluate
# ----------------------------------------------------------------------------
def train_and_evaluate(df: pd.DataFrame):
    df = clean(df)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor()

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.1,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        ),
    }

    best_name, best_pipe, best_acc = None, None, -1.0
    for name, model in models.items():
        pipe = Pipeline([("prep", preprocessor), ("clf", model)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        acc = accuracy_score(y_test, preds)
        print(f"\n=== {name} ===")
        print(f"Accuracy: {acc:.4f}")
        print("Confusion Matrix:\n", confusion_matrix(y_test, preds))
        print("Classification Report:\n", classification_report(y_test, preds))
        if acc > best_acc:
            best_acc = acc
            best_name = name
            best_pipe = pipe

    print(f"\n[RESULT] Best model: {best_name}  (accuracy={best_acc:.4f})")

    model_path = os.path.join(MODEL_DIR, "best_model.pkl")
    joblib.dump(
        {"model": best_pipe, "name": best_name, "accuracy": best_acc},
        model_path,
    )
    print(f"[INFO] Saved best model to {model_path}")


def main():
    df = load_dataset()
    run_eda(df)
    train_and_evaluate(df)


if __name__ == "__main__":
    main()
