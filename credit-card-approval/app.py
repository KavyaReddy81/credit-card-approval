"""
Flask web application for Credit Card Approval Prediction.

Run:
    python app.py
Then open http://127.0.0.1:5000
"""

import os
import joblib
import pandas as pd
from flask import Flask, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "best_model.pkl")

app = Flask(__name__)

# Lazy-load the trained pipeline
_model_bundle = None


def get_model():
    global _model_bundle
    if _model_bundle is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                "Trained model not found. Run `python train_model.py` first."
            )
        _model_bundle = joblib.load(MODEL_PATH)
    return _model_bundle


# ---- Choices used to render the form ----
INCOME_TYPES = ["Working", "Commercial associate", "Pensioner", "State servant", "Student"]
EDUCATION_TYPES = [
    "Secondary / secondary special",
    "Higher education",
    "Incomplete higher",
    "Lower secondary",
    "Academic degree",
]
FAMILY_STATUSES = [
    "Married",
    "Single / not married",
    "Civil marriage",
    "Separated",
    "Widow",
]
HOUSING_TYPES = [
    "House / apartment",
    "With parents",
    "Municipal apartment",
    "Rented apartment",
    "Office apartment",
    "Co-op apartment",
]
OCCUPATION_TYPES = [
    "Laborers", "Core staff", "Sales staff", "Managers", "Drivers",
    "High skill tech staff", "Accountants", "Medicine staff",
    "Cooking staff", "Security staff", "Cleaning staff",
    "Private service staff", "Low-skill Laborers", "Waiters/barmen staff",
    "Secretaries", "Realty agents", "HR staff", "IT staff", "Unknown",
]

FORM_CHOICES = {
    "income_types": INCOME_TYPES,
    "education_types": EDUCATION_TYPES,
    "family_statuses": FAMILY_STATUSES,
    "housing_types": HOUSING_TYPES,
    "occupation_types": OCCUPATION_TYPES,
}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return render_template("predict.html", **FORM_CHOICES)

    try:
        payload = {
            "CODE_GENDER": request.form["gender"],
            "FLAG_OWN_CAR": request.form["own_car"],
            "FLAG_OWN_REALTY": request.form["own_realty"],
            "CNT_CHILDREN": int(request.form["children"]),
            "AMT_INCOME_TOTAL": float(request.form["income"]),
            "NAME_INCOME_TYPE": request.form["income_type"],
            "NAME_EDUCATION_TYPE": request.form["education"],
            "NAME_FAMILY_STATUS": request.form["family_status"],
            "NAME_HOUSING_TYPE": request.form["housing"],
            "AGE_YEARS": int(request.form["age"]),
            "YEARS_EMPLOYED": float(request.form["years_employed"]),
            "OCCUPATION_TYPE": request.form["occupation"],
            "CNT_FAM_MEMBERS": int(request.form["family_members"]),
        }
    except (KeyError, ValueError) as e:
        return render_template(
            "result.html",
            error=f"Invalid input: {e}",
            prediction=None,
        )

    X = pd.DataFrame([payload])
    bundle = get_model()
    model = bundle["model"]
    pred = int(model.predict(X)[0])
    proba = None
    if hasattr(model, "predict_proba"):
        proba = float(model.predict_proba(X)[0][1])

    return render_template(
        "result.html",
        prediction=pred,
        probability=proba,
        model_name=bundle.get("name"),
        model_accuracy=bundle.get("accuracy"),
        inputs=payload,
        error=None,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
