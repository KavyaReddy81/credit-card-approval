# Credit Card Approval Prediction System

An end-to-end Machine Learning + Flask web app that predicts whether a credit
card application will be **Approved** or **Rejected** based on the applicant's
demographic, employment and financial profile.

## Tech Stack
- **Python 3.9+**
- **Pandas / NumPy** – data handling
- **Matplotlib / Seaborn** – EDA & visualization
- **Scikit-learn / XGBoost** – ML models (Logistic Regression, Decision Tree, Random Forest, XGBoost)
- **Flask** – web application
- **Joblib** – model serialization

## Project Structure
```
credit-card-approval/
├── app.py                      # Flask web application
├── train_model.py              # ML training pipeline (EDA + preprocessing + models)
├── requirements.txt
├── README.md
├── data/
│   └── credit_card.csv         # Auto-generated synthetic dataset (or place real one here)
├── model/
│   ├── best_model.pkl          # Saved best model (created by train_model.py)
│   └── preprocessor.pkl        # Saved preprocessing pipeline
├── static/
│   ├── style.css
│   └── plots/                  # EDA plots generated during training
└── templates/
    ├── base.html
    ├── index.html              # Home page
    ├── predict.html            # Prediction form
    └── result.html             # Prediction result
```

## Setup

```bash
cd credit-card-approval
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Run

### 1. Train the models (also runs EDA & saves plots)
```bash
python train_model.py
```
This will:
- Load / generate the dataset in `data/credit_card.csv`
- Perform EDA and save count/distribution plots in `static/plots/`
- Preprocess data (missing values, duplicates, encoding)
- Train **Logistic Regression, Decision Tree, Random Forest, XGBoost**
- Print accuracy, confusion matrix, classification report for each
- Save the best model to `model/best_model.pkl`

### 2. Launch the Flask app
```bash
python app.py
```
Open http://127.0.0.1:5000

## Dataset
If you have the original Kaggle *Credit Card Approval* dataset (e.g.
`application_record.csv` + `credit_record.csv`), place a merged CSV at
`data/credit_card.csv` with a target column named `Approved` (0/1). Otherwise,
`train_model.py` will auto-generate a realistic synthetic dataset so the full
pipeline works out-of-the-box.

## Features Used
- Gender
- Own Car / Own Property
- Number of Children
- Annual Income
- Income Type (Working, Commercial associate, Pensioner, State servant, Student)
- Education Level
- Family Status
- Housing Type
- Age (years)
- Employment Duration (years)
- Occupation Type
- Family Members

## IBM Cloud Deployment (optional)
1. Create a Python Web App on IBM Cloud Foundry / Code Engine.
2. Push this folder – IBM Cloud picks up `requirements.txt` automatically.
3. Add a `Procfile` with: `web: python app.py` (or use gunicorn).
