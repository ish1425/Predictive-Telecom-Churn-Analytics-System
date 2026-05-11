# Predictive Telecom Churn Analytics System

A comprehensive machine learning project to analyze, visualize, and predict customer churn in the telecom sector. This project includes exploratory data analysis (EDA), model training (with feature engineering and balancing), and an interactive AI-powered dashboard for churn prediction.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Data Description](#data-description)
- [Exploratory Data Analysis (EDA)](#exploratory-data-analysis-eda)
- [Model Training & Evaluation](#model-training--evaluation)
- [Interactive Dashboard](#interactive-dashboard)
- [How to Run](#how-to-run)
- [Requirements](#requirements)
- [License](#license)

---

## Project Overview

This project aims to help telecom companies identify customers at risk of churning using machine learning. It provides:
- In-depth EDA to understand churn drivers
- Multiple ML models (Decision Tree, Random Forest, XGBoost)
- Feature importance analysis (SHAP)
- A Gradio-powered dashboard for real-time churn prediction

---

## Features

- **EDA Notebook:** Visualizes churn patterns, customer demographics, and service usage.
- **Model Notebook:** Trains and evaluates models, handles class imbalance, and explains predictions.
- **Training Script:** Rebuilds the production model as a single preprocessing + XGBoost pipeline.
- **Interactive App:** User-friendly dashboard for predicting churn risk and getting actionable recommendations.

---

## Project Structure

```
.
├── app.py                        # Gradio dashboard for churn prediction
├── Telecom_Churn_EDA.ipynb       # Exploratory Data Analysis notebook
├── Telecom_Churn_Model.ipynb     # Model training, evaluation, and export
├── train_model.py                # Reproducible production training script
├── churn_model.pkl               # Trained XGBoost model (used by app.py)
├── WA_Fn-UseC_-Telco-Customer-Churn.csv  # Raw dataset
├── tel_churn.csv                 # Processed/encoded dataset for modeling
├── LICENSE                       # MIT License
```

---

## Data Description

- **WA_Fn-UseC_-Telco-Customer-Churn.csv:** Raw customer data with features like tenure, contract type, payment method, charges, and churn label.
- **tel_churn.csv:** Preprocessed and encoded data used for model training.

Key columns:
- `SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges`
- Categorical features: `Contract`, `PaymentMethod`, `InternetService`, etc.
- Target: `Churn` (Yes/No or 1/0)

---

## Exploratory Data Analysis (EDA)

See `Telecom_Churn_EDA.ipynb` for:
- Distribution of churn vs. non-churn customers
- Correlation between features and churn
- Visualizations for tenure, charges, contract types, and more

---

## Model Training & Evaluation

See `Telecom_Churn_Model.ipynb` for:
- Data preprocessing and feature engineering
- Handling class imbalance with XGBoost class weighting
- Training Decision Tree, Random Forest, and XGBoost models
- Model evaluation (accuracy, classification report, confusion matrix, ROC curve)
- Feature importance using SHAP
- Exporting the production preprocessing + model pipeline as `churn_model.pkl`

XGBoost was selected for the final production model because it gave the strongest overall results during model comparison. The final pipeline is built in `train_model.py`, where raw customer records are cleaned, numeric features are scaled, categorical features are one-hot encoded, class imbalance is handled through XGBoost class weighting, and the trained pipeline is saved as `churn_model.pkl`.

---

## Interactive Dashboard

The dashboard (`app.py`) allows users to:
- Input customer details (tenure, charges, contract, payment, etc.)
- Get churn probability, risk level, and profile-based retention recommendations
- Visualize churn probability distribution
- Try preset customer scenarios

### Dashboard Screenshots

**High Risk Prediction**

![High risk churn prediction](assets/dashboard-high-risk.png)

**Medium Risk Prediction**

![Medium risk churn prediction](assets/dashboard-medium-risk.png)

**Low Risk Prediction**

![Low risk churn prediction](assets/dashboard-low-risk.png)

---

## How to Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   Or manually install:
   ```
   gradio joblib numpy matplotlib pandas scikit-learn xgboost shap
   ```

2. **Run the dashboard:**
   ```bash
   python app.py
   ```
   The app will launch at `http://127.0.0.1:7860`.

3. **Retrain the model:**
   ```bash
   python train_model.py
   ```

4. **Explore notebooks:**
   - Open `Telecom_Churn_EDA.ipynb` and `Telecom_Churn_Model.ipynb` in Jupyter or VS Code for analysis and model details.

---

## Requirements

- Python 3.8+
- gradio
- joblib
- numpy
- pandas
- matplotlib
- scikit-learn
- xgboost
- shap

---

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---
