# 💳 Banking Customer Churn Prediction

An end-to-end machine learning project to predict customer churn in a banking context — from raw data to an interactive explainable dashboard.

---

## 📘 Overview

This project uses historical customer data to predict which clients are likely to leave the bank (churn). It demonstrates the full ML pipeline:
- Data preprocessing and feature engineering
- Exploratory data analysis (EDA)
- Model building and tuning (Random Forest, Logistic Regression, Neural Networks)
- Model explainability using SHAP
- Interactive Streamlit dashboard for live churn prediction

---

## 🧩 Project Structure

```
📂 Banking Churn System
│
├── app_streamlit.py             # Streamlit dashboard for live predictions + SHAP
├── train_and_save_model.py      # Script to train, test, and save model artifacts
│
├── model.pkl                    # Trained RandomForest model
├── scaler.pkl                   # Feature scaler (StandardScaler)
├── feature_columns.json         # Ordered list of feature names used for prediction
```

---

## 🧠 Key Steps

### 1️⃣ Data Preprocessing
- Handle missing values and outliers
- Encode categorical features (Gender, Geography)
- Scale numerical data using `StandardScaler`
- Split into train/test sets (80/20)

### 2️⃣ Exploratory Data Analysis (EDA)
- Visualize feature distributions and relationships
- Identify which variables (e.g., Balance, Age, Products) correlate with churn

### 3️⃣ Model Training
Trained multiple models:
- **Random Forest Classifier** — best performer after tuning
- **Logistic Regression** — baseline model
- **Neural Networks (TensorFlow, PyTorch)** — tested for comparison

Optimized with:
- **GridSearchCV** and **Optuna** (for hyperparameter tuning)
- Focused on improving **Recall** (catching churners)

### 4️⃣ Handling Imbalanced Data
- Applied **SMOTE** (Synthetic Minority Oversampling Technique)
- Used **class_weight='balanced'** to help models pay more attention to churners

### 5️⃣ Explainable AI
- Used **SHAP** for global (feature importance) and local (per-customer) explanations
- Visualized feature impact on churn prediction in the Streamlit app

### 6️⃣ Deployment with Streamlit
A simple yet interactive dashboard that lets users:
- Adjust customer attributes with sliders and toggles
- See churn probability instantly
- Visualize SHAP-based explanations live

Run it locally:
```bash
streamlit run app_streamlit.py
```

---

## 🚀 Training the Model
To retrain the model and regenerate `model.pkl`, `scaler.pkl`, and `feature_columns.json`:
```bash
python train_and_save_model.py
```
Ensure your dataset (e.g., `Churn_Modelling.csv`) is in the same directory.

---

## 📊 Performance Summary
| Model | Accuracy | Recall (Churn) | Precision | AUC |
|--------|-----------|----------------|------------|------|
| Random Forest (Tuned) | 0.87 | **0.73** | 0.56 | 0.91 |
| Logistic Regression | 0.82 | 0.60 | 0.49 | 0.84 |
| Neural Network (TensorFlow) | 0.85 | 0.68 | 0.53 | 0.88 |
| Neural Network (PyTorch) | 0.86 | 0.70 | 0.55 | 0.89 |

✅ **Best model:** Random Forest tuned with Optuna (highest recall and interpretability)

---

## 🧾 Requirements
```
Python >= 3.9
scikit-learn
matplotlib
pandas
numpy
shap
streamlit
joblib
optuna
tensorflow
torch
imblearn
```

Install everything:
```bash
pip install -r requirements.txt
```

---

## 💡 Future Improvements
- Add real-time database integration (e.g., MySQL or Firebase)
- Deploy on cloud (AWS / Streamlit Cloud)
- Include LIME for additional explainability
- Create an API endpoint (FastAPI / Flask) for integration with other systems

---

## ✨ Author
**Muhammad Afzal**  
📧 hmafzal@gmail.com  
📍 Based on a banking churn prediction project with explainable AI and Streamlit.

---

> "Understanding why customers leave is just as important as predicting who will leave."  