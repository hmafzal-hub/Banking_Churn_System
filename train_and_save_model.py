# train_and_save_model.py
# ----------------------------------------
# This script:
# 1. Loads your churn dataset (replace path if needed)
# 2. Preprocesses (encoding + scaling)
# 3. Trains a RandomForest model
# 4. Saves model.pkl, scaler.pkl, and feature_columns.json
# ----------------------------------------

import pandas as pd
import numpy as np
import joblib
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier

# 1️⃣ Load your dataset
# Replace with your actual CSV file name
df = pd.read_csv('churn.csv')

# 2️⃣ Prepare features and target
X = df.drop(['Exited', 'RowNumber', 'CustomerId', 'Surname'], axis=1)
y = df['Exited']

# 3️⃣ Encode categorical columns
categorical_features = ['Geography', 'Gender']

ct = ColumnTransformer(
    transformers=[
        ('encoder', OneHotEncoder(drop='first'), ['Geography']),
        ('label', LabelEncoder(), ['Gender'])
    ],
    remainder='passthrough'
)

# Handle label encoding separately (LabelEncoder can't go in ColumnTransformer easily)
X['Gender'] = LabelEncoder().fit_transform(X['Gender'])
X = pd.get_dummies(X, columns=['Geography'], drop_first=True)

# 4️⃣ Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 5️⃣ Scale numeric features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 6️⃣ Train the tuned Random Forest
rf = RandomForestClassifier(
    n_estimators=497,
    max_depth=5,
    min_samples_split=10,
    min_samples_leaf=3,
    class_weight='balanced',
    random_state=42
)
rf.fit(X_train_scaled, y_train)

# 7️⃣ Save everything for Streamlit app
joblib.dump(rf, 'model.pkl')
joblib.dump(scaler, 'scaler.pkl')

feature_columns = list(X.columns)
with open('feature_columns.json', 'w') as f:
    json.dump(feature_columns, f)

print("✅ Model, scaler, and feature column files saved successfully!")

# 8️⃣ Quick test to confirm model works
sample_pred = rf.predict(X_test_scaled[:5])
print("Test predictions:", sample_pred)
print("🎉 Ready for Streamlit!")
