import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# 1. Dataset Initialization
data = {
    "Brand": ["Toyota", "Honda", "Suzuki", "Toyota", "Hyundai", "KIA", "Toyota", "Toyota", "Honda", "Suzuki"],
    "Model": ["Corolla", "Civic", "Alto", "Aqua", "Tucson", "Sportage", "Prius", "Fortuner", "City", "Cultus"],
    "Engine_cc": [1800, 1500, 660, 1500, 2000, 2000, 1800, 2800, 1200, 1000],
    "Color": ["Black", "White", "Silver", "Blue", "Grey", "Black", "Red", "White", "Grey", "White"],
    "Fuel_type": ["Petrol", "Diesel", "Petrol", "Hybrid", "Petrol", "Petrol", "Hybrid", "Diesel", "Petrol", "Petrol"],
    "Price": [7500000, 8200000, 2950000, 4800000, 9800000, 9200000, 6500000, 18500000, 4700000, 3800000],
}

df = pd.DataFrame(data)

X = df.drop("Price", axis=1)
Y = df["Price"]

categorical_features = ["Brand", "Model", "Color", "Fuel_type"]
numeric_features = ["Engine_cc"]

# Preprocessor for handling string inputs dynamically
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("num", "passthrough", numeric_features)
    ]
)

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

# Evaluate Models
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    "XGBoost": XGBRegressor(n_estimators=100, learning_rate=0.05, random_state=42)
}

print("--- Model Evaluation ---")
for name, model in models.items():
    pipe = Pipeline(steps=[("preprocessor", preprocessor), ("regressor", model)])
    pipe.fit(X_train, Y_train)
    preds = pipe.predict(X_test)
    
    mae = mean_absolute_error(Y_test, preds)
    rmse = np.sqrt(mean_squared_error(Y_test, preds))
    r2 = r2_score(Y_test, preds)
    print(f"{name} -> MAE: {mae:,.2f} | RMSE: {rmse:,.2f} | R2: {r2:.4f}")

# Train and Save Final Best Model Pipeline
final_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(n_estimators=100, random_state=42))
])

final_pipeline.fit(X, Y)

model_filename = "car_price_model.pkl"
joblib.dump(final_pipeline, model_filename)
print(f"\nPipeline model successfully saved to '{model_filename}'")