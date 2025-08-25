# housing_price_prediction.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -----------------------
# 1. Load Dataset
# -----------------------
# Replace 'housing.csv' with your dataset path
data = pd.read_csv("housing.csv")

# Example assumption: target column is 'Price'
X = data.drop("Price", axis=1)
y = data["Price"]

# -----------------------
# 2. Train-Test Split
# -----------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------
# 3. Define Models
# -----------------------
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(random_state=42, n_estimators=100),
}

# -----------------------
# 4. Evaluation Function
# -----------------------
def evaluate_model(name, model, X_train, y_train, X_test, y_test):
    # Train
    model.fit(X_train, y_train)
    
    # Predict
    y_pred = model.predict(X_test)
    
    # Metrics
    mae = mean_absolute_error(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_pred, squared=False)
    r2 = r2_score(y_test, y_pred)
    
    # Cross-validation (5-fold)
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="r2")
    cv_mean = np.mean(cv_scores)
    cv_std = np.std(cv_scores)
    
    # Print Results
    print(f"--- {name} ---")
    print(f"MAE:  {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R²:   {r2:.2f}")
    print(f"CV R²: {cv_mean:.2f} ± {cv_std:.2f}")
    print()
    
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "CV Mean": cv_mean, "CV Std": cv_std}

# -----------------------
# 5. Run All Models
# -----------------------
results = {}
for name, model in models.items():
    results[name] = evaluate_model(name, model, X_train, y_train, X_test, y_test)

# -----------------------
# 6. Compare Best Model
# -----------------------
best_model = max(results, key=lambda m: results[m]["R2"])
print(f"✅ Best model: {best_model} with R² = {results[best_model]['R2']:.2f}")
