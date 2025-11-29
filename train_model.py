import pandas as pd
import joblib
from math import sqrt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

print("Loading dataset...")
df = pd.read_csv("CarPrice_Assignment.csv")

# ==============================
# BRAND SAJA (model dihapus)
# ==============================
df["CarName"] = df["CarName"].astype(str)
df["brand"] = df["CarName"].str.split(pat=" ", n=1).str[0].str.title()

# ==============================
# FITUR TERAKURAT
# ==============================
feature_cols = [
    "brand",
    "enginesize",
    "horsepower",
    "curbweight",
    "carwidth",
    "wheelbase",
    "citympg",
    "highwaympg"
]

X = df[feature_cols]
y = df["price"]

categorical_cols = ["brand"]

# ==============================
# PREPROCESSING
# ==============================
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
    ],
    remainder="passthrough"
)

# ==============================
# RANDOM FOREST (TUNED)
# ==============================
model = RandomForestRegressor(
    n_estimators=500,
    max_depth=20,
    random_state=42
)

pipeline = Pipeline([
    ("preprocess", preprocessor),
    ("model", model)
])

# ==============================
# TRAIN / TEST SPLIT
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

print("Training model...")
pipeline.fit(X_train, y_train)

# ==============================
# EVALUASI
# ==============================
y_pred = pipeline.predict(X_test)
r2 = r2_score(y_test, y_pred)
rmse = sqrt(mean_squared_error(y_test, y_pred))

print(f"R2 Score (test): {r2}")
print(f"RMSE (test): {rmse}")

# ==============================
# SAVE MODEL
# ==============================
joblib.dump(pipeline, "model_car_price.pkl")
print("Model saved to model_car_price.pkl")
