import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.feature_selection import SelectKBest, f_regression

# ── 1. DATA GENERATION ──────────────────────────────────────────────
np.random.seed(42)
N = 200

data = {
    "StudyHours":       np.round(np.random.uniform(1, 10, N), 1),
    "AttendanceRate":   np.round(np.random.uniform(65, 100, N), 1),
    "PreviousScore":    np.round(np.random.uniform(40, 90, N), 1),
    "ParentEducation":  np.random.randint(1, 5, N),
    "TutorialAccess":   np.random.randint(0, 2, N),
    "Extracurricular":  np.random.randint(0, 2, N),
    "SleepHours":       np.round(np.random.uniform(5, 9, N), 1),
    "PracticePapers":   np.random.randint(1, 11, N),
}

df = pd.DataFrame(data)

noise = np.random.normal(0, 4, N)
df["FinalScore"] = np.clip(
    df["StudyHours"]      * 2.8 +
    df["AttendanceRate"]  * 0.32 +
    df["PreviousScore"]   * 0.23 +
    df["ParentEducation"] * 1.5 +
    df["TutorialAccess"]  * 3.2 +
    df["Extracurricular"] * 1.8 +
    df["SleepHours"]      * 1.1 +
    df["PracticePapers"]  * 2.1 -
    15 + noise,
    0, 100
).round(1)

# ── 2. DATASET OVERVIEW ──────────────────────────────────────────────
print("=" * 55)
print("       STUDENT PERFORMANCE PREDICTION")
print("=" * 55)
print("\n--- Dataset Overview ---")
print(df.head(10).to_string(index=False))
print(f"\nShape: {df.shape[0]} rows × {df.shape[1]} columns")
print("\n--- Descriptive Statistics ---")
print(df.describe().round(2).to_string())

# ── 3. DATA PREPROCESSING ────────────────────────────────────────────
print("\n--- Data Preprocessing ---")
print(f"Missing values: {df.isnull().sum().sum()}")
print(f"Duplicate rows: {df.duplicated().sum()}")
print("No missing values or duplicates found — dataset is clean.")

feature_cols = [
    "StudyHours", "AttendanceRate", "PreviousScore",
    "ParentEducation", "TutorialAccess", "Extracurricular",
    "SleepHours", "PracticePapers"
]
X = df[feature_cols]
y = df["FinalScore"]

# ── 4. FEATURE SELECTION ─────────────────────────────────────────────
print("\n--- Feature Selection (SelectKBest with f_regression) ---")
selector = SelectKBest(score_func=f_regression, k="all")
selector.fit(X, y)
feature_scores = pd.DataFrame({
    "Feature": feature_cols,
    "F-Score": selector.scores_.round(2),
    "P-Value": selector.pvalues_.round(4)
}).sort_values("F-Score", ascending=False).reset_index(drop=True)
print(feature_scores.to_string(index=False))

# ── 5. TRAIN / TEST SPLIT ────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\n--- Train/Test Split ---")
print(f"Training samples : {len(X_train)}")
print(f"Testing  samples : {len(X_test)}")

# ── 6. SCALING ───────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ── 7. MODEL TRAINING ────────────────────────────────────────────────
print("\n--- Model Training: Linear Regression ---")
model = LinearRegression()
model.fit(X_train_scaled, y_train)
print("Model trained successfully.")

# ── 8. EVALUATION ────────────────────────────────────────────────────
y_pred = model.predict(X_test_scaled)
y_pred = np.clip(y_pred, 0, 100)

r2   = r2_score(y_test, y_pred)
mse  = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae  = mean_absolute_error(y_test, y_pred)

print("\n--- Model Evaluation ---")
print(f"  R² Score : {r2:.4f}  ({r2*100:.1f}% variance explained)")
print(f"  MSE      : {mse:.4f}")
print(f"  RMSE     : {rmse:.4f}")
print(f"  MAE      : {mae:.4f}")

coef_df = pd.DataFrame({
    "Feature":     feature_cols,
    "Coefficient": model.coef_.round(4)
}).sort_values("Coefficient", key=abs, ascending=False).reset_index(drop=True)
print("\n--- Regression Coefficients (standardized) ---")
print(coef_df.to_string(index=False))

# ── 9. GRADE ASSIGNMENT ──────────────────────────────────────────────
def assign_grade(score):
    if score >= 90: return "A+"
    if score >= 80: return "A"
    if score >= 70: return "B"
    if score >= 60: return "C"
    if score >= 50: return "D"
    return "F"

df["Grade"] = df["FinalScore"].apply(assign_grade)
grade_counts = df["Grade"].value_counts().reindex(["A+","A","B","C","D","F"], fill_value=0)

corr = df[feature_cols + ["FinalScore"]].corr()["FinalScore"].drop("FinalScore").sort_values(ascending=False)

