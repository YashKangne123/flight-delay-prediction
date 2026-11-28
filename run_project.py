import os
import json
import shutil
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, classification_report
)

# -------------------------------------------------------------
# Setup Paths
# -------------------------------------------------------------
base_dir = os.path.join(os.getcwd(), "Flight_Delay_Prediction")
data_path = os.path.join(base_dir, "data", "flight_delays_raw.csv")
plots_dir = os.path.join(base_dir, "plots")
os.makedirs(plots_dir, exist_ok=True)

print("1. Loading raw dataset...")
df_raw = pd.read_csv(data_path)
print(f"Loaded: {df_raw.shape[0]} rows, {df_raw.shape[1]} columns")

# Set consistent plotting aesthetic (clean, academic)
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({'font.sans-serif': 'Arial', 'font.family': 'sans-serif'})

# -------------------------------------------------------------
# Step 4: EDA Plots (Before Cleaning & Relationships)
# -------------------------------------------------------------
print("2. Generating EDA Plots...")

# Plot 1: Target Distribution
plt.figure(figsize=(7, 5))
delay_counts = df_raw['is_delayed'].value_counts()
labels = ['On-Time (< 15 min)', 'Delayed (>= 15 min)']
colors = ['#4CAF50', '#FF5722']
bars = plt.bar(labels, delay_counts.values, color=colors, width=0.5)
plt.title("Target Variable Distribution (is_delayed)", fontsize=14, fontweight='bold', pad=15)
plt.ylabel("Number of Flights", fontsize=12)
for bar in bars:
    yval = bar.get_height()
    pct = (yval / len(df_raw)) * 100
    plt.text(bar.get_x() + bar.get_width()/2.0, yval + 1000, f'{yval:,} ({pct:.1f}%)', ha='center', va='bottom', fontsize=11, fontweight='bold')
plt.ylim(0, max(delay_counts.values) * 1.15)
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "01_target_distribution.png"), dpi=200)
plt.close()

# Plot 2: Hourly Delay Rate
plt.figure(figsize=(10, 5))
hourly_stats = df_raw.groupby('hour')['is_delayed'].mean() * 100
sns.barplot(x=hourly_stats.index.astype(int), y=hourly_stats.values, color='#1E88E5')
plt.title("Flight Delay Probability by Scheduled Departure Hour", fontsize=14, fontweight='bold', pad=15)
plt.xlabel("Hour of Day (24-Hour Format)", fontsize=12)
plt.ylabel("Percentage of Flights Delayed (%)", fontsize=12)
plt.axhline(hourly_stats.mean(), color='red', linestyle='--', label=f'Average Delay Rate ({hourly_stats.mean():.1f}%)')
plt.legend(frameon=True)
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "02_delays_by_hour.png"), dpi=200)
plt.close()

# Plot 3: Weather Telemetry vs Delay Rate (Wind Speed & Visibility)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Group wind speed into bins
df_raw['wind_bin'] = pd.cut(df_raw['wind_speed'], bins=[0, 10, 20, 30, 40, 350], labels=['0-10 mph', '10-20 mph', '20-30 mph', '30-40 mph', '40+ mph'])
wind_delay = df_raw.groupby('wind_bin', observed=False)['is_delayed'].mean() * 100
sns.barplot(x=wind_delay.index, y=wind_delay.values, ax=axes[0], color='#FF7043')
axes[0].set_title("Delay Rate vs Wind Speed Category", fontsize=13, fontweight='bold')
axes[0].set_ylabel("Delay Rate (%)", fontsize=11)
axes[0].set_xlabel("Surface Wind Speed", fontsize=11)

# Group visibility into bins
df_raw['visib_bin'] = pd.cut(df_raw['visib'], bins=[-1, 2, 5, 8, 11], labels=['< 2 mi (Poor)', '2-5 mi (Low)', '5-8 mi (Moderate)', '8-10 mi (Clear)'])
visib_delay = df_raw.groupby('visib_bin', observed=False)['is_delayed'].mean() * 100
sns.barplot(x=visib_delay.index, y=visib_delay.values, ax=axes[1], color='#42A5F5')
axes[1].set_title("Delay Rate vs Runway Visibility Category", fontsize=13, fontweight='bold')
axes[1].set_ylabel("Delay Rate (%)", fontsize=11)
axes[1].set_xlabel("Visibility Range", fontsize=11)

plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "03_weather_vs_delay.png"), dpi=200)
plt.close()

# -------------------------------------------------------------
# Step 5: Data Cleaning
# -------------------------------------------------------------
print("3. Performing Data Cleaning (Duplicates, Missing Values, Outliers)...")
df_clean = df_raw.drop(columns=['wind_bin', 'visib_bin'], errors='ignore').copy()

# A. Handle Duplicates
initial_rows = len(df_clean)
num_dups = df_clean.duplicated().sum()
df_clean = df_clean.drop_duplicates().reset_index(drop=True)
print(f"Removed {num_dups} duplicate records. Rows remaining: {len(df_clean)}")

# B. Handle Outliers in Distance and Wind Speed
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
sns.boxplot(y=df_clean['distance'], color='#90CAF9')
plt.title("Distance with Injected Anomalies", fontweight='bold')

plt.subplot(1, 2, 2)
# Treat distance: valid domestic distance is between 50 and 6,000 miles
df_clean = df_clean[(df_clean['distance'] >= 50) & (df_clean['distance'] <= 6000)]
sns.boxplot(y=df_clean['distance'], color='#A5D6A7')
plt.title("Distance Cleaned (50 - 6,000 mi)", fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "04_outlier_treatment_distance.png"), dpi=200)
plt.close()

# Treat extreme wind speed sensor spikes (> 60 mph)
df_clean.loc[df_clean['wind_speed'] > 60, 'wind_speed'] = df_clean['wind_speed'].median()

# C. Handle Missing Values
weather_num_cols = ['temp', 'dewp', 'humid', 'wind_speed', 'wind_gust', 'precip', 'pressure', 'visib']
for c in weather_num_cols:
    df_clean[c] = df_clean[c].fillna(df_clean[c].median())

df_clean['air_time'] = df_clean['air_time'].fillna(df_clean['air_time'].median())
df_clean['dep_time'] = df_clean['dep_time'].fillna(df_clean['dep_time'].median())
df_clean['tailnum'] = df_clean['tailnum'].fillna('Unknown')
print("Missing values after imputation:\n", df_clean[['temp', 'wind_speed', 'distance', 'tailnum']].isna().sum())

# Plot 5: Correlation Heatmap
plt.figure(figsize=(10, 8))
numeric_cols = ['dep_delay', 'distance', 'air_time', 'temp', 'humid', 'wind_speed', 'precip', 'pressure', 'visib', 'is_delayed']
corr = df_clean[numeric_cols].corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='Blues', cbar=True, square=True)
plt.title("Correlation Matrix of Numeric & Meteorological Features", fontsize=14, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "05_correlation_heatmap.png"), dpi=200)
plt.close()

# -------------------------------------------------------------
# Step 6: Feature Engineering
# -------------------------------------------------------------
print("4. Feature Engineering...")
# 1. Temporal engineered features:
# Flight delays peak in late afternoon / evening due to network cascading effect
df_clean['is_evening'] = ((df_clean['hour'] >= 16) & (df_clean['hour'] <= 21)).astype(int)
df_clean['is_weekend'] = df_clean['day_of_week'].isin(['Saturday', 'Sunday']).astype(int)

# 2. Meteorological severity index:
# A flight faces "Severe Weather" if visibility is low, wind is high, or it is precipitating
df_clean['severe_weather_flag'] = (
    (df_clean['visib'] < 4) | (df_clean['wind_speed'] > 22) | (df_clean['precip'] > 0.05)
).astype(int)

# Select intuitive, presentation-friendly features
selected_features = [
    'hour', 'month', 'distance', 'is_evening', 'is_weekend',
    'temp', 'humid', 'wind_speed', 'precip', 'visib', 'severe_weather_flag',
    'origin', 'carrier'
]

X_df = df_clean[selected_features].copy()
y = df_clean['is_delayed'].values

# Encode categorical variables (origin and carrier) using one-hot encoding
X_encoded = pd.get_dummies(X_df, columns=['origin', 'carrier'], drop_first=True)
feature_names = list(X_encoded.columns)
print(f"Engineered features ready: {X_encoded.shape[1]} total input variables")

# -------------------------------------------------------------
# Step 7: Train-Test Split & Scaling
# -------------------------------------------------------------
print("5. Train-Test Split (80:20 Stratified)...")
# For fast live execution and reproducibility, use 50k rows
X_sample, _, y_sample, _ = train_test_split(X_encoded, y, train_size=50000, stratify=y, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X_sample, y_sample, test_size=0.20, stratify=y_sample, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Training set: {X_train.shape[0]} samples | Testing set: {X_test.shape[0]} samples")

# -------------------------------------------------------------
# Step 8, 9 & 10: Model Training, Evaluation & Comparison
# -------------------------------------------------------------
print("6. Training & Evaluating Models...")

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=7, min_samples_split=20, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
}

results = []
trained_models = {}
y_preds = {}
y_probas = {}

for name, clf in models.items():
    print(f"   Training {name}...")
    if name == "Logistic Regression":
        clf.fit(X_train_scaled, y_train)
        pred = clf.predict(X_test_scaled)
        proba = clf.predict_proba(X_test_scaled)[:, 1]
    else:
        clf.fit(X_train, y_train)
        pred = clf.predict(X_test)
        proba = clf.predict_proba(X_test)[:, 1]
        
    trained_models[name] = clf
    y_preds[name] = pred
    y_probas[name] = proba
    
    acc = accuracy_score(y_test, pred)
    prec = precision_score(y_test, pred, zero_division=0)
    rec = recall_score(y_test, pred, zero_division=0)
    f1 = f1_score(y_test, pred, zero_division=0)
    auc = roc_auc_score(y_test, proba)
    
    results.append({
        "Model": name,
        "Accuracy (%)": round(acc * 100, 2),
        "Precision": round(prec, 3),
        "Recall": round(rec, 3),
        "F1-Score": round(f1, 3),
        "ROC-AUC": round(auc, 3)
    })

results_df = pd.DataFrame(results)
print("\n--- Model Comparison Table ---")
print(results_df.to_string(index=False))

# Plot 6: Confusion Matrices (3-panel)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for i, (name, pred) in enumerate(y_preds.items()):
    cm = confusion_matrix(y_test, pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i], cbar=False,
                annot_kws={'size': 13, 'fontweight': 'bold'},
                xticklabels=['On-Time', 'Delayed'], yticklabels=['On-Time', 'Delayed'])
    axes[i].set_title(f"{name}\nConfusion Matrix", fontsize=12, fontweight='bold')
    axes[i].set_xlabel("Predicted Label", fontsize=11)
    axes[i].set_ylabel("Actual Label", fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "06_confusion_matrices.png"), dpi=200)
plt.close()

# Plot 7: ROC Curves Comparison
plt.figure(figsize=(8, 6))
for name, proba in y_probas.items():
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc_val = roc_auc_score(y_test, proba)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.3f})", linewidth=2)
plt.plot([0, 1], [0, 1], 'k--', label="Random Guess (AUC = 0.500)")
plt.title("Receiver Operating Characteristic (ROC) Curves", fontsize=14, fontweight='bold', pad=15)
plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=12)
plt.ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=12)
plt.legend(frameon=True, loc="lower right", fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "07_roc_curves.png"), dpi=200)
plt.close()

# -------------------------------------------------------------
# Step 11: Hyperparameter Tuning (GridSearchCV)
# -------------------------------------------------------------
print("7. Hyperparameter Tuning for Decision Tree...")
param_grid = {
    'max_depth': [5, 8, 12],
    'min_samples_split': [10, 30],
    'min_samples_leaf': [5, 15]
}

dt_grid = GridSearchCV(DecisionTreeClassifier(random_state=42), param_grid, cv=3, scoring='roc_auc', n_jobs=-1)
dt_grid.fit(X_train, y_train)

best_dt = dt_grid.best_estimator_
tuned_proba = best_dt.predict_proba(X_test)[:, 1]
tuned_pred = best_dt.predict(X_test)
tuned_auc = roc_auc_score(y_test, tuned_proba)
print(f"Best Parameters: {dt_grid.best_params_}")
print(f"Tuned Decision Tree ROC-AUC: {tuned_auc:.3f}")

# -------------------------------------------------------------
# Step 12: Feature Importance Bar Chart
# -------------------------------------------------------------
print("8. Extracting Feature Importance from Random Forest...")
rf_model = trained_models["Random Forest"]
importances = rf_model.feature_importances_
feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=False).head(10)

plt.figure(figsize=(10, 6))
sns.barplot(x=feat_imp.values, y=feat_imp.index, color='#2E7D32')
plt.title("Top 10 Feature Importances (Random Forest)", fontsize=14, fontweight='bold', pad=15)
plt.xlabel("Relative Importance Score", fontsize=12)
plt.ylabel("Feature Name", fontsize=12)
for i, v in enumerate(feat_imp.values):
    plt.text(v + 0.003, i, f"{v:.3f}", va='center', fontsize=10, fontweight='bold')
plt.xlim(0, max(feat_imp.values) * 1.15)
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "08_feature_importance.png"), dpi=200)
plt.close()

# Save performance comparison table to CSV
results_df.to_csv(os.path.join(base_dir, "model_comparison_results.csv"), index=False)
print("All plots and metrics generated successfully!")
