# 1. Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

# 2. Load and Explore Data
df = pd.read_csv("Assessment 2 - MMM Weekly.csv") 
print(df.head())
print(df.info())

# Quick check for missing/zero values
print("Missing values:\n", df.isna().sum())
print("Zero counts:\n", (df==0).sum())


# 3. Basic Cleaning & Feature Prep
# Replace zero spends with a small positive value
for col in ['facebook_spend', 'tiktok_spend', 'instagram_spend', 'snapchat_spend', 'google_spend']:
    df[col] = df[col].replace(0, 1e-3)

# Add time index (week number)
df['WeekIndex'] = np.arange(len(df))

# Standardize features for regression
scaler = StandardScaler()
features_all = [
    'facebook_spend', 'tiktok_spend', 'instagram_spend', 'snapchat_spend',
    'google_spend', 'emails_send', 'sms_send', 
    'average_price', 'social_followers', 'promotions'
]

df_scaled = df.copy()
df_scaled[features_all] = scaler.fit_transform(df[features_all])


# 4. Causal Framing: Mediation
# Stage 1: Predict Google spend from Social channels
X_social = df_scaled[['facebook_spend', 'tiktok_spend', 'instagram_spend', 'snapchat_spend']]
y_google = df_scaled['google_spend']

stage1 = LinearRegression().fit(X_social, y_google)
df_scaled['Google_pred'] = stage1.predict(X_social)

print("Stage 1 Coefficients (Social -> Google):")
for feature, coef in zip(X_social.columns, stage1.coef_):
    print(f"{feature}: {coef:.3f} (effect size on Google spend)")

# Stage 1 Coefficient Bar Plot
plt.figure(figsize=(8,5))
sns.barplot(x=X_social.columns, y=stage1.coef_)
plt.title("Stage 1: Social Channel Effects on Google Spend")
plt.ylabel("Coefficient")
plt.show()


# 5. Stage 2: Predict Revenue using Google + other drivers
features_stage2 = ['Google_pred', 'emails_send', 'sms_send', 'average_price', 'social_followers', 'promotions']
X_rev = df_scaled[features_stage2]
y_rev = df_scaled['revenue']

# Ridge/Lasso with deterministic results
ridge = RidgeCV(alphas=np.logspace(-3, 3, 10), cv=5).fit(X_rev, y_rev)
lasso = LassoCV(alphas=np.logspace(-3, 3, 10), cv=5, max_iter=10000, random_state=42).fit(X_rev, y_rev)

print("Ridge coefficients:")
for f, c in zip(features_stage2, ridge.coef_):
    print(f"{f}: {c:.3f}")

print("Lasso coefficients:")
for f, c in zip(features_stage2, lasso.coef_):
    print(f"{f}: {c:.3f}")

# Stage 2 Coefficient Bar Plot (Ridge)
plt.figure(figsize=(8,5))
sns.barplot(x=features_stage2, y=ridge.coef_)
plt.title("Stage 2: Feature Effects on Revenue (Ridge)")
plt.ylabel("Coefficient")
plt.show()

# 6. Time-Series CV Evaluation
tscv = TimeSeriesSplit(n_splits=5)
r2_scores, rmse_scores = [], []

for train_idx, test_idx in tscv.split(X_rev):
    X_train, X_test = X_rev.iloc[train_idx], X_rev.iloc[test_idx]
    y_train, y_test = y_rev.iloc[train_idx], y_rev.iloc[test_idx]
    
    model = RidgeCV(alphas=np.logspace(-3,3,10), cv=5).fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    r2_scores.append(r2_score(y_test, y_pred))
    rmse_scores.append(np.sqrt(mean_squared_error(y_test, y_pred)))

print("CV R² scores:", r2_scores)
print("CV RMSE scores:", rmse_scores)


# 7. Final Model & Diagnostics
final_model = RidgeCV(alphas=np.logspace(-3,3,10), cv=5).fit(X_rev, y_rev)
y_pred_full = final_model.predict(X_rev)
residuals = y_rev - y_pred_full

# Residual Plot
plt.figure(figsize=(10,4))
plt.plot(residuals, label="Residuals")
plt.axhline(0, color="red", linestyle="--")
plt.legend()
plt.title("Residual Plot")
plt.show()

# Predicted vs Actual Revenue
plt.figure(figsize=(6,6))
sns.scatterplot(x=y_rev, y=y_pred_full)
plt.plot([y_rev.min(), y_rev.max()], [y_rev.min(), y_rev.max()], 'r--')
plt.xlabel("Actual Revenue")
plt.ylabel("Predicted Revenue")
plt.title("Predicted vs Actual Revenue")
plt.show()

# 8. Sensitivity Analysis
def sensitivity(feature, pct_change=0.1):
    """Calculate % change in revenue from a pct_change in a feature."""
    df_temp = X_rev.copy()
    df_temp[feature] = df_temp[feature] * (1 + pct_change)
    y_new = final_model.predict(df_temp)
    return (y_new.mean() - y_pred_full.mean()) / y_pred_full.mean()

# Sensitivities
price_sens = sensitivity('average_price', 0.1)
promo_lift = sensitivity('promotions', 0.1)

print(f"Revenue sensitivity: +10% price → {price_sens*100:.2f}% change")
print(f"Revenue sensitivity: +10% promotions → {promo_lift*100:.2f}% change")

# 9. Summary Sensitivity Plot
sensitivity_features = ['average_price', 'promotions', 'emails_send', 'sms_send', 'Google_pred']
sens_values = [sensitivity(f, 0.1) for f in sensitivity_features]

plt.figure(figsize=(8,5))
sns.barplot(x=sensitivity_features, y=[s*100 for s in sens_values], palette='viridis')
plt.axhline(0, color='red', linestyle='--')
plt.ylabel("Revenue % Change")
plt.title("Revenue Sensitivity to Key Features (+10% change)")
plt.show()


print("Revenue Sensitivity Summary (+10% change):")
for f, s in zip(sensitivity_features, sens_values):
    print(f"{f}: {s*100:.2f}% change")

# 10. Actionable Recommendations
# Top social channel for Google-mediated effect
social_coefs = dict(zip(X_social.columns, stage1.coef_))
top_social = max(social_coefs, key=social_coefs.get)

print("\nActionable Recommendations:")
if promo_lift > 0.01:
    print(f"- Consider increasing promotions by 10% to achieve ~{promo_lift*100:.2f}% revenue lift.")
if price_sens < -0.01:
    print(f"- Be cautious with price increases; a 10% increase may reduce revenue by ~{-price_sens*100:.2f}%.")
print(f"- Allocate additional budget to {top_social} to maximize Google-mediated revenue effect.")
