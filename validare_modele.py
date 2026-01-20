import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# Încarcă datele preprocesate
X = pd.read_csv('date_preprocesate/X_train_preprocessed.csv')
y = pd.read_csv('date_preprocesate/y_train.csv').values.ravel()

# Împarte datele pentru validare
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

results = {}

# Random Forest
rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
val_preds_rf = rf.predict(X_val)
r2_rf = r2_score(y_val, val_preds_rf)
results['RandomForest'] = r2_rf
print(f'R2 Random Forest: {r2_rf:.4f}')

# XGBoost

from xgboost import XGBRegressor
xgb = XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1, verbosity=0)
xgb.fit(X_train, y_train)
val_preds_xgb = xgb.predict(X_val)
r2_xgb = r2_score(y_val, val_preds_xgb)
results['XGBoost'] = r2_xgb
print(f'R2 XGBoost: {r2_xgb:.4f}')


# Gradient Boosting
gbr = GradientBoostingRegressor(n_estimators=100, random_state=42)
gbr.fit(X_train, y_train)
val_preds_gbr = gbr.predict(X_val)
r2_gbr = r2_score(y_val, val_preds_gbr)
results['GradientBoosting'] = r2_gbr
print(f'R2 Gradient Boosting: {r2_gbr:.4f}')

# Rezumat
best_model_name = max(results, key=results.get)
print(f'Cel mai bun model pe validare: {best_model_name} (R2={results[best_model_name]:.4f})')
