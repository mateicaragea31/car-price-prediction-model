import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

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
mae_rf = mean_absolute_error(y_val, val_preds_rf)
results['RandomForest'] = mae_rf
print(f'MAE Random Forest: {mae_rf:.2f}')

# XGBoost
try:
    from xgboost import XGBRegressor
    xgb = XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1, verbosity=0)
    xgb.fit(X_train, y_train)
    val_preds_xgb = xgb.predict(X_val)
    mae_xgb = mean_absolute_error(y_val, val_preds_xgb)
    results['XGBoost'] = mae_xgb
    print(f'MAE XGBoost: {mae_xgb:.2f}')
except ImportError:
    print('XGBoost nu este instalat. Rulează: pip install xgboost')

# Rezumat
best_model_name = min(results, key=results.get)
print(f'Cel mai bun model pe validare: {best_model_name} (MAE={results[best_model_name]:.2f})')
