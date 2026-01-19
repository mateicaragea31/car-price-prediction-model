import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor

# Încarcă datele preprocesate
X = pd.read_csv('date_preprocesate/X_train_preprocessed.csv')
y = pd.read_csv('date_preprocesate/y_train.csv').values.ravel()

# Împarte datele pentru validare
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Set de hiperparametri pentru grid search
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [3, 6, 10],
    'learning_rate': [0.01, 0.1, 0.2],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0]
}

xgb = XGBRegressor(random_state=42, n_jobs=-1, verbosity=0)
gs = GridSearchCV(xgb, param_grid, cv=3, scoring='neg_mean_absolute_error', verbose=2)
gs.fit(X_train, y_train)

print(f'Best params: {gs.best_params_}')
print(f'Best MAE (cv): {-gs.best_score_:.2f}')

# Evaluează pe setul de validare
val_preds = gs.predict(X_val)
mae_val = mean_absolute_error(y_val, val_preds)
print(f'MAE pe setul de validare cu model optimizat: {mae_val:.2f}')
