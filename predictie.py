import pandas as pd
from xgboost import XGBRegressor
import numpy as np
import json

# Încarcă datele preprocesate
X = pd.read_csv('date_preprocesate/X_train_preprocessed.csv')
y = pd.read_csv('date_preprocesate/y_train.csv').values.ravel()
X_test = pd.read_csv('date_preprocesate/X_test_preprocessed.csv')

# Hiperparametrii optimizați
best_params = {
    'colsample_bytree': 0.8,
    'learning_rate': 0.1,
    'max_depth': 10,
    'n_estimators': 200,
    'subsample': 0.8,
    'random_state': 42,
    'n_jobs': -1,
    'verbosity': 0
}

# Antrenează modelul pe tot setul de train
model = XGBRegressor(**best_params)
model.fit(X, y)

# Predicții pe test
preds = model.predict(X_test)

with open('date/test.json', 'r', encoding='utf-8') as f:
    test_data = json.load(f)

# Completează câmpul 'pret' cu predicția rotunjită la 2 zecimale
for i, pred in enumerate(preds):
    test_data[i]['pret'] = round(float(pred), 2)

with open('date/test_completat.json', 'w', encoding='utf-8') as f:
    json.dump(test_data, f, ensure_ascii=False, indent=2)

print('Predicțiile finale au fost completate în test_completat.json (rotunjite la 2 zecimale)')
