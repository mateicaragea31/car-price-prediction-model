import json
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer

# citire date
with open('date/train.json', 'r', encoding='utf-8') as f:
    train_data = json.load(f)
with open('date/test.json', 'r', encoding='utf-8') as f:
    test_data = json.load(f)


train_df = pd.DataFrame(train_data)
test_df = pd.DataFrame(test_data)


# elimin 'id' 
train_df = train_df.drop(columns=['id'])
test_ids = test_df['id']
test_df = test_df.drop(columns=['id'])


# Separare target
X = train_df.drop(columns=['pret'])
y = train_df['pret']

# procesare addons (un fel de one-hot encoding)
mlb = MultiLabelBinarizer()
X_addons = mlb.fit_transform(X['addons'])
test_addons = mlb.transform(test_df['addons'])
addons_cols = [f'addon_{c}' for c in mlb.classes_]
X_addons_df = pd.DataFrame(X_addons, columns=addons_cols, index=X.index)
test_addons_df = pd.DataFrame(test_addons, columns=addons_cols, index=test_df.index)

# elimin col addons din datele principale
X = X.drop(columns=['addons'])
test_df = test_df.drop(columns=['addons'])

# one-hot encoding pentru restul categoriilor
categorical_cols = X.select_dtypes(include=['object']).columns
X = pd.get_dummies(X, columns=categorical_cols)
test_df = pd.get_dummies(test_df, columns=categorical_cols)

# adaug coloanele binarizate din addons
X = pd.concat([X, X_addons_df], axis=1)
test_df = pd.concat([test_df, test_addons_df], axis=1)

# Aliniere coloane între train și test
X, test_df = X.align(test_df, join='left', axis=1, fill_value=0)

# Salvare date preprocesate
X.to_csv('date_preprocesate/X_train_preprocessed.csv', index=False)
test_df.to_csv('date_preprocesate/X_test_preprocessed.csv', index=False)
y.to_csv('date_preprocesate/y_train.csv', index=False)

print('Preprocesare finalizată!')
