import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Citire date din JSON
with open('date/train.json', 'r', encoding='utf-8') as f:
    train_data = json.load(f)

train_df = pd.DataFrame(train_data)

# Info general
print('Dimensiuni:', train_df.shape)
print('Primele 5 linii:')
print(train_df.head())
print('\nTipuri de date:')
print(train_df.dtypes)
print('\nValori lipsă pe coloană:')
print(train_df.isnull().sum())

# Statistici descriptive
print('\nStatistici descriptive pentru coloane numerice:')
print(train_df.describe())

# Distribuția prețului
plt.figure(figsize=(8, 5))
sns.histplot(train_df['pret'], bins=30, kde=True)
plt.title('Distribuția prețului')
plt.xlabel('Preț')
plt.ylabel('Frecvență')
plt.savefig('analiza_grafice/distributie_pret.png')
plt.close()

# Analiză variabile categorice
categorical_cols = train_df.select_dtypes(include=['object']).columns
for col in categorical_cols:
    plt.figure(figsize=(8, 4))
    train_df[col].value_counts().plot(kind='bar')
    plt.title(f'Distribuție {col}')
    plt.xlabel(col)
    plt.ylabel('Frecvență')
    plt.tight_layout()
    plt.savefig(f'analiza_grafice/distributie_{col}.png')
    plt.close()

# Corelații între variabile numerice
plt.figure(figsize=(10, 8))
sns.heatmap(train_df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title('Matricea de corelație')
plt.tight_layout()
plt.savefig('analiza_grafice/corelatie_numerice.png')
plt.close()

print('Analiza exploratorie finalizată! Graficele au fost salvate.')
