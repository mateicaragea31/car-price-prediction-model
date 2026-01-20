# Descriere proiect: Predicția prețului de listare al unei mașini second-hand

## 1. Scopul proiectului

Proiectul urmărește construirea unui model de regresie pentru a prezice prețul de listare al unei mașini second-hand, folosind date reale cu multiple atribute (marca, model, an, km, putere, transmisie, caroserie, culoare, opțiuni, etc.).

## 2. Pre-procesarea datelor

- **Datele brute** au fost furnizate în format JSON și conțin atât variabile numerice, cât și categorice, fără valori lipsă.
- **Coloana `addons`** a fost transformată folosind multi-label binarizare (fiecare opțiune devine o coloană binară).
- **Variabilele categorice** au fost transformate cu one-hot encoding.
- **Datele au fost împărțite** în seturi de antrenament și test, iar datele preprocesate au fost salvate în fișiere CSV separate.

## 3. Modele și optimizări

- Au fost testate mai multe modele de regresie: Random Forest, XGBoost, Gradient Boosting.
- **Evaluarea modelelor** s-a făcut folosind metrica R² (coeficientul de determinare) pe un set de validare extras din datele de antrenament.
- R2 Random Forest: 0.9470; R2 XGBoost: 0.9553; R2 Gradient Boosting: 0.9344. Cel mai bun model pe validare: XGBoost
- **Optimizarea hiperparametrilor** pentru XGBoost s-a realizat cu GridSearchCV, folosind o grilă de parametri și scorul R² ca metrica de selecție.
- Modelul final a fost antrenat pe toate datele de antrenament cu cei mai buni hiperparametri și a generat predicțiile pentru setul de test.
- Hiperparametrii:
    - colsample_bytree': 0.8
    - 'learning_rate': 0.1
    - 'max_depth': 6
    - 'n_estimators': 200
    - 'subsample': 0.8
    => Best R2 (cv): 0.9546; R2 pe setul de validare cu model optimizat: 0.9580
    

## 4. Output

- Predicțiile finale au fost completate direct în fișierul JSON de test, în câmpul `pret`, rotunjite la 2 zecimale.

## 5. Concluzie

Soluția propusă folosește pre-procesări robuste și modele de regresie avansate, cu optimizare automată a hiperparametrilor, pentru a obține predicții cât mai precise ale prețului de listare al mașinilor second-hand.
