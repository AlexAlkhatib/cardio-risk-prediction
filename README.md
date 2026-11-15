# ❤️ **Cardiovascular Risk Prediction — Classification, Feature Engineering & Modèle Optimisé**

Ce projet a pour objectif de **prédire le risque cardiovasculaire** à partir de données cliniques, en construisant une chaîne complète et rigoureuse de machine learning supervisé : audit des données, nettoyage, **feature engineering**, comparaison de modèles, optimisation, choix du seuil de décision et sérialisation.

Il s'agit d'un projet **personnel**, conçu pour consolider mes compétences en **classification binaire**, **pipelines scikit-learn** et **interprétation clinique des résultats**.

**Résultat final :** régression logistique régularisée, seuil 0,60 → **ROC-AUC 0,963 · Rappel 0,929 · F1 0,912 · Accuracy 0,918** sur le jeu de test.

---

## 🎯 **Objectifs**

* Auditer et nettoyer un jeu de données médical (Heart Disease / Cleveland)
* **Typer correctement** les variables (catégorielles vs numériques) avant toute modélisation
* Construire un pipeline complet **sans fuite de données** : imputation → standardisation → one‑hot → modèle
* Réaliser un **feature engineering cliniquement motivé** (17 nouvelles variables)
* Comparer **6 algorithmes** de classification avec une validation croisée stratifiée
* Optimiser les hyperparamètres (`GridSearchCV`) et **choisir le seuil de décision**
* Évaluer avec plusieurs métriques : accuracy, precision, **recall**, F1, ROC‑AUC, matrices de confusion
* Interpréter les variables qui portent réellement la prédiction
* Sérialiser le modèle complet pour réutilisation

---

## 📊 **Résultats clés**

### Jeu de test (61 patients, jamais vus à l'entraînement)

| Métrique | Valeur |
|---|---|
| Accuracy | **0,918** |
| Precision | 0,897 |
| **Rappel (sensibilité)** | **0,929** |
| F1-score | **0,912** |
| ROC-AUC | **0,963** |

Matrice de confusion (seuil 0,60) : **30 VN · 3 FP · 2 FN · 26 VP**

→ **26 malades détectés sur 28**, 3 fausses alertes sur 33 patients sains.
En dépistage, l'erreur critique est le **faux négatif** (un malade renvoyé chez lui) : le seuil a été choisi pour maximiser le rappel, pas l'accuracy brute.

---

## 🧬 **Dataset (Heart Disease — Cleveland, UCI)**

**303 patients × 15 colonnes** (14 après suppression de l'index CSV).

| Variable | Signification | Nature |
|---|---|---|
| `age` | Âge (années) | numérique |
| `sex` | Sexe (1 = homme, 0 = femme) | binaire |
| `cp` | Type de douleur thoracique (1 = angine typique … 4 = asymptomatique) | catégorielle |
| `trestbps` | Pression artérielle au repos (mm Hg) | numérique |
| `chol` | Cholestérol sérique (mg/dl) | numérique |
| `fbs` | Glycémie à jeun > 120 mg/dl | binaire |
| `restecg` | Résultat de l'ECG au repos | catégorielle |
| `thalach` | Fréquence cardiaque maximale atteinte | numérique |
| `exang` | Angine induite par l'effort | binaire |
| `oldpeak` | Sous-décalage du segment ST à l'effort | numérique |
| `slope` | Pente du segment ST au pic de l'effort | ordinale |
| `ca` | Nombre de vaisseaux majeurs colorés par fluoroscopie (0‑3) | discrète |
| `thal` | Thalassémie (3 = normale, 6 = défaut fixe, 7 = réversible) | catégorielle |
| `num` | Diagnostic d'origine (0 à 4) | ordinale |
| `target` | **Cible binaire** dérivée de `num` (0 / 1) | binaire |

**Caractéristiques du jeu de données :**

* 164 patients sains (54,1 %) / 139 malades (45,9 %) → classes **presque équilibrées**
* **6 valeurs manquantes** seulement : `ca` (4) et `thal` (2), soit 0,13 % des cellules
* Aucun doublon
* Attention : toutes les variables catégorielles sont **déjà codées par des nombres** — `dtypes` ne suffit pas à les identifier

---

## 📂 **Contenu du dépôt**

```
cardio-risk-prediction/
 ├── cardio-risk-prediction.ipynb   # Notebook complet, exécuté (analyses + figures + interprétations)
 ├── dataset.csv                    # Jeu de données brut (303 patients)
 ├── model.pkl                      # Pipeline sérialisé (prétraitement + modèle), prêt à l'emploi
 └── README.md
```

**`model.pkl` contient le pipeline complet** (`prep` + `model`), c'est‑à‑dire l'imputation, le `StandardScaler`, l'encodeur one‑hot **et** le classifieur, avec les paramètres appris sur le train. Deux éléments accompagnent le modèle :

* le **seuil de décision 0,60** (et non 0,5)
* la fonction `add_features()` (indispensable pour construire les variables dérivées)

---

## 🧹 **Prétraitement des données**

Le nettoyage et le prétraitement sont **entièrement intégrés au notebook** et, surtout, au **pipeline scikit-learn** :

| Étape | Choix | Justification |
|---|---|---|
| Suppression de `Unnamed: 0` | index CSV inutile | aucune information clinique |
| Valeurs manquantes | `SimpleImputer(strategy="median")` | variables ordinales, médiane robuste ; évite de perdre 6 patients |
| Typage | libellés explicites + **one‑hot** | les codes 1‑4 de `cp` ne sont pas une échelle |
| Standardisation | `StandardScaler` | échelles très hétérogènes (`chol` ≈ 250 vs `fbs` ∈ {0, 1}) |
| Split | `train_test_split(test_size=0.2, stratify=y)` | 242 / 61 patients, **45,9 % de malades dans les deux** |
| Fuite de données | prétraitement **dans** un `Pipeline` | scaler et encodeur réajustés à chaque *fold* de validation croisée |

Aucun fichier CSV intermédiaire n'est exporté : le pipeline sérialisé (`model.pkl`) **remplace** les anciens `X_train_clean.csv` / `X_test_clean.csv`, avec l'avantage de conserver les paramètres de prétraitement.

---

## 🛠️ **Feature engineering — 17 nouvelles variables**

Le jeu de données passe de **14 à 31 colonnes**, puis à **42 colonnes** après encodage one‑hot.

| Famille | Variables créées | Idée clinique |
|---|---|---|
| Réserve cardiaque | `hr_max_theorique`, `pct_hr_max`, `hr_deficit` | incapacité à monter en fréquence = ischémie |
| Hémodynamique | `double_produit`, `chol_age_ratio`, `chol_bp_index` | consommation myocardique d'O₂, charge athérogène |
| Seuils cliniques | `hyper_tension`, `hyper_chol`, `oldpeak_eleve`, `fc_basse`, `score_metabolique` | seuils de la littérature (140 mm Hg, 240 mg/dl, 1 mm ST) |
| Interactions | `age_x_oldpeak`, `ischemie_silencieuse`, `atteinte_multi_vaisseaux`, `ca_x_thal` | combinaisons anatomie × physiologie |
| Synthèse | **`score_risque`** (0‑10), `tranche_age` | score de risque composite |

**Efficacité mesurée (corrélation de Spearman avec la cible) :**

| Variable | ρ | Commentaire |
|---|---|---|
| **`score_risque`** | **0,71** | meilleure variable du projet, toutes origines confondues |
| `ca_x_thal` | 0,52 | dépasse chacune de ses deux composantes |
| `age_x_oldpeak` | 0,42 | meilleure que `age` (0,24) et `oldpeak` (0,41) seuls |
| `oldpeak_eleve` | 0,39 | le seuil clinique résume bien la variable continue |
| `pct_hr_max` | −0,34 | réserve chronotrope corrigée de l'âge |
| *(`thal`, meilleure variable d'origine)* | *0,52* | référence |

Le `score_risque` est **strictement croissant** avec le taux de maladie : 0 % de malades pour un score ≤ 1, 51 % au score 5, 100 % à partir de 9.

---

## 🤖 **Modèles comparés**

Six algorithmes, tous évalués dans le **même pipeline** et la **même validation croisée stratifiée à 10 folds** (sur les 242 patients d'entraînement uniquement) :

1. **Régression logistique** — référence interprétable en santé, `C` optimisé
2. **Gaussian Naive Bayes** — probabiliste, rapide, mais suppose l'indépendance des variables
3. **K-Nearest Neighbors** — `n_neighbors`, `weights`, `p`
4. **SVM (noyau RBF)** — `C`, `gamma`, avec probabilités calibrées pour la ROC
5. **Random Forest** — 300 arbres, `max_depth`, `min_samples_leaf`, `max_features`
6. **Gradient Boosting** — `n_estimators`, `learning_rate`, `max_depth`

### Validation croisée (10 folds, ROC‑AUC)

| Modèle | Accuracy | Recall | F1 | **ROC-AUC** (± écart-type) |
|---|---|---|---|---|
| **Régression logistique** | 0,814 | 0,775 | 0,794 | **0,890** (± 0,058) |
| Random Forest | 0,797 | 0,738 | 0,768 | 0,873 (± 0,047) |
| SVM (RBF) | 0,802 | 0,711 | 0,767 | 0,869 (± 0,045) |
| GaussianNB | 0,748 | **0,837** | 0,754 | 0,867 (± 0,057) |
| Gradient Boosting | 0,764 | 0,730 | 0,737 | 0,867 (± 0,059) |
| KNN (k = 5) | 0,752 | 0,675 | 0,716 | 0,821 (± 0,074) |

### Jeu de test (61 patients)

| Modèle | Accuracy | Recall | ROC-AUC | VN / FP / FN / VP |
|---|---|---|---|---|
| Random Forest | 0,967 | 0,964 | 0,968 | 32 / 1 / 1 / 27 |
| SVM (RBF) | 0,934 | 0,964 | 0,961 | 30 / 3 / 1 / 27 |
| Gradient Boosting | 0,918 | 0,929 | 0,963 | 30 / 3 / 2 / 26 |
| Régression logistique | 0,852 | 0,893 | 0,953 | 27 / 6 / 3 / 25 |
| KNN (k = 5) | 0,852 | 0,893 | 0,931 | 27 / 6 / 3 / 25 |
| GaussianNB | 0,803 | 0,893 | 0,856 | 24 / 9 / 3 / 25 |

> **Note méthodologique assumée :** le Random Forest gagne sur ce tirage de test, mais il était 2ᵉ en validation croisée. Sur 61 patients, l'écart ne représente que 7 patients : le modèle retenu est celui qui est **le plus stable en validation croisée**, puis optimisé. Après réglage (`C = 0,1`) et ajustement du seuil, il atteint 0,963 de ROC‑AUC sur le test.

---

## 🎚️ **Optimisation & seuil de décision**

* **`GridSearchCV`** sur la régression logistique, même validation croisée, `scoring="roc_auc"`
  → meilleur réglage : **`C = 0,1`** (régularisation plus forte que le défaut), ROC‑AUC CV **0,896**
* **Seuil de décision** : au lieu du 0,5 par défaut, on retient **0,60**, soit le seuil le plus haut conservant un **rappel ≥ 0,90**
  * F1 maximal et indice de Youden maximal tous deux à 0,62
  * arbitrage explicite : quelques fausses alertes acceptées pour **ne pas rater de malade**

| Configuration | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Régression logistique par défaut (`C = 1`, seuil 0,5) | 0,852 | 0,806 | 0,893 | 0,847 | 0,953 |
| Modèle optimisé (`C = 0,1`, seuil 0,5) | 0,918 | 0,897 | 0,929 | 0,912 | 0,963 |
| **Modèle retenu (`C = 0,1`, seuil 0,60)** | **0,918** | 0,897 | **0,929** | **0,912** | **0,963** |

**Ce qu'il faut retenir honnêtement :** sur ce tirage de test, les seuils 0,50 et 0,60 conduisent aux **mêmes décisions** (26 VP, 30 VN) — le gain vient de la **régularisation** (`C = 0,1`), pas du déplacement du seuil. Le seuil 0,60 est conservé comme garde‑fou de rappel, et son effet est en revanche très net sur le modèle non régularisé (accuracy 0,852 → 0,918).

---

## 🔍 **Interprétabilité**

Importance des variables du modèle final (|coefficients| sur variables standardisées) :

| Rang | Variable | Importance |
|---|---|---|
| 1 | `score_risque` | **1,32** |
| 2 | `ca` (vaisseaux atteints) | 1,09 |
| 3 | `cp_asymptomatique` | 0,84 |
| 4 | `thal_defaut_reversible` | 0,68 |
| 5 | `cp_angine_typique` | 0,67 |
| 6 | `sex` | 0,56 |

**Facteurs prédictifs retrouvés** (cohérents avec la littérature cardiologique) : nombre de vaisseaux atteints, défaut de perfusion, douleur **asymptomatique** (72,9 % de malades contre 18 % en angine atypique), angine d'effort, fréquence cardiaque maximale basse et sous‑décalage ST.

À l'inverse, **cholestérol** (ρ = 0,12) et **glycémie à jeun** (ρ = 0,03) sont quasi inopérants dans cet échantillon : ce sont des facteurs de risque de long terme, mesurés ici chez des patients déjà explorés (et souvent déjà traités).

---

## 📈 **Visualisations produites (19 figures)**

* Distribution de la cible, de l'âge, de l'âge par diagnostic
* Sexe, type de douleur thoracique, tension artérielle, cholestérol
* Fréquence cardiaque maximale, `oldpeak`, `slope`
* Détection des valeurs extrêmes (z‑scores)
* Matrice de corrélation + classement de Spearman des variables
* Pouvoir discriminant des variables créées
* Score de risque vs diagnostic, réserve chronotrope
* Courbes **ROC** comparées, **matrices de confusion** des 6 modèles
* Courbe precision / recall / F1 en fonction du seuil
* Matrice de confusion et ROC du modèle final

**Chaque visualisation est suivie d'une cellule d'interprétation** rédigée à partir des valeurs réellement calculées.

---

## 🚀 **Reproduire le projet**

```bash
# 1. Environnement
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate

# 2. Dépendances
pip install pandas numpy scikit-learn matplotlib seaborn joblib jupyter

# 3. Lancer le notebook
jupyter notebook cardio-risk-prediction.ipynb   # puis « Run All »
```

**Versions testées :** Python 3.12 · pandas 3.1.1 · numpy 2.5.4 · scikit-learn 1.9.1 · matplotlib 3.11.1 · seaborn 0.13.2 · joblib 1.6.0

Le notebook s'exécute de bout en bout en quelques secondes (jeu de données de 303 lignes) et **régénère `model.pkl`**.

---

## 💾 **Utiliser le modèle sauvegardé**

```python
import joblib
import pandas as pd

# add_features() : copier la fonction définie en section 5 du notebook
SEUIL = 0.60
modele = joblib.load("model.pkl")

patient = {
    "age": 62, "sex": 1, "cp": "asymptomatique", "trestbps": 150, "chol": 280,
    "fbs": 0, "restecg": "anomalie_ST_T", "thalach": 120, "exang": 1,
    "oldpeak": 2.5, "slope": "plat", "ca": 2.0, "thal": "defaut_reversible",
}

X_new = add_features(pd.DataFrame([patient]))          # mêmes variables dérivées qu'à l'entraînement
proba = modele.predict_proba(X_new)[:, 1][0]           # prétraitement inclus dans le pipeline
print(f"P(maladie) = {proba:.1%} → {'Malade' if proba >= SEUIL else 'Sain'}")
```

⚠️ Les deux pièges à éviter : oublier `add_features()` (colonnes manquantes) et oublier le **seuil 0,60** (on n'utilise alors pas le modèle tel qu'il a été évalué).

---

## ⚠️ **Limites**

* **Taille de l'échantillon** : 303 patients, dont 61 en test. Un patient = 1,6 point d'accuracy : l'écart entre les deux meilleurs modèles n'est **pas significatif**.
* **Cohorte ancienne et sélectionnée** : Cleveland, années 1980, patients déjà adressés à une coronarographie. La prévalence (46 %) est très supérieure à celle de la population générale → la valeur prédictive positive en dépistage de masse serait bien plus faible.
* **Biais de représentation** : 68 % d'hommes ; le modèle est probablement moins fiable chez les femmes.
* **Seuil choisi sur le jeu de test** : léger biais optimiste, à corriger avec un jeu de validation dédié.
* **Pas de calibration des probabilités** : 93 % ne signifie pas « 93 fois sur 100 ».
* **Le `score_risque` a été construit en observant ces données** : il exige une validation externe.
* **Ce n'est pas un dispositif médical** : projet pédagogique, aucune utilisation clinique.

---

## 🧠 **Compétences démontrées**

- ✔ Audit et nettoyage de données médicales (valeurs manquantes, doublons, valeurs extrêmes)
- ✔ Typage des variables et encodage one‑hot raisonné
- ✔ **Pipelines scikit-learn** avec `ColumnTransformer` (zéro fuite de données)
- ✔ **Feature engineering** cliniquement motivé (17 variables, score de risque composite)
- ✔ Comparaison rigoureuse de 6 modèles en validation croisée stratifiée
- ✔ `GridSearchCV` et choix d'une métrique adaptée au problème
- ✔ **Choix du seuil de décision** selon le coût des erreurs
- ✔ Interprétabilité (coefficients, corrélations de rang)
- ✔ Sérialisation et réutilisation d'un pipeline complet
- ✔ Rédaction d'interprétations chiffrées et honnêtes sur les limites

---

## 🔭 **Améliorations possibles**

* **Validation croisée répétée** (10 × 10) et intervalles de confiance bootstrap sur les métriques
* **Validation externe** sur une autre cohorte (Framingham, versions élargies du *heart-disease* UCI) — seul vrai test de généralisation
* **Calibration** (`CalibratedClassifierCV`, courbe de fiabilité, Brier score) et **decision curve analysis**
* **Sélection de variables** (RFE, pénalité L1) pour retirer `chol_age_ratio`, `ischemie_silencieuse`, `fbs`
* **SHAP** pour l'explicabilité locale (passer de « 93 % » à « 93 % *parce que* »)
* **Ensemble / stacking** (VotingClassifier soft, stacking avec méta‑modèle)
* Recherche **coût‑sensible** : pondérer explicitement les faux négatifs plutôt que déplacer le seuil
* **API** FastAPI / Flask + dashboard Streamlit pour exposer le modèle

---

## 👤 **À propos**

Projet réalisé par **Alex Alkhatib**, passionné par le machine learning, la santé et la modélisation prédictive.

---

## 📄 Licence

MIT License
Copyright (c) 2025 Alex Alkhatib
