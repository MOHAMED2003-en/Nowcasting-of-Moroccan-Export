# Projet PFA : Nowcasting des Exportations Marocaines

## 🎯 Objectif du Projet

Développer un modèle de Machine Learning pour faire le nowcasting (prédiction en temps quasi-réel) des exportations marocaines avant l'annonce officielle des statistiques publiques, qui accusent généralement un retard significatif.

## 📋 Contexte

Les organismes publics marocains (Office des Changes, HCP) publient les statistiques d'exportation avec un délai de plusieurs semaines/mois. Ce projet vise à prédire ces valeurs plus rapidement en utilisant des indicateurs économiques disponibles plus tôt.

---

## 🚀 ÉTAPE 1 : CRÉATION DE LA STRUCTURE DU PROJET

### Instructions pour l'Agent AI

**TÂCHE PRIORITAIRE** : Créer une structure de projet professionnelle pour un projet de Machine Learning et Data Science.

### Structure à créer :

```
nowcasting-exports-maroc/
│
├── README.md                          # Documentation principale
├── requirements.txt                   # Dépendances Python
├── setup.py                          # Installation du package
├── .gitignore                        # Fichiers à ignorer
├── config.yaml                       # Configuration du projet
│
├── data/
│   ├── raw/                         # Données brutes (ne pas modifier)
│   ├── interim/                     # Données intermédiaires
│   ├── processed/                   # Données finales pour modélisation
│   └── external/                    # Données externes (APIs, web scraping)
│
├── notebooks/
│   ├── 01_data_exploration.ipynb    # Exploration des données
│   ├── 02_feature_engineering.ipynb # Création de features
│   ├── 03_baseline_models.ipynb     # Modèles de base
│   ├── 04_advanced_models.ipynb     # Modèles avancés
│   ├── 05_model_evaluation.ipynb    # Évaluation et comparaison
│   └── 06_results_visualization.ipynb # Visualisations finales
│
├── src/
│   ├── __init__.py
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── data_loader.py          # Chargement des données
│   │   ├── data_collector.py       # Collection depuis sources externes
│   │   └── data_validator.py       # Validation des données
│   │
│   ├── features/
│   │   ├── __init__.py
│   │   ├── preprocessing.py        # Nettoyage et prétraitement
│   │   ├── feature_engineering.py  # Création de features
│   │   └── feature_selection.py    # Sélection de features
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── baseline.py             # Modèles de base
│   │   ├── ml_models.py            # Modèles ML classiques
│   │   ├── deep_learning.py        # Modèles DL (LSTM, etc.)
│   │   └── ensemble.py             # Modèles d'ensemble
│   │
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py              # Métriques d'évaluation
│   │   └── cross_validation.py     # Validation croisée
│   │
│   └── visualization/
│       ├── __init__.py
│       ├── plots.py                # Graphiques et visualisations
│       └── reports.py              # Génération de rapports
│
├── models/
│   ├── saved_models/               # Modèles entraînés sauvegardés
│   └── model_configs/              # Configurations des modèles
│
├── reports/
│   ├── figures/                    # Graphiques pour rapports
│   ├── tables/                     # Tableaux de résultats
│   └── final_report.pdf            # Rapport final
│
├── tests/
│   ├── __init__.py
│   ├── test_data_loader.py
│   ├── test_preprocessing.py
│   └── test_models.py
│
└── scripts/
    ├── train_model.py              # Script d'entraînement
    ├── predict.py                  # Script de prédiction
    └── evaluate_model.py           # Script d'évaluation
```

### Fichiers à créer immédiatement :

1. **README.md** avec :
   - Titre et description du projet
   - Instructions d'installation
   - Structure du projet
   - Guide d'utilisation rapide

2. **requirements.txt** avec les bibliothèques de base :
   ```
   pandas>=1.5.0
   numpy>=1.23.0
   scikit-learn>=1.2.0
   matplotlib>=3.6.0
   seaborn>=0.12.0
   plotly>=5.11.0
   jupyter>=1.0.0
   xgboost>=1.7.0
   lightgbm>=3.3.0
   statsmodels>=0.13.0
   prophet>=1.1
   tensorflow>=2.11.0
   keras>=2.11.0
   pyyaml>=6.0
   pytest>=7.2.0
   ```

3. **config.yaml** avec configuration de base :
   ```yaml
   project:
     name: "Nowcasting Exportations Marocaines"
     version: "1.0.0"
     author: "Votre Nom"
   
   data:
     raw_path: "data/raw/"
     processed_path: "data/processed/"
     target_variable: "exportations_totales"
     date_column: "date"
   
   model:
     test_size: 0.2
     validation_size: 0.1
     random_state: 42
     cv_folds: 5
   
   paths:
     models: "models/saved_models/"
     reports: "reports/"
     figures: "reports/figures/"
   ```

4. **.gitignore** adapté pour Python et Data Science

5. **setup.py** pour installer le projet comme package

### Actions à effectuer :

✅ Créer tous les dossiers de la structure
✅ Créer tous les fichiers `__init__.py` nécessaires
✅ Créer les fichiers de configuration (README, requirements, config, .gitignore, setup.py)
✅ Créer les notebooks avec des sections de base commentées
✅ Créer les fichiers Python dans src/ avec des squelettes de fonctions documentées

### Résultat attendu :

Une structure de projet complète, propre et professionnelle, prête à accueillir le code et les données.

---

## ⏸️ STOP - Attendre instruction de l'utilisateur

**Une fois l'ÉTAPE 1 terminée, ARRÊTER et informer l'utilisateur :**

```
✅ ÉTAPE 1 TERMINÉE : Structure du projet créée

La structure professionnelle du projet est maintenant en place avec :
- Tous les dossiers nécessaires
- Fichiers de configuration
- Squelettes de code
- Notebooks préparés

📌 PROCHAINE ÉTAPE : Collection des données

Veuillez me fournir :
1. Les fichiers de données d'exportations historiques (format CSV/Excel)
2. Toute donnée additionnelle disponible (indicateurs économiques, etc.)
3. La période couverte par les données
4. La fréquence des données (mensuelle, trimestrielle)

Placez les fichiers dans le dossier : data/raw/

Une fois les données fournies, je pourrai passer à l'ÉTAPE 2.
```

---

## 📊 ÉTAPE 2 : EXPLORATION ET ANALYSE DES DONNÉES

**⚠️ Ne commencer cette étape qu'après avoir reçu les données de l'utilisateur**

### Tâches à effectuer :

1. **Chargement des données**
   - Implémenter `src/data/data_loader.py`
   - Créer des fonctions pour charger différents formats
   - Valider l'intégrité des données

2. **Exploration dans `notebooks/01_data_exploration.ipynb`**
   - Statistiques descriptives
   - Vérification des valeurs manquantes
   - Détection des outliers
   - Analyse de la distribution
   - Visualisation des tendances temporelles
   - Analyse de la saisonnalité
   - Corrélations entre variables

3. **Documentation des insights**
   - Créer un rapport d'exploration dans `reports/`
   - Lister les problèmes identifiés
   - Proposer des stratégies de nettoyage

### Livrables :

✅ Notebook d'exploration complet avec visualisations
✅ Rapport sur la qualité des données
✅ Liste des variables disponibles et leur pertinence

---

## ⏸️ STOP - Attendre validation utilisateur

Informer l'utilisateur des résultats de l'exploration et attendre sa validation avant de passer à l'étape suivante.

---

## 🔧 ÉTAPE 3 : PRÉTRAITEMENT ET FEATURE ENGINEERING

**⚠️ Commencer uniquement après validation de l'ÉTAPE 2**

### Tâches à effectuer :

1. **Nettoyage des données**
   - Implémenter `src/features/preprocessing.py`
   - Gestion des valeurs manquantes
   - Traitement des outliers
   - Normalisation/Standardisation
   - Encodage des variables catégorielles

2. **Feature Engineering dans `notebooks/02_feature_engineering.ipynb`**
   - Création de variables retardées (lags)
   - Moyennes mobiles
   - Différenciation pour stationnarité
   - Décomposition saisonnière
   - Features temporelles (mois, trimestre, année)
   - Ratios et transformations

3. **Sélection de features**
   - Implémenter `src/features/feature_selection.py`
   - Analyse de corrélation
   - Feature importance
   - Élimination de la multicolinéarité

### Livrables :

✅ Données nettoyées dans `data/processed/`
✅ Notebook de feature engineering
✅ Liste des features finales retenues
✅ Dataset prêt pour la modélisation

---

## ⏸️ STOP - Attendre validation utilisateur

---

## 🤖 ÉTAPE 4 : MODÉLISATION - BASELINE

**⚠️ Commencer uniquement après validation de l'ÉTAPE 3**

### Tâches à effectuer :

1. **Modèles de base dans `notebooks/03_baseline_models.ipynb`**
   - Moyenne mobile simple
   - Modèle naïf (dernière valeur observée)
   - Régression linéaire simple
   - ARIMA/SARIMA

2. **Implémentation dans `src/models/baseline.py`**
   - Classes pour chaque modèle baseline
   - Méthodes fit() et predict()
   - Sauvegarde des modèles

3. **Évaluation**
   - Implémenter `src/evaluation/metrics.py`
   - Calculer MAE, RMSE, MAPE
   - Direction Accuracy
   - Visualisation des prédictions vs réel

### Livrables :

✅ Modèles baseline entraînés
✅ Résultats d'évaluation
✅ Benchmark de performance pour comparaison future

---

## ⏸️ STOP - Attendre validation utilisateur

---

## 🧠 ÉTAPE 5 : MODÈLES AVANCÉS

**⚠️ Commencer uniquement après validation de l'ÉTAPE 4**

### Tâches à effectuer :

1. **Modèles ML classiques dans `notebooks/04_advanced_models.ipynb`**
   - Random Forest
   - XGBoost
   - LightGBM
   - Support Vector Regression (SVR)

2. **Modèles Deep Learning**
   - LSTM
   - GRU
   - Prophet (Facebook)

3. **Implémentation dans `src/models/`**
   - `ml_models.py` pour modèles ML
   - `deep_learning.py` pour modèles DL
   - `ensemble.py` pour combinaisons

4. **Optimisation des hyperparamètres**
   - Grid Search / Random Search
   - Cross-validation temporelle
   - Tuning des modèles

### Livrables :

✅ Plusieurs modèles entraînés et optimisés
✅ Comparaison de performance
✅ Meilleurs modèles sauvegardés dans `models/saved_models/`

---

## ⏸️ STOP - Attendre validation utilisateur

---

## 📈 ÉTAPE 6 : ÉVALUATION FINALE ET RAPPORTS

**⚠️ Commencer uniquement après validation de l'ÉTAPE 5**

### Tâches à effectuer :

1. **Évaluation complète dans `notebooks/05_model_evaluation.ipynb`**
   - Comparaison tous modèles
   - Analyse des erreurs
   - Tests statistiques
   - Stabilité des prédictions

2. **Visualisations dans `notebooks/06_results_visualization.ipynb`**
   - Graphiques de performance
   - Prédictions vs réel
   - Feature importance
   - Intervalles de confiance

3. **Scripts de production**
   - `scripts/train_model.py` pour réentraînement
   - `scripts/predict.py` pour nouvelles prédictions
   - `scripts/evaluate_model.py` pour évaluation continue

4. **Rapport final**
   - Synthèse des résultats
   - Recommandations
   - Limites et améliorations futures
   - Documentation technique

### Livrables :

✅ Dashboard de comparaison des modèles
✅ Rapport final complet
✅ Scripts de production prêts à l'emploi
✅ Documentation utilisateur

---

## ⏸️ STOP - Projet terminé

Présenter tous les résultats à l'utilisateur pour validation finale.

---

## 📚 Ressources et Références

### Sources de données potentielles :

1. **Office des Changes** (www.oc.gov.ma)
   - Statistiques des échanges extérieurs
   - Balance commerciale

2. **Haut-Commissariat au Plan** (www.hcp.ma)
   - Indicateurs économiques
   - Indices de production

3. **Bank Al-Maghrib** (www.bkam.ma)
   - Taux de change
   - Indicateurs monétaires

4. **Données internationales**
   - World Bank Open Data
   - IMF Data
   - OECD Statistics
   - Trading Economics

### Indicateurs prédictifs suggérés :

- Taux de change MAD/USD, MAD/EUR
- Prix des phosphates
- Indices PMI (Manufacturing)
- Production industrielle
- Trafic portuaire (Tanger Med, Casablanca)
- Indices économiques pays partenaires (UE)
- Indices boursiers (MASI)
- Prix du pétrole
- Données Google Trends

---

## 🎓 Critères de Succès du Projet

1. **Performance du modèle**
   - MAPE < 5% pour nowcasting à 1 mois
   - Meilleure précision que les modèles baseline

2. **Reproductibilité**
   - Code bien documenté
   - Pipeline automatisé
   - Tests unitaires

3. **Applicabilité pratique**
   - Prédictions utilisables pour la prise de décision
   - Mise à jour facile avec nouvelles données
   - Documentation claire pour utilisateurs

4. **Qualité académique**
   - Méthodologie rigoureuse
   - Validation statistique
   - Rapport professionnel

---

## 📝 Notes Importantes pour l'Agent AI

- **TOUJOURS** attendre la validation de l'utilisateur entre chaque étape
- **DOCUMENTER** chaque décision prise dans le code
- **COMMENTER** abondamment le code pour faciliter la compréhension
- **CRÉER** des visualisations claires et informatives
- **TESTER** le code avant de passer à l'étape suivante
- **SAUVEGARDER** régulièrement les résultats intermédiaires

---

## 🔄 Workflow Récapitulatif

```
ÉTAPE 1: Structure → STOP → Attendre données
                              ↓
ÉTAPE 2: Exploration → STOP → Attendre validation
                              ↓
ÉTAPE 3: Preprocessing → STOP → Attendre validation
                              ↓
ÉTAPE 4: Baseline → STOP → Attendre validation
                              ↓
ÉTAPE 5: Advanced Models → STOP → Attendre validation
                              ↓
ÉTAPE 6: Évaluation finale → STOP → Présentation résultats
```

---

**Prêt à commencer ? Démarrez avec l'ÉTAPE 1 !** 🚀
