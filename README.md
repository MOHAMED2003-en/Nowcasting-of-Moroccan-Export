# Nowcasting Exportations Marocaines

Projet de nowcasting (prédiction quasi temps réel) des exportations marocaines en s'appuyant sur des indicateurs économiques publiés plus rapidement que les statistiques officielles.

## Installation

1) Créer et activer un environnement Python 3.10+
2) Installer les dépendances:

```bash
pip install -r requirements.txt
```

3) Installer le projet en mode editable (optionnel):

```bash
pip install -e .
```

## Structure du Projet

```
nowcasting-exports-maroc/
├── README.md
├── requirements.txt
├── setup.py
├── .gitignore
├── config.yaml
├── data/
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   └── external/
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_baseline_models.ipynb
│   ├── 04_advanced_models.ipynb
│   ├── 05_model_evaluation.ipynb
│   └── 06_results_visualization.ipynb
├── src/
│   ├── __init__.py
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── evaluation/
│   └── visualization/
├── models/
│   ├── saved_models/
│   └── model_configs/
├── reports/
│   ├── figures/
│   ├── tables/
│   └── final_report.pdf
├── tests/
└── scripts/
```

## Utilisation Rapide

1) Placez vos données sources dans `data/raw/` (CSV/Excel)
2) Mettez à jour `config.yaml` (colonnes, chemins, paramètres)
3) Lancez un premier entraînement baseline:

```bash
python scripts/train_model.py --config config.yaml
```

4) Générez des prédictions:

```bash
python scripts/predict.py --config config.yaml
```

## Licence

Ce projet est fourni "tel quel" à des fins académiques et exploratoires.


