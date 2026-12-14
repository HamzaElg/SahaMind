# SahaMind

SahaMind est un projet académique de Machine Learning appliqué aux données BRFSS 2025 du CDC. Il étudie l'association entre des caractéristiques démographiques, socioéconomiques, comportementales et physiques et la détresse mentale fréquente auto-déclarée.

## Avertissement scientifique

SahaMind est une démonstration académique. Le modèle estime une association avec une détresse mentale contemporaine auto-déclarée ; il ne diagnostique pas la dépression, ne prédit pas une maladie mentale future et ne remplace pas un professionnel de santé. Les données sont américaines, transversales et n'ont pas été validées pour la population marocaine. L'application utilise uniquement des profils synthétiques.

## Pipeline réalisé

1. Compréhension et validation des données BRFSS 2025.
2. EDA et analyse des valeurs manquantes.
3. Préprocessing ajusté sur le train.
4. Feature engineering déterministe.
5. Classification binaire, régression et clustering exploratoire.
6. Évaluation finale sur un test indépendant.
7. Démonstration Gradio locale.

Le modèle principal est un HistGradientBoosting enhanced pour la classification binaire. Le seuil gelé est 0,10, choisi sur la validation. Sur le test final : ROC-AUC 0,8095, Average Precision 0,4608, rappel 0,8038, précision 0,2782 et spécificité 0,6503.

## Structure principale

```text
data/                         Données brutes et intermédiaires (ignorées par Git)
notebooks/                    Phases 01 à 09
src/                          Préprocessing, feature engineering et inférence
models/                       Artefacts joblib (ignorés par Git)
reports/                      Rapports, contrats et figures agrégées
tests/                        Tests unitaires de l'inférence et de l'application
scripts/smoke_test.py         Vérification rapide avec un profil synthétique
app.py                        Application Gradio locale
```

## Installation Windows

Dans PowerShell, depuis la racine du projet :

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

Les artefacts joblib sélectionnés doivent être présents dans `models/`. Ils sont produits par les phases précédentes et sont volontairement ignorés par Git ; leur provenance et leurs checksums sont documentés dans `reports/final_evaluation_metadata.json`.

## Lancer l'application

```powershell
.\.venv\Scripts\Activate.ps1
python app.py
```

Ouvrir ensuite http://127.0.0.1:7860. L'application reste locale (`share=False`) et ne conserve pas les entrées soumises.

## Tests

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
python scripts/smoke_test.py
```

Les tests utilisent exclusivement des profils synthétiques et vérifient le schéma, les valeurs manquantes, les catégories invalides, les bornes numériques, le seuil et la déterminisme de l'inférence.

## Résultats et documentation

- `reports/model_card.md` : documentation et usages autorisés/interdits.
- `reports/final_evaluation_summary.md` : résultats finaux classification, régression et clustering.
- `reports/inference_contract.json` : contrat des 26 variables d'entrée.
- `reports/application_summary.md` : architecture de Phase 10.

La régression reste secondaire : sa MAE finale est 4,7697, tandis que la baseline médiane atteint 4,5392. Le clustering est exploratoire, avec une silhouette faible ; il n'est pas utilisé comme outil d'évaluation individuelle.
