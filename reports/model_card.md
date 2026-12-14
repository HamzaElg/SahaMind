# SahaMind — Model Card

## Objet

SahaMind est une démonstration académique estimant une association avec une détresse mentale fréquente auto-déclarée contemporaine. Elle ne diagnostique pas la dépression, ne prédit pas une maladie mentale future et ne remplace pas un professionnel de santé.

## Données et population

Les modèles utilisent le BRFSS 2025 du CDC, une enquête américaine transversale fondée sur des réponses auto-déclarées. La population et les catégories sont donc principalement américaines ; le modèle n'a pas été validé extérieurement pour la population marocaine.

## Modèle principal

- Identifiant : HistGradientBoosting enhanced.
- Cible : `frequent_mental_distress = 1` si `mental_health_days >= 14`.
- 26 variables originales et 14 variables engineered ; 140 variables après preprocessing.
- Seuil gelé : 0,10, choisi sur la validation pour maximiser F2.
- Pipeline : feature engineering déterministe, imputation/encodage/scaling appris sur train, représentation dense et HistGradientBoosting.

## Évaluation finale

Les résultats sont calculés sur 69 935 observations du test final, sans refit ni optimisation sur ce test. Les métriques sont non pondérées et échantillonnales.

- Classification : AP 0,4608, ROC-AUC 0,8095, précision 0,2782, rappel 0,8038, spécificité 0,6503, F2 0,5834, Brier 0,0983.
- Confusion au seuil 0,10 : TN=38 951, FP=20 942, FN=1 970, TP=8 072.
- Régression : MAE 4,7697, RMSE 7,3628, R² 0,2461. La baseline médiane obtient une MAE 4,5392.
- Sous-groupes : rappel de 0,6433 chez les 65–80 ans contre 0,8947 chez les 18–24 ans ; spécificité de 0,2785 et 0,0335 dans les catégories GENHLTH 4 et 5.

Voir `reports/final_classification_metrics.csv`, `reports/final_regression_metrics.csv`, `reports/final_subgroup_metrics.csv` et `reports/final_evaluation_summary.md`.

## Utilisation prévue

Une future interface Gradio peut montrer une probabilité et une décision comme démonstration pédagogique. Elle doit afficher clairement le seuil, les limites, le caractère auto-déclaré et le disclaimer de recherche.

## Utilisations interdites

Ne pas utiliser le modèle pour diagnostiquer, trier des patients, décider d'un traitement, prédire une dépression future, prendre une décision administrative ou généraliser les résultats à la population marocaine sans validation locale.

## Limites et erreurs connues

- La classification dépend fortement du seuil : le rappel élevé produit des faux positifs.
- La calibration est seulement décrite ; aucun calibrateur indépendant n'a été ajusté.
- La régression sous-estime fortement les réponses de 14–30 jours et la baseline médiane conserve une meilleure MAE.
- Les métriques varient selon les sous-groupes et ne démontrent pas une discrimination causale.
- Le clustering est exploratoire : silhouette faible et espace euclidien mixte ; les clusters ne sont pas des catégories cliniques.
- Les métriques ne tiennent pas pleinement compte du plan d'échantillonnage complexe du BRFSS.

## Reproductibilité

1. Utiliser l'environnement du projet et les versions enregistrées dans `reports/final_evaluation_metadata.json`.
2. Charger `data/interim/brfss2025_validated.parquet` et `data/processed/split_positions.csv`.
3. Charger les artefacts joblib existants sans les refitter.
4. Respecter le contrat de `reports/inference_contract.json`.
5. Utiliser le seuil 0,10 et le clipping de régression [0,30] sans arrondi.

