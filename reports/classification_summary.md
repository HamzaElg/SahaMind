# Synthèse Phase 6 — Classification

## Protocole

- Train : 209 804 observations ; validation : 69 935 ; test final non consulté.
- Cible principale : `frequent_mental_distress` (1 si au moins 14 jours de mauvaise santé mentale).
- Comparaison : 26 prédicteurs / 104 variables transformées contre 40 prédicteurs / 140 variables transformées.
- Les métriques sont non pondérées et représentent l'échantillon, pas des estimations populationnelles BRFSS.

## Comparaison validation

| Modèle | Configuration | AP | ROC-AUC | Rappel | Précision | F2 | Temps (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| HistGradientBoosting | enhanced | 0.4665 | 0.8087 | 0.2392 | 0.6226 | 0.2728 | 35.6 |
| HistGradientBoosting | baseline | 0.4638 | 0.8074 | 0.2356 | 0.6210 | 0.2690 | 25.2 |
| LogisticRegression | enhanced | 0.4602 | 0.8050 | 0.2247 | 0.6224 | 0.2577 | 28.1 |
| RandomForest | baseline | 0.4515 | 0.7993 | 0.1333 | 0.6835 | 0.1589 | 93.5 |

Le meilleur classement selon l'Average Precision est HistGradientBoosting enhanced. L'amélioration par rapport à sa baseline reste faible (0.4665 contre 0.4638) et ne démontre pas à elle seule une amélioration prédictive générale.

## Pondération et seuil

La pondération équilibrée de la régression logistique enhanced a augmenté le rappel à 0.7076, mais réduit la précision à 0.3315 et augmente le Brier score à 0.1750. Après vérification de la signature installée (`scikit-learn 1.10.0`), HistGradientBoosting accepte bien `class_weight` : l'expérience enhanced pondérée obtient AP 0.4651, rappel 0.7165 et précision 0.3295, contre AP 0.4665 sans pondération. Le modèle et le seuil sélectionnés restent donc inchangés.

Le seuil provisoire choisi pour HistGradientBoosting enhanced est 0.10, car il maximise F2 sur la validation : précision 0.2779, rappel 0.8031, spécificité 0.6501, F2 0.5828, ROC-AUC 0.8087, Average Precision 0.4665. La matrice correspondante est : TN=38 933, FP=20 959, FN=1 977, TP=8 066. Ce seuil est un choix exploratoire et devra être réévalué sans utiliser la validation comme test final.

## Multiclasses

Sur `mental_health_category`, la régression logistique obtient une accuracy de 0.6421, une balanced accuracy de 0.4817 et un macro-F1 de 0.4923. La forêt aléatoire obtient respectivement 0.6469, 0.4661 et 0.4753. Les moyennes macro donnent le même poids aux classes, contrairement aux moyennes pondérées.

## Limites

Le diagramme de fiabilité est descriptif et aucune calibration indépendante n'est revendiquée. Les résultats sont provisoires, sans évaluation du test final, sans poids d'enquête et sans validité clinique. Les données sont transversales et auto-déclarées : le modèle estime une détresse mentale contemporaine, ne diagnostique pas une maladie et ne prédit pas une dépression future. La forêt a été limitée à 50 arbres et profondeur 12 pour respecter un temps de calcul raisonnable ; ce compromis est documenté dans `src/classification.py`.
