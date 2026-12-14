# Synthèse Phase 7 — Régression

## Protocole et cible

- Train : 209 804 observations ; validation : 69 935 ; test final non consulté.
- `mental_health_days` sur le train : moyenne 4,549, médiane 0, écart-type 8,500, asymétrie 2,059 et 59,44 % de zéros.
- Les métriques sont non pondérées et représentent l'échantillon, pas des estimations populationnelles.
- Politique d'inférence : clipping déterministe des prédictions à [0,30], sans arrondi.

## Baselines

| Baseline | MAE | RMSE | R² |
|---|---:|---:|---:|
| Moyenne | 6,0628 | 8,4885 | -0,0000 |
| Médiane | 4,5343 | 9,6237 | -0,2853 |

La médiane est une référence pertinente pour une cible très concentrée à zéro : elle obtient la meilleure MAE, mais son erreur quadratique est élevée et son erreur signée montre qu'elle sous-estime systématiquement.

## Modèles exécutés

| Modèle | Configuration | Variables transformées | Temps (s) | MAE validation | RMSE | R² |
|---|---|---:|---:|---:|---:|---:|
| LinearRegression | baseline | 104 | 18,8 | 4,9336 | 7,4811 | 0,2233 |
| Ridge | baseline | 104 | 13,9 | 4,9336 | 7,4810 | 0,2233 |
| HistGradientBoosting | baseline | 104 | 17,2 | 4,7867 | 7,3688 | 0,2464 |
| LinearRegression | enhanced | 140 | 23,4 | 4,8924 | 7,4343 | 0,2330 |
| Ridge | enhanced | 140 | 16,3 | 4,8925 | 7,4343 | 0,2330 |
| HistGradientBoosting | enhanced | 140 | 23,4 | 4,7816 | 7,3651 | 0,2472 |

Le meilleur modèle par MAE est HistGradientBoosting enhanced : MAE 4,7816, MSE 54,2443, RMSE 7,3651, R² 0,2472 et erreur signée prédiction−réel 0,0084. L'amélioration enhanced est faible mais mesurable pour ce modèle (MAE 4,7867 → 4,7816). La forêt de régression a été retirée après un essai dépassant le budget de temps ; ce choix est enregistré dans le notebook.

## Bornes et erreurs

Pour le modèle retenu avant clipping, la validation contient 113 prédictions négatives et aucune prédiction supérieure à 30 ; l'étendue brute est [-1,0346 ; 29,1434]. Les métriques principales utilisent la politique [0,30].

| Groupe réel | n | MAE | RMSE | Erreur signée prédiction−réel |
|---|---:|---:|---:|---:|
| 0 jours | 41 708 | 3,1556 | 4,3482 | 3,1556 |
| 1–13 jours | 18 184 | 3,1732 | 4,2802 | 0,6608 |
| 14–30 jours | 10 043 | 14,4463 | 16,3108 | -14,2430 |

La sous-estimation du groupe 14–30 jours est importante. La MAE globale doit donc être interprétée avec prudence : le modèle apprend correctement le centre de la distribution mais représente mal les niveaux élevés de détresse.

## Expériences optionnelles et Phase 6

La transformation log1p de la cible et la régression en deux parties ont été omises pour respecter le temps disponible et éviter de produire une comparaison partielle. La vérification Phase 6 avec `scikit-learn 1.10.0` a confirmé que la signature de `HistGradientBoostingClassifier` contient `class_weight`. Le module transmet désormais réellement ce paramètre. L'expérience enhanced pondérée obtient une AP de 0,4651 contre 0,4665 sans pondération ; le modèle binaire sélectionné et le seuil 0,10 restent inchangés.

Les résultats sont provisoires, sans évaluation du test final, sans poids d'enquête et sans validité clinique. Les données sont transversales et auto-déclarées ; le modèle n'est ni un diagnostic ni une prédiction de maladie future.
