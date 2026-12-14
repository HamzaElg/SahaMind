# Synthèse Phase 9 — Évaluation finale

## Intégrité

- Dataset : 349 674 lignes et 33 colonnes.
- Test final : 69 935 observations, utilisé après gel des artefacts.
- Aucun modèle, préprocesseur, seuil ou calibrateur n'a été refit sur le test.
- Pipelines classification, régression et clustering rechargés avec succès.
- Seuil classification gelé : 0,10 ; clipping régression gelé : [0,30], sans arrondi.

## Classification binaire

| Métrique | Validation | Test final | Différence test−validation |
|---|---:|---:|---:|
| Average Precision | 0,4665 | 0,4608 | −0,0057 |
| ROC-AUC | 0,8087 | 0,8095 | +0,0009 |
| Précision | 0,2779 | 0,2782 | +0,0003 |
| Rappel | 0,8031 | 0,8038 | +0,0007 |
| Spécificité | 0,6501 | 0,6503 | +0,0003 |
| F2 | 0,5828 | 0,5834 | +0,0006 |
| Brier | 0,0981 | 0,0983 | +0,0003 |

Test final : accuracy 0,6724, balanced accuracy 0,7271, F1 0,4134, NPV 0,9519, FPR 0,3497 et FNR 0,1962. Matrice : TN=38 951, FP=20 942, FN=1 970, TP=8 072. La prévalence positive est 14,36 %. Le niveau de précision montre le coût des faux positifs au seuil choisi ; l'accuracy seule serait insuffisante.

La performance est proche de la validation, ce qui est compatible avec une généralisation raisonnablement stable, sans constituer une preuve de validité clinique. La calibration est descriptive uniquement.

## Régression

| Modèle | MAE | RMSE | R² |
|---|---:|---:|---:|
| HistGradientBoosting enhanced | 4,7697 | 7,3628 | 0,2461 |
| Dummy mean | 6,0641 | 8,4798 | −0,0000 |
| Dummy median | 4,5392 | 9,6183 | −0,2865 |

Le modèle appris améliore la baseline moyenne mais ne bat pas la baseline médiane en MAE. Pour les groupes réels 0, 1–13 et 14–30 jours, les MAE sont respectivement 3,1313, 3,1645 et 14,4811. La sous-estimation du groupe 14–30 jours reste la principale limite.

## Sous-groupes

Les performances sont non pondérées et calculées avec le même seuil pour tous les groupes. Les tendances observées incluent un rappel plus faible chez les 65–80 ans (0,6433) que chez les 18–24 ans (0,8947), et une spécificité très faible dans les catégories GENHLTH 4 (0,2785) et 5 (0,0335). Ces écarts sont descriptifs : ils ne prouvent ni discrimination causale ni défaut clinique.

## Multiclasses et clustering

La multiclassification reste validation-only : aucun pipeline multiclasses gelé n'existait. La PCA a retenu 34 composantes pour 90,16 % de variance. K-means K=2 utilise 18 000 observations train, avec silhouette 0,1083 et ARI moyen 0,9948 ; les groupes ont 8 713 et 9 287 observations. DBSCAN n'a trouvé aucune configuration valide avec au moins deux clusters. Les clusters sont exploratoires et ne sont pas des catégories médicales.

## Conclusion scientifique

La classification binaire est le meilleur candidat pour une démonstration Gradio éducative, avec un seuil explicite et des avertissements sur les faux positifs. La régression est secondaire et la médiane reste une référence forte. La calibration, les métriques par sous-groupe, la nature auto-déclarée et l'absence de validation marocaine imposent de limiter toute utilisation à l'enseignement et à l'exploration.
