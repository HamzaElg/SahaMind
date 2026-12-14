# Synthèse Phase 8 — Clustering et PCA

- Vérification régression : Dummy mean MAE 6.0628, Dummy median MAE 4.5343, HistGradientBoosting enhanced MAE 4.7816; le meilleur modèle appris ne bat pas la baseline médiane en MAE.
- sklearn 1.10.0; `HistGradientBoostingClassifier` expose `class_weight` dans sa signature.
- Clustering : 18,000 observations train, 26 prédicteurs originaux, cibles exclues.
- PCA : 34 composantes expliquent 90.16 % de variance ; K-means retenu avec K=2.
- K-means silhouette 0.1083, tailles {'0': 8713, '1': 9287}.
- DBSCAN exploratoire sur 4,000 observations et PCA20 ; résultats conservés dans le CSV, sans forcer une sélection.
- Stabilité ARI moyenne : 0.9948.

Les profils et prévalences sont descriptifs, non pondérés et post-hoc. Les clusters ne sont ni des diagnostics ni des groupes causalement homogènes. Le test final n'a pas été consulté.