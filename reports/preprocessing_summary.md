# Synthèse du prétraitement — SahaMind

- Dimensions train/validation/test : 209804 / 69935 / 69935.
- La partition finale n’a pas servi à ajuster ou choisir un transformateur.
- Features numériques : _AGE80, CHILDREN, _DRNKWK3, _BMI5, _FRUTSU1, _VEGESU1, SLEPTIM1, PHYSHLTH.
- Features nominales : SEXVAR, MARITAL, EMPLOY1, RENTHOM1, MEDCOST1, PRIMINS2, PERSDOC3, _SMOKER3, EXERANY2, CVDINFR4, ASTHMA3, DIABETE4, BPHIGH6, HAVARTH4, DIFFWALK.
- Features ordinales : EDUCA, INCOME3, GENHLTH.
- Stratégie numérique : médiane apprise sur train ; StandardScaler, RobustScaler ou aucun scaling selon configuration.
- Stratégie catégorielle : modalité __MISSING__ puis OneHotEncoder(handle_unknown=ignore). INCOME3 reste one-hot avec manque explicite.
- Dimensions transformées : {'standard': 104, 'robust': 104, 'tree': 104}.
- Les matrices sont {'standard': True, 'robust': True, 'tree': True}.
- Aucun outlier n’a été supprimé ou capé ; les distributions asymétriques restent à traiter éventuellement en Phase 5.
- Limites : données auto-déclarées et transversales, manquants structurels, plan d’enquête complexe et absence d’imputation statistiquement optimisée.

Artefacts : C:\Users\Mez Work\Documents\Projects\SahaMind\data\processed\split_positions.csv, C:\Users\Mez Work\Documents\Projects\SahaMind\docs\data_dictionary\preprocessing_config.json, C:\Users\Mez Work\Documents\Projects\SahaMind\data\processed\preprocessor_standard_training_only.joblib.