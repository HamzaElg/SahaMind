# Synthèse feature engineering — SahaMind

- Features originales : 26 ; features engineered ajoutées : 14 ; enhanced : 40.
- Train/validation utilisés : 209804 / 69935 ; test final non utilisé.
- Baseline après preprocessing : 104 variables transformées.
- Enhanced après preprocessing : 140 variables transformées.
- Toutes les matrices sont sparse : True.
- Charge chronique : seuls les codes CDC Yes=1 sont comptés ; grossesse, borderline/prédiabète et inconnus ne sont pas comptés comme maladie. Une réponse manquante rend le count manquant.
- Les features physiques catégorisées sont potentiellement redondantes avec PHYSHLTH ; BMI/sommeil et les logarithmes conservent leur source originale.
- Les relations descriptives par groupe ne sont pas causales et aucune amélioration prédictive n’est conclue.

Artefacts : C:\Users\Mez Work\Documents\Projects\SahaMind\docs\data_dictionary\engineered_features.csv, C:\Users\Mez Work\Documents\Projects\SahaMind\docs\data_dictionary\feature_engineering_config.json, C:\Users\Mez Work\Documents\Projects\SahaMind\data\processed\feature_engineering_preprocessing_training_only.joblib.