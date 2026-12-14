# Audit final de release — SahaMind

Date de vérification : 14 décembre 2026.

## Résultats vérifiés

- Python : 3.14.2 ; scikit-learn : 1.10.0 ; Gradio : 6.33.0.
- `HistGradientBoostingClassifier` supporte bien `class_weight` dans la version installée.
- La métadonnée historique de régression a été corrigée sans modifier les métriques expérimentales, les modèles, le seuil ou les partitions.
- Les trois artefacts Joblib se chargent correctement.
- Cinq observations valides ont produit des prédictions identiques entre le service d'inférence et le pipeline sauvegardé.
- Les métriques affichées par l'application sont lues depuis `reports/final_evaluation_metadata.json` et correspondent au rapport final.

## Tests

- `pip check` : réussi, aucune dépendance cassée.
- Tests automatisés : 10/10 réussis.
- Smoke test : réussi ; score synthétique `0.2327118`, seuil `0.10`, classe `1`.
- Application locale : réponse HTTP `200` sur `http://127.0.0.1:7860`.
- Les neuf notebooks ont été inspectés et sont valides, sans sortie d'erreur enregistrée. Ils n'ont pas été entièrement réexécutés pendant cet audit.

## Portabilité et dépôt

- `README.md`, `requirements.txt` et `.gitignore` sont présents et documentent l'installation et la reproduction des artefacts.
- Les données brutes, données intermédiaires/traitées, environnements virtuels, caches Python et modèles Joblib sont exclus par `.gitignore`.
- Deux chemins absolus historiques dans les rapports ont été remplacés par des chemins relatifs.
- Le programme Git n'est pas installé ou accessible dans cet environnement ; l'état Git détaillé n'a donc pas pu être obtenu automatiquement. Aucun commit ni push n'a été effectué.

## Vérification manuelle navigateur

Le service navigateur automatisé n'étant pas disponible, vérifier manuellement :

1. Ouvrir `http://127.0.0.1:7860`.
2. Parcourir les quatre onglets.
3. Charger chacun des trois profils synthétiques.
4. Cliquer sur le bouton de prédiction et vérifier le score, le seuil `0.10` et la classe.
5. Cliquer sur Réinitialiser et vérifier le retour aux valeurs initiales.
6. Vérifier le chargement des figures dans les onglets Analyse et Laboratoire.

## Conclusion

La release est prête pour une présentation académique locale comme démonstration éducative. Elle ne constitue ni un outil clinique, ni un diagnostic, ni une prédiction de maladie mentale future. La validation navigateur complète et l'état Git restent à confirmer manuellement.
