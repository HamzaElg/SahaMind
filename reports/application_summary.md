# Synthèse Phase 10 — Application Gradio

## Architecture

`app.py` construit une application Gradio locale en quatre onglets. `src/inference.py` charge une seule fois le pipeline de classification sérialisé, vérifie le contrat de 26 colonnes, valide les bornes documentées et applique le seuil gelé de 0,10. Aucun `fit` n'est appelé pendant l'inférence.

## Onglets

- Accueil : objectif, provenance BRFSS, métriques finales et limites.
- Démonstration interactive : formulaire des 26 prédicteurs, trois profils fictifs, reset et résultat algorithmique.
- Analyse des données : figures agrégées des phases EDA, feature engineering et clustering.
- Laboratoire des modèles : comparaison finale, calibration, régression, PCA, K-means, DBSCAN et sous-groupes.

## Sécurité scientifique

L'application n'accepte pas de nom, email, adresse ou identifiant. Elle n'affiche aucun enregistrement BRFSS individuel et ne logue pas les valeurs de santé. Elle est locale par défaut, avec `share=False`. Les résultats sont explicitement non cliniques, non prospectifs et non validés pour le Maroc.

## Contrat d'inférence

Les entrées sont les 26 colonnes originales du contrat `reports/inference_contract.json`. Les catégories sont transmises sous forme de codes CDC ; les unités numériques correspondent aux décodages de Phase 2. Les valeurs manquantes sont acceptées et traitées par le pipeline déjà intégré. Les features engineered ne sont jamais recalculées dans l'interface.

La sortie classification contient un score entre 0 et 1, le seuil 0,10 et une classe algorithmique. La régression et le clustering sont documentés à titre analytique et ne sont pas proposés comme décisions individuelles.
