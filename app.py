"""Local Gradio application for the SahaMind educational demonstration."""

from __future__ import annotations

import json
import os
from pathlib import Path

import gradio as gr

from src.inference import SahaMindInference


PROJECT_ROOT = Path(__file__).resolve().parent
SERVICE = SahaMindInference(PROJECT_ROOT)
EVALUATION = json.loads(
    (PROJECT_ROOT / "reports/final_evaluation_metadata.json").read_text(encoding="utf-8")
)
CLASSIFICATION = EVALUATION["classification_metrics"]


FIELD_LABELS = {
    "_AGE80": "Âge (1–80, 80 = 80 ans ou plus)", "SEXVAR": "Sexe — code CDC",
    "EDUCA": "Éducation — code CDC", "MARITAL": "Situation matrimoniale — code CDC",
    "CHILDREN": "Enfants dans le ménage (0–87)", "INCOME3": "Revenu annuel du ménage — code US",
    "EMPLOY1": "Situation professionnelle — code CDC", "RENTHOM1": "Logement — code CDC",
    "MEDCOST1": "Barrière financière aux soins — code CDC", "PRIMINS2": "Couverture santé — code CDC",
    "PERSDOC3": "Médecin habituel — code CDC", "_SMOKER3": "Statut tabagique — code CDC",
    "_DRNKWK3": "Boissons alcoolisées par semaine", "EXERANY2": "Activité physique — code CDC",
    "_BMI5": "IMC (unités BMI, deux décimales déjà décodées)",
    "_FRUTSU1": "Fruits par jour (deux décimales déjà décodées)",
    "_VEGESU1": "Légumes par jour (deux décimales déjà décodées)",
    "SLEPTIM1": "Sommeil (heures)", "PHYSHLTH": "Jours de mauvaise santé physique (0–30)",
    "GENHLTH": "État de santé général — code CDC", "CVDINFR4": "Infarctus — code CDC",
    "ASTHMA3": "Asthme — code CDC", "DIABETE4": "Diabète — code CDC",
    "BPHIGH6": "Hypertension — code CDC", "HAVARTH4": "Arthrite — code CDC",
    "DIFFWALK": "Difficulté à marcher — code CDC",
}

NUMERIC_FIELDS = {
    "_AGE80": (1, 80, 40), "CHILDREN": (0, 87, 0), "_DRNKWK3": (0, 98999, 0),
    "_BMI5": (1, 999.99, 24.0), "_FRUTSU1": (0, 999.98, 2.0),
    "_VEGESU1": (0, 999.98, 3.0), "SLEPTIM1": (1, 24, 8), "PHYSHLTH": (0, 30, 0),
}
CATEGORICAL_FIELDS = {
    "SEXVAR": 2, "EDUCA": 6, "MARITAL": 6, "INCOME3": 11, "EMPLOY1": 8,
    "RENTHOM1": 3, "MEDCOST1": 2, "PRIMINS2": 10, "PERSDOC3": 3, "_SMOKER3": 4,
    "EXERANY2": 2, "GENHLTH": 5, "CVDINFR4": 2, "ASTHMA3": 2, "DIABETE4": 4,
    "BPHIGH6": 4, "HAVARTH4": 2, "DIFFWALK": 2,
}


SYNTHETIC_PROFILES = {
    "Jeune adulte — profil équilibré": {
        "_AGE80": 22, "SEXVAR": 2, "EDUCA": 6, "MARITAL": 6, "CHILDREN": 0,
        "INCOME3": 8, "EMPLOY1": 1, "RENTHOM1": 1, "MEDCOST1": 2, "PRIMINS2": 1,
        "PERSDOC3": 1, "_SMOKER3": 4, "_DRNKWK3": 0, "EXERANY2": 1, "_BMI5": 22.5,
        "_FRUTSU1": 2, "_VEGESU1": 3, "SLEPTIM1": 8, "PHYSHLTH": 0, "GENHLTH": 1,
        "CVDINFR4": 2, "ASTHMA3": 2, "DIABETE4": 3, "BPHIGH6": 3, "HAVARTH4": 2, "DIFFWALK": 2,
    },
    "Adulte — difficultés socioéconomiques": {
        "_AGE80": 42, "SEXVAR": 2, "EDUCA": 4, "MARITAL": 1, "CHILDREN": 2,
        "INCOME3": 2, "EMPLOY1": 1, "RENTHOM1": 2, "MEDCOST1": 1, "PRIMINS2": 1,
        "PERSDOC3": 3, "_SMOKER3": 3, "_DRNKWK3": 10, "EXERANY2": 2, "_BMI5": 31.2,
        "_FRUTSU1": 1, "_VEGESU1": 1, "SLEPTIM1": 5, "PHYSHLTH": 20, "GENHLTH": 4,
        "CVDINFR4": 2, "ASTHMA3": 2, "DIABETE4": 1, "BPHIGH6": 1, "HAVARTH4": 1, "DIFFWALK": 1,
    },
    "Adulte — profil intermédiaire": {
        "_AGE80": 70, "SEXVAR": 1, "EDUCA": 3, "MARITAL": 2, "CHILDREN": 0,
        "INCOME3": 6, "EMPLOY1": 7, "RENTHOM1": 1, "MEDCOST1": 2, "PRIMINS2": 1,
        "PERSDOC3": 1, "_SMOKER3": 4, "_DRNKWK3": 4, "EXERANY2": 1, "_BMI5": 27.0,
        "_FRUTSU1": 2, "_VEGESU1": 2, "SLEPTIM1": 7, "PHYSHLTH": 5, "GENHLTH": 3,
        "CVDINFR4": 2, "ASTHMA3": 2, "DIABETE4": 3, "BPHIGH6": 3, "HAVARTH4": 2, "DIFFWALK": 2,
    },
}

APP_THEME = gr.themes.Soft(primary_hue="teal", secondary_hue="slate", neutral_hue="slate")
APP_CSS = """
.hero { padding: 2rem; border-radius: 18px; background: #e8f5f3; border: 1px solid #b7ded9; }
.disclaimer { border-left: 4px solid #0f766e; padding: 1rem; background: #f0fdfa; }
.result-card { border: 1px solid #99d5ce; border-radius: 14px; padding: 1rem; }
"""


def _choices(max_code: int):
    return [(f"Code CDC {code}", code) for code in range(1, max_code + 1)] + [("Non renseigné", None)]


def _profile_values(profile_name: str):
    profile = SYNTHETIC_PROFILES[profile_name]
    return [profile.get(name) for name in SERVICE.input_columns]


def _reset_values():
    return [None] * len(SERVICE.input_columns)


def run_inference(*values):
    try:
        result = SERVICE.predict(dict(zip(SERVICE.input_columns, values)))
        score = result["probability"]
        decision = "Classe 1 — détresse mentale fréquente" if result["prediction"] else "Classe 0 — pas de détresse mentale fréquente"
        details = (
            f"### Résultat algorithmique\n\n"
            f"- Score du modèle : **{score:.3f} ({score:.1%})**\n"
            f"- Seuil gelé : **{result['threshold']:.2f}**\n"
            f"- Décision : **{decision}**\n\n"
            "Ce résultat est une sortie statistique destinée à un scénario synthétique. "
            "Il ne constitue ni un diagnostic, ni une probabilité clinique individuelle, ni une prédiction future."
        )
        return score, decision, details
    except Exception as exc:
        return None, "Entrée invalide", f"### Vérifier les entrées\n\n`{exc}`"


def build_app() -> gr.Blocks:
    with gr.Blocks(title="SahaMind — Mental Health Data Intelligence") as demo:
        gr.Markdown("# SahaMind\n### Mental Health Data Intelligence", elem_classes="hero")
        with gr.Tab("Accueil"):
            gr.Markdown(
                """## Une démonstration académique de Machine Learning

SahaMind étudie l’association entre des caractéristiques démographiques, socioéconomiques, comportementales et physiques et la détresse mentale fréquente auto-déclarée dans le BRFSS 2025 du CDC.

La cible principale correspond à **au moins 14 jours de mauvaise santé mentale durant les 30 derniers jours**. Le pipeline principal est un HistGradientBoosting avec feature engineering, seuil de décision gelé à 0,10.

**Évaluation finale :** ROC-AUC 0,8095 · Average Precision 0,4608 · rappel 0,8038 · précision 0,2782 · spécificité 0,6503.

<div class="disclaimer"><b>Limites importantes.</b> Données BRFSS américaines, transversales et auto-déclarées. Le modèle ne diagnostique pas la dépression, ne prédit pas une maladie mentale future, n'est pas validé pour le Maroc et l'application est réservée à des scénarios synthétiques éducatifs.</div>"""
            )
            gr.Markdown("### Pipeline\nDonnées validées → Feature Engineering → Préprocessing → HistGradientBoosting → Score et seuil 0,10")
        with gr.Tab("Démonstration interactive"):
            gr.Markdown("## Scénarios synthétiques uniquement\nAucun nom, contact ou identifiant n'est demandé. Les codes affichés sont les codes CDC utilisés par le pipeline.")
            inputs = []
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### A. Informations démographiques")
                    for name in ["_AGE80", "SEXVAR", "EDUCA", "MARITAL", "CHILDREN"]:
                        if name in NUMERIC_FIELDS:
                            lo, hi, default = NUMERIC_FIELDS[name]
                            component = gr.Number(label=FIELD_LABELS[name], minimum=lo, maximum=hi, value=default)
                        else:
                            component = gr.Dropdown(label=FIELD_LABELS[name], choices=_choices(CATEGORICAL_FIELDS[name]), value=None)
                        inputs.append(component)
                with gr.Column():
                    gr.Markdown("### B. Situation socioéconomique")
                    for name in ["INCOME3", "EMPLOY1", "RENTHOM1"]:
                        component = gr.Dropdown(label=FIELD_LABELS[name], choices=_choices(CATEGORICAL_FIELDS[name]), value=None)
                        inputs.append(component)
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### C. Accès aux soins")
                    for name in ["MEDCOST1", "PRIMINS2", "PERSDOC3"]:
                        component = gr.Dropdown(label=FIELD_LABELS[name], choices=_choices(CATEGORICAL_FIELDS[name]), value=None)
                        inputs.append(component)
                with gr.Column():
                    gr.Markdown("### D. Mode de vie")
                    for name in ["_SMOKER3", "_DRNKWK3", "EXERANY2", "_BMI5", "_FRUTSU1", "_VEGESU1", "SLEPTIM1"]:
                        if name in NUMERIC_FIELDS:
                            lo, hi, default = NUMERIC_FIELDS[name]
                            component = gr.Number(label=FIELD_LABELS[name], minimum=lo, maximum=hi, value=default)
                        else:
                            component = gr.Dropdown(label=FIELD_LABELS[name], choices=_choices(CATEGORICAL_FIELDS[name]), value=None)
                        inputs.append(component)
                with gr.Column():
                    gr.Markdown("### E. Santé physique")
                    for name in ["PHYSHLTH", "GENHLTH", "CVDINFR4", "ASTHMA3", "DIABETE4", "BPHIGH6", "HAVARTH4", "DIFFWALK"]:
                        if name in NUMERIC_FIELDS:
                            lo, hi, default = NUMERIC_FIELDS[name]
                            component = gr.Number(label=FIELD_LABELS[name], minimum=lo, maximum=hi, value=default)
                        else:
                            component = gr.Dropdown(label=FIELD_LABELS[name], choices=_choices(CATEGORICAL_FIELDS[name]), value=None)
                        inputs.append(component)
            gr.Markdown("### Profils fictifs")
            profile_buttons = [gr.Button(name, variant="secondary") for name in SYNTHETIC_PROFILES]
            with gr.Row():
                run_button = gr.Button("Exécuter l'inférence", variant="primary")
                reset_button = gr.Button("Réinitialiser")
            with gr.Row():
                score_output = gr.Number(label="Score positif (0–1)")
                decision_output = gr.Textbox(label="Classe algorithmique")
            details_output = gr.Markdown(elem_classes="result-card")
            for button, profile_name in zip(profile_buttons, SYNTHETIC_PROFILES):
                button.click(lambda profile_name=profile_name: _profile_values(profile_name), outputs=inputs)
            run_button.click(run_inference, inputs=inputs, outputs=[score_output, decision_output, details_output])
            reset_button.click(_reset_values, outputs=inputs)
        with gr.Tab("Analyse des données"):
            gr.Markdown("## Analyses agrégées\nLes figures proviennent des phases précédentes. Aucun enregistrement individuel n'est affiché.")
            figures = [
                ("reports/figures/eda/target_binary_distribution.png", "Distribution de la cible"),
                ("reports/figures/eda/predictor_missingness.png", "Valeurs manquantes"),
                ("reports/figures/feature_engineering/engineered_target_rates.png", "Features engineered"),
                ("reports/figures/clustering/pca_explained_variance.png", "Variance PCA"),
                ("reports/figures/clustering/kmeans_pca_clusters.png", "K-means"),
                ("reports/figures/clustering/distress_prevalence_by_cluster.png", "Prévalence descriptive par cluster"),
            ]
            for path, caption in figures:
                if (PROJECT_ROOT / path).exists():
                    gr.Markdown(f"### {caption}")
                    gr.Image(value=str(PROJECT_ROOT / path), type="filepath", show_label=False)
            gr.Markdown("Les proportions affichées sont principalement des statistiques d'échantillon non pondérées. Les clusters ne sont pas des catégories médicales.")
        with gr.Tab("Laboratoire des modèles"):
            gr.Markdown(
                f"""## Résultats gelés

**Classification finale :** AP {CLASSIFICATION['average_precision']:.4f}, ROC-AUC {CLASSIFICATION['roc_auc']:.4f}, rappel {CLASSIFICATION['recall']:.4f}, précision {CLASSIFICATION['precision']:.4f}, spécificité {CLASSIFICATION['specificity']:.4f}, Brier {CLASSIFICATION['brier_score']:.4f}.

Le seuil 0,10 est une politique algorithmique choisie sur la validation. Il augmente la détection des positifs mais crée des faux positifs. La classification est le seul modèle destiné à la démonstration interactive.

**Régression :** MAE finale 4,7697, tandis que la baseline médiane obtient 4,5392. Elle n'est donc pas utilisée pour une décision individuelle.

**Clustering :** K-means K=2, silhouette 0,1083 et ARI moyen 0,9948. Une stabilité élevée ne signifie pas que les groupes sont bien séparés ou cliniquement significatifs. DBSCAN n'a pas trouvé de configuration valide.

Les performances varient selon les sous-groupes ; aucune optimisation spécifique n'est effectuée dans l'application."""
            )
            for path, caption in [
                ("reports/figures/final_evaluation/final_confusion_matrix.png", "Matrice finale"),
                ("reports/figures/final_evaluation/classification_curves_calibration.png", "ROC, PR et calibration"),
                ("reports/figures/final_evaluation/regression_test_errors.png", "Erreurs de régression"),
            ]:
                if (PROJECT_ROOT / path).exists():
                    gr.Markdown(f"### {caption}")
                    gr.Image(value=str(PROJECT_ROOT / path), type="filepath", show_label=False)
    return demo


demo = build_app()


if __name__ == "__main__":
    port = int(os.environ.get("SAHAMIND_PORT", "7860"))
    demo.launch(server_name="127.0.0.1", server_port=port, share=False, inbrowser=False, theme=APP_THEME, css=APP_CSS)
