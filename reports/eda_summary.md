# Synthèse EDA — SahaMind

## Périmètre

- Développement : 279,739 ; test final réservé : 69,935.
- Aucun modèle ni prétraitement ajusté.

## Cibles

- Classe positive : 14.36% ; ratio classe 0/classe 1 : 5.96.
- Jours : moyenne 4.55, médiane 0.00, écart-type 8.50, asymétrie 2.06, zéro 59.49%.
- Catégories : 0 (166,406), 1 (73,163), 2 (40,170).

## Plus grandes tailles d’effet Cramér V

           variable  cramers_v  assumptions_satisfied
physical_days_group   0.303916                   True
            GENHLTH   0.290981                   True
            EMPLOY1   0.223522                   True
           MEDCOST1   0.201889                   True
        sleep_group   0.195405                   True

## Manquants

          missing_percentage
INCOME3            19.545719
_VEGESU1           14.717290
_FRUTSU1           12.770118
_BMI5               8.981229
_DRNKWK3            7.937399

## Outliers IQR

          iqr_outlier_count
variable                   
CHILDREN              66679
PHYSHLTH              41119
_DRNKWK3              33944
_VEGESU1              12428
_BMI5                  8413

## Limites

- BRFSS transversal, auto-déclaré et complexe ; tests ordinaires non design-adjusted.
- Préserver les manquants, traiter les catégories rares et comparer les transformations futures sur le développement.
- Les associations observées ne sont ni causales ni diagnostiques.