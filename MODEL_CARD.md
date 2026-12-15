# Model Card - fraude v1

## Modèle
Forêt aléatoire de 500 arbres, profondeur maximale 16, graine 42.
Modèle `fraude`, version 1, alias `production` dans MLflow.
Run d’entraînement : `77d9acf79179445fb311a3c5d4408192`.

## Objectif et usage prévu
Signaler les paiements qui méritent une vérification. Aider un conseiller à
expliquer les facteurs qui ont influencé le score d’une transaction.

## Usages exclus
Blocage définitif d’un compte sans revue humaine et utilisation directe sur
des transactions réelles sans validation préalable.

## Données
5 000 transactions synthétiques, dont 568 fraudes (11,36 %).
Données et modèle reconstruits selon l’annexe A du TP07.
Fichier : `data/transactions.csv`.
Empreinte MD5 : `cf9f6f86c141e7df32c61715c493483f`.

## Performances
Test de 1 250 transactions, dont 134 fraudes. F1 : 0,8669.
Précision : 0,8837. Rappel : 0,8507. ROC AUC : 0,9872.
114 fraudes détectées, 15 faux positifs et 20 faux négatifs.

## Explicabilité
MDI, permutation et TreeSHAP pour l’analyse globale. Le montant domine.
Pour Mme Benali, SHAP et LIME désignent le montant et l’heure de nuit comme
les deux principaux facteurs qui augmentent son score.

## Comparaison avec un modèle interprétable
La logistique avec log10(montant) atteint un F1 de 0,8593 et détecte
113 fraudes sur 134. La forêt atteint 0,8669 et en détecte 114.

## Limites et risques
Les performances sont mesurées sur des données synthétiques.
SHAP décrit le score du modèle. Avec LIME, la contribution de la fréquence
sur 24 h peut changer de signe selon la graine.

## Utilisation et surveillance
Prévoir une validation sur des données représentatives et une revue humaine
des blocages. Suivre les faux blocages et les fraudes manquées. Revoir la
fiche avant tout changement de version, de seuil ou de données.

## Traçabilité
Run d’explications : `f368620ed0ea4197a6d3878f5dc6c02e`.
Expérience MLflow : `tp7-explicabilite`.
Auteure : Hiba Lahyani, 5IASD. Date : 15 décembre 2026.