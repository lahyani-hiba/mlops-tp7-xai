import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from xai_commun import CAS, Xte, Xtr, m, yte, ytr

resultats = {}
nombre_fraudes = int(yte.sum())


def evaluer(nom, modele, X_test):
    predictions = modele.predict(X_test)
    matrice = confusion_matrix(yte, predictions, labels=[0, 1])
    f1 = f1_score(yte, predictions)
    fraudes_detectees = int(matrice[1, 1])
    resultats[nom] = {
        "f1": round(f1, 4),
        "fraudes_detectees": fraudes_detectees,
        "faux_positifs": int(matrice[0, 1]),
        "faux_negatifs": int(matrice[1, 0]),
    }
    print(f"{nom:38} F1 = {f1:.4f} | {fraudes_detectees}/{nombre_fraudes}")


def transformer_montant(donnees):
    return donnees.assign(
        log_montant=np.log10(donnees["montant"])
    ).drop(columns="montant")


evaluer("Foret fraude@production", m, Xte)

logistique_brut = make_pipeline(
    StandardScaler(), LogisticRegression(max_iter=1000)
)
logistique_brut.fit(Xtr, ytr)
evaluer("Logistique, montant brut", logistique_brut, Xte)

Xtr_log = transformer_montant(Xtr)
Xte_log = transformer_montant(Xte)

logistique = make_pipeline(
    StandardScaler(), LogisticRegression(max_iter=1000)
)
logistique.fit(Xtr_log, ytr)
evaluer("Logistique, log10(montant)", logistique, Xte_log)

coefficients = logistique[-1].coef_[0]
cotes = np.exp(coefficients / logistique[0].scale_)
print("\nCoefficients standardisés :")
for variable, coefficient, cote in zip(Xtr_log.columns, coefficients, cotes):
    print(f"{variable:12} coefficient = {coefficient:+.2f} | cote x {cote:.3f}")

for profondeur in (2, 3, 6, None):
    arbre = DecisionTreeClassifier(max_depth=profondeur, random_state=0)
    arbre.fit(Xtr, ytr)
    nom = f"Arbre prof. {profondeur} ({arbre.get_n_leaves()} feuilles)"
    evaluer(nom, arbre, Xte)
    if profondeur == 3:
        arbre3 = arbre

regles = export_text(arbre3, feature_names=list(Xtr.columns), decimals=2)
feuille = int(arbre3.apply(CAS)[0])
score_benali = float(arbre3.predict_proba(CAS)[0, 1])

print("\nArbre de profondeur 3 :")
print(regles)
print(f"Mme Benali : feuille {feuille} | P(fraude) = {score_benali:.3f}")

Path("reports/interpretables.json").write_text(
    json.dumps({
        "modeles": resultats,
        "arbre_profondeur_3": regles,
        "benali": {"feuille": feuille, "score": score_benali},
    }, indent=2),
    encoding="utf-8",
)