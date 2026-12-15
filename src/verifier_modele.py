import mlflow
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from xai_commun import ALIAS, CAS, NOM, VERSION, Xte, m, yte

run = mlflow.get_run(VERSION.run_id)
predictions = m.predict(Xte)
probabilites = m.predict_proba(Xte)[:, 1]

print(f"Modèle {NOM} | version {VERSION.version} | alias {ALIAS}")
print(f"Run d'origine : {VERSION.run_id}")
print(f"Forêt : {m.n_estimators} arbres, profondeur max {m.max_depth}")
print(f"F1 recalculé : {f1_score(yte, predictions):.4f}")
print(f"F1 archivé   : {run.data.metrics['f1']:.4f}")
print(f"Précision    : {precision_score(yte, predictions):.4f}")
print(f"Rappel       : {recall_score(yte, predictions):.4f}")
print(f"AUC          : {roc_auc_score(yte, probabilites):.4f}")
print(f"Matrice      : {confusion_matrix(yte, predictions).tolist()}")
print(f"Mme Benali   : P(fraude) = {m.predict_proba(CAS)[0, 1]:.4f}")
