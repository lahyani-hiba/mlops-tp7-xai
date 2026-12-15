import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from xai_commun import ALIAS, NOM, VERSION, Xte, m, yte

reports = Path("reports")
csv = Path("data/transactions.csv")
empreinte = hashlib.md5(csv.read_bytes()).hexdigest()

cas = json.loads((reports / "shap_local.json").read_text(encoding="utf-8"))
fichiers = [
    "importance.json",
    "permutation.png",
    "shap_importance.json",
    "shap_global.png",
    "shap_montant.png",
    "shap_local.json",
    "lime_benali.html",
    "lime_benali.png",
    "lime_stabilite.json",
    "interpretables.json",
]
fichiers.extend(f"shap_{nom}.png" for nom in cas)

for nom in fichiers:
    if not (reports / nom).is_file():
        raise FileNotFoundError(reports / nom)

predictions = m.predict(Xte)
probabilites = m.predict_proba(Xte)[:, 1]

mlflow.set_experiment("tp7-explicabilite")

with mlflow.start_run(run_name=f"xai-{NOM}-v{VERSION.version}") as run:
    mlflow.set_tags({
        "modele": NOM,
        "alias": ALIAS,
        "modele_version": VERSION.version,
        "modele_run_id": VERSION.run_id,
        "donnees": csv.as_posix(),
        "donnees_md5": empreinte,
        "methodes": "permutation, SHAP TreeExplainer, LIME",
    })
    mlflow.log_params({
        "test_size": 0.25,
        "split_random_state": 42,
        "shap_echantillon": 400,
        "shap_random_state": 0,
        "permutation_n_repeats": 10,
        "permutation_random_state": 0,
        "lime_num_samples": 2000,
        "lime_random_state": 0,
        "lime_tailles_testees": "500, 2000",
        "lime_graines_testees": "0, 1, 2, 3, 4",
    })
    mlflow.log_metrics({
        "f1": f1_score(yte, predictions),
        "precision": precision_score(yte, predictions),
        "rappel": recall_score(yte, predictions),
        "auc": roc_auc_score(yte, probabilites),
    })
    mlflow.log_dict(
        {nom: version(nom) for nom in ("mlflow", "scikit-learn", "shap", "lime")},
        "explications/versions.json",
    )
    for nom in fichiers:
        mlflow.log_artifact(str(reports / nom), artifact_path="explications")

    run_id = run.info.run_id

MlflowClient().set_model_version_tag(
    NOM, VERSION.version, "explications_run", run_id
)
(reports / "run_xai.txt").write_text(run_id + "\n", encoding="utf-8")

print(f"Explications archivées pour {NOM} v{VERSION.version}")
print(f"Run XAI : {run_id}")
print(f"MD5 des données : {empreinte}")