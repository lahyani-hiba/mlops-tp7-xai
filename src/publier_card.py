from pathlib import Path

import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri("http://127.0.0.1:5000")
client = MlflowClient()

run_id = Path("reports/run_xai.txt").read_text(encoding="utf-8").strip()
run = client.get_run(run_id)
nom = run.data.tags["modele"]
numero = run.data.tags["modele_version"]
version = client.get_model_version(nom, numero)

if version.tags.get("explications_run") != run_id:
    raise ValueError("Le run XAI ne correspond pas à cette version du modèle.")

fiche = Path("MODEL_CARD.md")
description = fiche.read_text(encoding="utf-8-sig")

if run_id not in description or version.run_id not in description:
    raise ValueError("Vérifie les deux identifiants de run dans MODEL_CARD.md.")

client.log_artifact(run_id, str(fiche))
client.update_model_version(nom, numero, description=description)
client.set_model_version_tag(nom, numero, "model_card", f"MODEL_CARD.md, run {run_id[:8]}")

print(f"Model Card attachée à {nom} v{numero} et au run {run_id}")