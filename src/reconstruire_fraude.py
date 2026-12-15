import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("tp2-registre")

df = pd.read_csv("data/transactions.csv")
X = df.drop(columns="fraude")
y = df["fraude"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

parametres = {
    "n_estimators": 500,
    "max_depth": 16,
    "random_state": 42,
}

with mlflow.start_run(run_name="rf-500-16"):
    modele = RandomForestClassifier(**parametres)
    modele.fit(X_train, y_train)
    f1 = f1_score(y_test, modele.predict(X_test))

    mlflow.log_params(parametres)
    mlflow.log_metric("f1", f1)
    mlflow.set_tag("origine", "Reconstruction TP07 - annexe A")

    resultat = mlflow.sklearn.log_model(
        modele,
        name="model",
        registered_model_name="fraude",
        input_example=X_test.head(3),
        serialization_format="skops",
        skops_trusted_types=["sklearn.tree._tree.Tree"],
    )

version = resultat.registered_model_version
MlflowClient().set_registered_model_alias("fraude", "production", version)

print(f"fraude version {version} -> alias production | F1 = {f1:.4f}")