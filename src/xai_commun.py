import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient
from sklearn.model_selection import train_test_split

mlflow.set_tracking_uri("http://127.0.0.1:5000")

NOM = "fraude"
ALIAS = "production"
VERSION = MlflowClient().get_model_version_by_alias(NOM, ALIAS)
m = mlflow.sklearn.load_model(f"models:/{NOM}/{VERSION.version}")

df = pd.read_csv("data/transactions.csv")
X = df.drop(columns="fraude")
y = df["fraude"]

Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=0.25, random_state=42
)

CAS = pd.DataFrame([{
    "montant": 1800.0,
    "anciennete": 30,
    "freq_24h": 4,
    "nuit": 1,
}])