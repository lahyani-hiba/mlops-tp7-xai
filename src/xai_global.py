import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from xai_commun import Xte, m

# On explique la classe 1 (fraude) sur 400 transactions de test.
echantillon = Xte.sample(n=400, random_state=0)
explicateur = shap.TreeExplainer(m)
valeurs = explicateur(echantillon)[:, :, 1]

importance = pd.Series(
    np.abs(valeurs.values).mean(axis=0),
    index=echantillon.columns,
).sort_values(ascending=False)

print(f"Valeur de base : {valeurs.base_values[0]:.4f}")
print(importance.round(4).to_string())
importance.round(4).to_json("reports/shap_importance.json", indent=2)

shap.plots.beeswarm(valeurs, show=False)
plt.tight_layout()
plt.savefig("reports/shap_global.png", dpi=150)
plt.close()

plt.figure()
points = plt.scatter(
    echantillon["montant"],
    valeurs[:, "montant"].values,
    c=echantillon["nuit"],
    cmap="coolwarm",
    s=14,
)
plt.axhline(0, color="gray", linewidth=1)
plt.xscale("log")
plt.xlabel("Montant (MAD)")
plt.ylabel("Contribution SHAP du montant")
plt.colorbar(points, ticks=[0, 1], label="Nuit (0 = non, 1 = oui)")
plt.tight_layout()
plt.savefig("reports/shap_montant.png", dpi=150)
plt.close()