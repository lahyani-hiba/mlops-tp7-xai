import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import shap

from xai_commun import CAS, Xte, m

explicateur = shap.TreeExplainer(m)
position = int(m.predict_proba(Xte)[:, 1].argmax())
index_test = Xte.index[position]

cas_a_expliquer = {
    "benali": CAS,
    f"test_{index_test}": Xte.iloc[[position]],
}

resultats = {}

for nom, transaction in cas_a_expliquer.items():
    explication = explicateur(transaction)[0, :, 1]
    base = float(explication.base_values)
    contributions = dict(zip(transaction.columns, explication.values.tolist()))
    total = base + sum(contributions.values())
    prediction = float(m.predict_proba(transaction)[0, 1])

    np.testing.assert_allclose(total, prediction, atol=1e-8)

    print(f"\n--- {nom} ---")
    print(f"Transaction : {transaction.iloc[0].to_dict()}")
    print(f"Valeur de base : {base:.4f}")

    for variable, valeur in sorted(
        contributions.items(), key=lambda element: abs(element[1]), reverse=True
    ):
        print(f"{variable:12} {valeur:+.4f}")

    print(f"Base + contributions : {total:.4f}")
    print(f"Prédiction du modèle : {prediction:.4f}")

    shap.plots.waterfall(explication, show=False)
    plt.tight_layout()
    plt.savefig(f"reports/shap_{nom}.png", dpi=150)
    plt.close()

    resultats[nom] = {
        "transaction": transaction.iloc[0].to_dict(),
        "base": base,
        "contributions": contributions,
        "total": total,
        "prediction": prediction,
    }

Path("reports/shap_local.json").write_text(
    json.dumps(resultats, indent=2), encoding="utf-8"
)
