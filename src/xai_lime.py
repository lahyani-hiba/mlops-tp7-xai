import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer

from xai_commun import CAS, Xtr, m

variables = list(Xtr.columns)
essais = []


def predire_probabilites(voisins):
    donnees = pd.DataFrame(voisins, columns=variables)
    return m.predict_proba(donnees)


for voisins in (500, 2000):
    print(f"\n--- {voisins} voisins ---")
    print("Graine | montant | anciennete | freq_24h | nuit")

    for graine in range(5):
        explicateur = LimeTabularExplainer(
            Xtr.to_numpy(),
            feature_names=variables,
            class_names=["normal", "fraude"],
            mode="classification",
            random_state=graine,
        )

        explication = explicateur.explain_instance(
            CAS.to_numpy()[0],
            predire_probabilites,
            labels=(1,),
            num_features=4,
            num_samples=voisins,
        )

        poids = {
            variables[index]: float(valeur)
            for index, valeur in explication.as_map()[1]
        }

        ligne = " | ".join(f"{poids[var]:+.4f}" for var in variables)
        print(f"{graine:>6} | {ligne}")

        essais.append({
            "voisins": voisins,
            "graine": graine,
            "poids": poids,
        })

        if voisins == 2000 and graine == 0:
            explication.save_to_file("reports/lime_benali.html", labels=[1])
            fig = explication.as_pyplot_figure(label=1)
            fig.tight_layout()
            fig.savefig("reports/lime_benali.png", dpi=150)
            plt.close(fig)

Path("reports/lime_stabilite.json").write_text(
    json.dumps(essais, indent=2), encoding="utf-8"
)