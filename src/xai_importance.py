import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance

from xai_commun import Xte, m, yte

resultat = permutation_importance(
    m,
    Xte,
    yte,
    scoring="f1",
    n_repeats=10,
    random_state=0,
)

tableau = pd.DataFrame(
    {
        "MDI (foret)": m.feature_importances_,
        "permutation": resultat.importances_mean,
        "ecart-type": resultat.importances_std,
    },
    index=Xte.columns,
).sort_values("permutation", ascending=False)

print(tableau.round(3).to_string())
tableau.round(3).to_json("reports/importance.json", indent=2)

ax = tableau["permutation"].plot.barh(
    xerr=tableau["ecart-type"], color="#4592EF"
)
ax.invert_yaxis()
ax.set_xlabel("Baisse du F1 quand la variable est mélangée")
plt.tight_layout()
plt.savefig("reports/permutation.png", dpi=150)
plt.close()