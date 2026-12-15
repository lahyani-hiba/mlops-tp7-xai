from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
n = 5000

montant = np.round(rng.lognormal(6.2, 1.1, n), 2)
anciennete = rng.integers(0, 120, n)
freq_24h = rng.poisson(3, n) + 1
nuit = rng.binomial(1, 0.18, n)

score = (
    2.2 * (np.log10(montant) - 3.0)
    - anciennete / 60
    + (freq_24h - 3) / 3
    + nuit * 1.2
)

fraude = ((score + rng.normal(0, 0.35, n)) > 0.6).astype(int)

transactions = pd.DataFrame({
    "montant": montant,
    "anciennete": anciennete,
    "freq_24h": freq_24h,
    "nuit": nuit,
    "fraude": fraude,
})

chemin = Path("data/transactions.csv")
chemin.parent.mkdir(exist_ok=True)
transactions.to_csv(chemin, index=False)

print(f"{chemin} : {len(transactions)} lignes, {fraude.sum()} fraudes")