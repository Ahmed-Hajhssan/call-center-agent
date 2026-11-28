"""Construit data/lexique_fr.txt : mots courants à ne JAMAIS corriger vers le vocabulaire médical.

Source : phrases patient des splits train + dev sans aucune faute (colonne `bruit` vide), donc des mots
valides. Le split test n'est jamais lu, pour ne pas fausser l'évaluation.

    python -m src.bot.build_lexique
"""
from __future__ import annotations

import csv
from pathlib import Path

from src.nlu.qualification import normaliser


# Mots du dialecte tunisien (translittéré) et de l'anglais : le lexique ne contient que du français.
EXCLUS = frozenset("3andi 3aslema ahla barcha bech essaha gado mta3 na3mel nahki nheb mouch salam ya3tik "
                   "english please someone speak with".split())


def construire(phrases: str = "data/phrases_patient.csv", sortie: str = "data/lexique_fr.txt") -> int:
    mots: set[str] = set()
    with open(phrases, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] in {"train", "dev"} and not r["bruit"].strip():
                mots |= {w for w in normaliser(r["phrase"]).split() if len(w) >= 4 and not w.isdigit() and w not in EXCLUS}
    Path(sortie).write_text("\n".join(sorted(mots)) + "\n", encoding="utf-8")
    return len(mots)


if __name__ == "__main__":
    print(f"{construire()} mots écrits dans data/lexique_fr.txt")