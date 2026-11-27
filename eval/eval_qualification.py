"""Évalue qualification.py sur data/phrases_patient.csv.

Usage :
    python eval/eval_qualification.py                # résumé
    python eval/eval_qualification.py --errors       # + liste des erreurs train/dev
    python eval/eval_qualification.py --errors-test  # + erreurs du split test
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.nlu.qualification import qualifier  # noqa: E402

BRANCHES = ["nouveau_rdv", "rdv_existant", "info_generale", "autre_humain"]


def evaluer(df: pd.DataFrame, nom: str) -> pd.DataFrame:
    pred = df["phrase"].apply(qualifier)
    out = df.copy()
    out["pred"] = pred.apply(lambda r: r.branche)
    out["pred_motif"] = pred.apply(lambda r: r.motif)
    out["ambigu"] = pred.apply(lambda r: r.ambigu)
    ok = (out["pred"] == out["branche"]).mean()
    print(f"\n=== {nom} (n={len(out)}) : accuracy branche = {ok:.3f}")

    cm = pd.crosstab(out["branche"], out["pred"]).reindex(
        index=BRANCHES, columns=BRANCHES, fill_value=0
    )
    print("Matrice de confusion (lignes = attendu, colonnes = prédit)")
    print(cm.to_string())

    print("Précision / rappel / F1 par branche")
    for b in BRANCHES:
        tp = cm.loc[b, b]
        p = tp / max(cm[b].sum(), 1)
        r = tp / max(cm.loc[b].sum(), 1)
        f = 2 * p * r / max(p + r, 1e-9)
        print(f"  {b:14s} P={p:.2f} R={r:.2f} F1={f:.2f}")

    esc = out[(out["branche"] == "autre_humain") & (out["pred"] == "autre_humain")]
    if len(esc):
        m_ok = (esc["pred_motif"] == esc["motif_escalade"]).mean()
        print(f"Motif d'escalade correct (sur autre_humain bien routés) : {m_ok:.3f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(ROOT / "data" / "phrases_patient.csv"))
    ap.add_argument("--errors", action="store_true")
    ap.add_argument("--errors-test", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    res = {}
    for nom, sub in [("train+dev", df[df.split != "test"]), ("test", df[df.split == "test"]),
                     ("TOUT", df)]:
        res[nom] = evaluer(sub, nom)

    def lister(nom):
        err = res[nom][res[nom]["pred"] != res[nom]["branche"]]
        print(f"\n--- Erreurs {nom} ({len(err)}) ---")
        for _, r in err.iterrows():
            print(f"{r.id} [{r.branche} -> {r.pred}/{r.pred_motif}] {r.phrase}")

    if args.errors:
        lister("train+dev")
    if args.errors_test:
        lister("test")

    # Cas à analyser dans le rapport : phrases ambiguës détectées
    amb = res["TOUT"][res["TOUT"]["ambigu"]]
    print(f"\nPhrases marquées ambiguës (existant + booking) : {len(amb)}")


if __name__ == "__main__":
    main()