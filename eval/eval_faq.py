"""Évalue le RAG FAQ.

Protocole (pas de fuite) :
  - train : leave-one-out (la phrase évaluée est retirée de l'index)
  - dev, test : index construit avec les seules phrases `train`
Mesures : top-1 sur les questions qui ont une réponse FAQ, taux de réponse, rejet des questions
sans réponse (motif faq_sans_reponse), et transferts dus à `transfert_si_doute`.

Usage : python eval/eval_faq.py [--sweep] [--errors]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.nlu.faq_rag import FAQRetriever  # noqa: E402

FAQ, EX = ROOT / "data" / "faq.csv", ROOT / "data" / "phrases_patient.csv"


def predire(df: pd.DataFrame, r: FAQRetriever) -> pd.DataFrame:
    out = df.copy()
    m = out.phrase.apply(r.search)
    out["pred"] = m.apply(lambda x: x.faq_id)
    out["score"] = m.apply(lambda x: x.score)
    out["doute"] = m.apply(lambda x: x.doute)
    out["avec_reponse"] = out.faq_id.notna()
    return out


def resume(out: pd.DataFrame, nom: str) -> None:
    pos, neg = out[out.avec_reponse], out[~out.avec_reponse]
    top1 = (pos.pred == pos.faq_id).mean() if len(pos) else float("nan")
    repond = pos.pred.notna().mean() if len(pos) else float("nan")
    faux = ((pos.pred.notna()) & (pos.pred != pos.faq_id)).sum()
    rejet = neg.pred.isna().mean() if len(neg) else float("nan")
    print(f"{nom:12s} pos={len(pos):2d} top-1={top1:.3f} répond={repond:.3f} mauvaises réponses={faux} | "
          f"neg={len(neg)} bien rejetées={rejet:.3f} | transferts « doute » : {int(pos.doute.sum())}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--errors", action="store_true")
    ap.add_argument("--sans-mots-cles", action="store_true", help="ablation : ignore faq_mots_cles.csv")
    args = ap.parse_args()

    d = pd.read_csv(EX)
    info = d[d.branche == "info_generale"]
    mk = None if args.sans_mots_cles else ROOT / "data" / "faq_mots_cles.csv"
    print("Mots-clés :", "AUCUN (ablation)" if mk is None else mk.name)
    r_loo, r_std = FAQRetriever(FAQ, EX, mots_cles_path=mk, loo=True), FAQRetriever(FAQ, EX, mots_cles_path=mk)
    res = {"train (LOO)": predire(info[info.split == "train"], r_loo),
           "dev": predire(info[info.split == "dev"], r_std),
           "test": predire(info[info.split == "test"], r_std)}
    print(f"Seuils : SEUIL={r_std.seuil}  SEUIL_DOUTE={r_std.seuil_doute}  MARGE_DOUTE={r_std.marge_doute}")
    for nom, out in res.items():
        resume(out, nom)

    if args.errors:
        for nom, out in res.items():
            for _, x in out[out.avec_reponse & (out.pred != out.faq_id)].iterrows():
                print(f"  [{nom}] {x.id} attendu {x.faq_id} -> {x.pred} (score {x.score}, doute={x.doute}) {x.phrase}")

    if args.sweep:
        print("\nBalayage du seuil (train LOO + dev ; le test n'est PAS utilisé pour choisir)")
        cal = info[info.split != "test"]
        print("seuil  top-1   répond  neg_rejetées")
        for s in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]:
            parts = []
            for split, rr in (("train", FAQRetriever(FAQ, EX, mots_cles_path=mk, seuil=s, loo=True)), ("dev", FAQRetriever(FAQ, EX, mots_cles_path=mk, seuil=s))):
                parts.append(predire(cal[cal.split == split], rr))
            o = pd.concat(parts)
            pos, neg = o[o.avec_reponse], o[~o.avec_reponse]
            print(f"{s:5.2f}  {(pos.pred == pos.faq_id).mean():.3f}   {pos.pred.notna().mean():.3f}   {neg.pred.isna().mean():.3f}")


if __name__ == "__main__":
    main()