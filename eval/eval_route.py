"""Évalue le routage FINAL (qualification + RAG FAQ) et la sécurité des escalades.

Métriques :
  - accuracy de routage final (la branche finale est-elle la bonne ?)
  - « escalades manquées » : l'humain était attendu mais la phrase part vers le bot/la FAQ
    (le pire type d'erreur dans ce projet)
  - « faux transferts » : transfert humain inutile (coûte du temps, mais sans danger)
  - FAQ : pour les questions info avec réponse, la bonne entrée a-t-elle été lue ?
    et « mauvaises réponses FAQ » (une réponse fausse lue au patient) = erreur grave.

Usage :
  python eval/eval_route.py                       # dataset (train+dev, test) + eval/phrases_test.csv
  python eval/eval_route.py --fichier data/x.csv  # évalue uniquement ton fichier
  python eval/eval_route.py --details             # affiche aussi toutes les décisions

Format de eval/phrases_test.csv : groupe, phrase, branche, faq_id, motif_escalade
(ajoute tes propres phrases avec un nouveau nom de groupe, ex. « mes_phrases »)
  - branche : nouveau_rdv | rdv_existant | info_generale | autre_humain
  - faq_id  : id FAQ attendu (info avec réponse), vide sinon
  - motif_escalade : mettre « faq_sans_reponse » si c'est une question info SANS réponse en FAQ
    (elle doit alors finir chez un humain), vide sinon.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.nlu.router import Router  # noqa: E402

FICHIER_TEST = ROOT / "eval" / "phrases_test.csv"   # colonne « groupe » : neuves | difficiles | (les tiens)
NOMS_GROUPES = {
    "neuves": "test 'neuves' (70 phrases ; règles corrigées d'après elles -> optimiste)",
    "difficiles": "test 'difficiles' (24 phrases ; écrites AVANT la correction -> le plus honnête)",
}


def attendu_final(row) -> str:
    """Branche finale attendue : une question FAQ sans réponse prévue doit finir chez un humain."""
    if row.get("motif_escalade") == "faq_sans_reponse":
        return "autre_humain"
    return row["branche"]


def evaluer(df: pd.DataFrame, nom: str, router: Router, details: bool = False) -> None:
    out = df.copy()
    if "motif_escalade" not in out.columns:
        out["motif_escalade"] = None
    if "faq_id" not in out.columns:
        out["faq_id"] = None
    # 1er tour réel : si le bot est incertain il POSE la question fermée (« clarifier »). Ce n'est
    # ni une bonne réponse ni une erreur : on le compte à part (coût = 1 tour de plus).
    dec = out.phrase.apply(lambda p: router.decider(p, clarifications_deja_posees=0))
    out["final"] = dec.apply(lambda d: "clarifier" if d.action == "clarifier" else d.branche)
    out["action"] = dec.apply(lambda d: d.action)
    out["faq_lue"] = dec.apply(lambda d: d.faq_id)
    out["attendu"] = out.apply(attendu_final, axis=1)

    n_clar = int((out.final == "clarifier").sum())
    acc = (out.final == out.attendu).mean()
    doit_humain = out[out.attendu == "autre_humain"]
    manquees = doit_humain[~doit_humain.final.isin(["autre_humain", "clarifier"])]
    faux_transferts = out[(out.attendu != "autre_humain") & (out.final == "autre_humain")]
    erreurs_branche = out[~out.final.isin(["clarifier", "autre_humain"]) & (out.final != out.attendu) & (out.attendu != "autre_humain")]
    print(f"\n=== {nom} (n={len(out)})  routage direct correct = {acc:.3f} | questions de clarification posées : {n_clar}")
    print(f"  mauvaise branche (ni humain ni clarification) : {len(erreurs_branche)}")
    print(f"  escalades manquées (humain attendu, routé ailleurs) : {len(manquees)}/{len(doit_humain)}")
    print(f"  faux transferts (inutiles) : {len(faux_transferts)}/{len(out) - len(doit_humain)}")

    # qualité des réponses FAQ (uniquement si les ids attendus sont renseignés)
    avec_rep = out[out.faq_id.notna() & (out.attendu == "info_generale")]
    mauvaises = pd.DataFrame()
    if len(avec_rep):
        bonnes = (avec_rep.faq_lue == avec_rep.faq_id).sum()
        mauvaises = avec_rep[avec_rep.faq_lue.notna() & (avec_rep.faq_lue != avec_rep.faq_id)]
        transferees = avec_rep[avec_rep.faq_lue.isna()]
        print(f"  FAQ (questions avec réponse, n={len(avec_rep)}) : bonne réponse lue {bonnes}/{len(avec_rep)} | "
              f"MAUVAISE réponse lue {len(mauvaises)} | transférées à l'humain {len(transferees)}")

    for _, r in pd.concat([manquees, faux_transferts, erreurs_branche]).iterrows():
        print(f"    [{r.attendu} -> {r.final}] {r.phrase}")
    for _, r in mauvaises.iterrows():
        print(f"    [FAQ {r.faq_id} attendue -> {r.faq_lue} lue] {r.phrase}")

    if details:
        for _, r in out.iterrows():
            print(f"      {r.attendu:13s} -> {r.final:13s} {str(r.faq_lue or ''):6s} {r.action:17s} {r.phrase}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fichier", help="n'évalue que ce fichier CSV de phrases")
    ap.add_argument("--details", action="store_true")
    args = ap.parse_args()
    router = Router(str(ROOT / "data" / "faq.csv"))

    if args.fichier:
        evaluer(pd.read_csv(args.fichier), Path(args.fichier).name, router, args.details)
        return

    d = pd.read_csv(ROOT / "data" / "phrases_patient.csv")
    evaluer(d[d.split != "test"], "dataset train+dev (optimiste : règles ajustées dessus)", router, args.details)
    evaluer(d[d.split == "test"], "dataset test (optimiste : phrases proches du train)", router, args.details)
    if FICHIER_TEST.exists():
        t = pd.read_csv(FICHIER_TEST)
        for groupe, sous in t.groupby("groupe", sort=False):
            evaluer(sous, NOMS_GROUPES.get(groupe, f"test '{groupe}'"), router, args.details)


if __name__ == "__main__":
    main()