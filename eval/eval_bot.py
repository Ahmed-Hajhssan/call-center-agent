"""Évaluation du Bot niveau 1 (WP4) sur data/phrases_patient.csv (branche nouveau_rdv).

    python eval/eval_bot.py                          # dev, gazetteer seul
    python eval/eval_bot.py --split train --details  # erreurs une par une
    python eval/eval_bot.py --split test             # à lancer UNE fois, config figée
    python eval/eval_bot.py --llm ollama --modele qwen2.5:3b-instruct   # gazetteer + LLM local
    python eval/eval_bot.py --grid                   # règle les seuils sur train, affiche dev

Classement de chaque phrase (les phrases de frustration, traitées par le WP5, sont exclues) :
    BON            le bot fait exactement ce qui est attendu (bon examen + bonne latéralité, ou bonne question)
    MAUVAIS ACCEPT le bot donne un examen alors que c'était faux ou ambigu  <- le plus grave
    DEMANDE EN TROP le bot pose une question alors que l'examen était clair (coût : une question de plus)
    MAUVAISE QUESTION bonne décision de demander, mais mauvaise précision (examen / latéralité)
"""
from __future__ import annotations

import argparse
import csv
import itertools
import sys
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.bot.bot_niveau1 import BotNiveau1, BotResult
from src.bot.confiance import AMBIGU, FAIBLE, LLM, Confusions, Seuils, decider
from src.bot.gazetteer import Gazetteer

BON, MAUVAIS_ACCEPT, EN_TROP, MAUVAISE_Q = "BON", "MAUVAIS ACCEPT", "DEMANDE EN TROP", "MAUVAISE QUESTION"


def degrader(phrase: str, p: float, rng) -> str:
    """Simule du bruit STT : chaque mot de 4+ lettres est abîmé avec la probabilité p
    (lettre supprimée, deux lettres inversées, lettre remplacée) ; un mot sur 12 de p est perdu."""
    mots = []
    for w in phrase.split():
        if len(w) >= 4 and rng.random() < p:
            i = rng.randrange(1, len(w) - 1)
            op = rng.choice(("del", "swap", "sub"))
            if op == "del":
                w = w[:i] + w[i + 1:]
            elif op == "swap":
                w = w[:i] + w[i + 1] + w[i] + w[i + 2:]
            else:
                w = w[:i] + rng.choice("aeiourstnl") + w[i + 1:]
        elif rng.random() < p / 12:
            continue
        mots.append(w)
    return " ".join(mots)


def charger(path: str, split: str) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["branche"] == "nouveau_rdv"]
    return [r for r in rows if split == "all" or r["split"] == split]


def classer(r: dict, res: BotResult) -> str | None:
    """None = phrase exclue (frustration -> WP5)."""
    if r["frustre"] == "1":
        return None
    gold_id, gold_prec = r["examen_id"], r["precision_requise"]
    donne_un_examen = res.statut == "identifie" and res.examen_id is not None   # une question de latéralité n'est pas un « accept »
    if r["action_attendue"] == "continuer_agent":
        if res.statut == "identifie" and res.examen_id == gold_id:
            gold_lat = r["lateralite"] or None
            return BON if (res.lateralite == gold_lat or gold_lat is None) else MAUVAIS_ACCEPT
        return MAUVAIS_ACCEPT if donne_un_examen else EN_TROP
    # gold = clarifier
    if gold_prec == "lateralite":
        if res.precision == "lateralite" and res.examen_id == gold_id:
            return BON
        if res.statut == "identifie":
            return MAUVAIS_ACCEPT
        return MAUVAISE_Q
    # clarifier sur l'examen (ambigu ou incomplet) : ne surtout pas deviner
    if donne_un_examen:
        return MAUVAIS_ACCEPT
    return BON if res.precision in {"examen", "modalite", "non_compris"} else MAUVAISE_Q


def evaluer(bot: BotNiveau1, rows: list[dict]) -> dict:
    cnt, details, llm, lat_total, lat_ok = Counter(), [], 0, 0, 0
    zones, rappel_k, cible_k, t_tot = Counter(), 0, 0, 0.0
    cand_recall_n, cand_recall_ok = 0, 0
    for r in rows:
        t0 = time.perf_counter()
        res = bot.identifier(r["phrase"])
        t_tot += time.perf_counter() - t0
        k = classer(r, res)
        if k is None:
            cnt["exclues (frustration)"] += 1
            continue
        cnt[k] += 1
        zones[res.zone] += 1
        llm += res.llm_appele
        if res.zone == LLM and r["examen_id"]:               # le LLM aurait-il pu trouver la bonne réponse ?
            cible_k += 1
            rappel_k += any(c["id"] == r["examen_id"] for c in res.candidats)
        if r["candidats"] and res.candidats:                 # phrases ambiguës : les bons candidats sont-ils proposés ?
            gold = set(r["candidats"].split("|"))
            cand_recall_n += 1
            cand_recall_ok += gold <= {c["id"] for c in res.candidats}
        if k != BON:
            details.append((k, r, res))
    n = sum(v for key, v in cnt.items() if key in {BON, MAUVAIS_ACCEPT, EN_TROP, MAUVAISE_Q})
    return {"n": n, "cnt": cnt, "llm": llm, "zones": zones, "details": details, "rappel_llm": (rappel_k, cible_k),
            "rappel_cand": (cand_recall_ok, cand_recall_n), "ms_par_phrase": 1000 * t_tot / max(1, len(rows))}


def afficher(titre: str, m: dict, details: bool) -> None:
    n, c = m["n"], m["cnt"]
    pct = lambda x: f"{100 * x / n:5.1f} %" if n else "  n/a"
    print(f"\n=== {titre} — {n} phrases (+ {c['exclues (frustration)']} frustration exclues) ===")
    for k in (BON, MAUVAIS_ACCEPT, EN_TROP, MAUVAISE_Q):
        print(f"  {k:<18} {c[k]:4d}  {pct(c[k])}")
    print(f"  zones de décision : { {z: v for z, v in sorted(m['zones'].items())} }")
    print(f"  appels LLM : {m['llm']} ({pct(m['llm'])})  |  zone LLM : le bon examen est dans les candidats "
          f"{m['rappel_llm'][0]}/{m['rappel_llm'][1]} fois (plafond du LLM)")
    print(f"  phrases ambiguës : bons candidats proposés {m['rappel_cand'][0]}/{m['rappel_cand'][1]}"
          f"  |  {m['ms_par_phrase']:.1f} ms/phrase (hors LLM)")
    if details:
        for k, r, res in m["details"]:
            print(f"\n  [{k}] {r['id']} ({r['split']}, {r['difficulte']}/{r['bruit'] or '-'})  « {r['phrase']} »")
            print(f"      attendu : {r['action_attendue']} {r['examen_id'] or r['candidats'] or '-'} "
                  f"lat={r['lateralite'] or '-'} prec={r['precision_requise'] or '-'}")
            print(f"      obtenu  : {res.action} {res.examen_id or '-'} lat={res.lateralite or '-'} "
                  f"prec={res.precision or '-'} [{res.zone} {res.confiance:.2f}] "
                  f"{[c['id'] for c in res.candidats][:5]}")


def objectif(m: dict) -> float:
    """Coût réglé sur train : un mauvais accept coûte 5, une question en trop 0.5, un appel LLM 0.1."""
    c = m["cnt"]
    return (c[BON] - 5 * c[MAUVAIS_ACCEPT] - 0.5 * c[EN_TROP] - 0.5 * c[MAUVAISE_Q] - 0.1 * m["llm"]) / max(1, m["n"])


def grille(path: str) -> Seuils:
    """Règle les seuils sur TRAIN seulement. À égalité (à 0.005 près) on garde la config la plus prudente."""
    train, dev = charger(path, "train"), charger(path, "dev")
    conf = Confusions()
    essais = []
    for fmc, fg in itertools.product((0.85, 0.90), (0.92, 0.96)):
        gaz = Gazetteer(facteur_mot_cle=fmc, facteur_groupe=fg)
        for haut, bas, marge, mconf in itertools.product((0.60, 0.70, 0.80), (0.30, 0.40, 0.50),
                                                         (0.04, 0.07, 0.10), (0.08, 0.12, 0.16)):
            s = Seuils(haut=haut, bas=bas, marge=marge, marge_confusable=mconf)
            m = evaluer(BotNiveau1(gaz, conf, None, s), train)
            essais.append((objectif(m), fmc, fg, s, m))
    top = max(e[0] for e in essais)
    ex_aequo = [e for e in essais if e[0] >= top - 0.005]
    o, fmc, fg, s, m = max(ex_aequo, key=lambda e: (e[3].haut, e[3].marge, e[3].marge_confusable, e[3].bas))
    print(f"{len(essais)} configs testées sur TRAIN ; {len(ex_aequo)} à égalité avec le meilleur ({top:.3f}).")
    print(f"Choix prudent : --fmc {fmc} --fg {fg} --haut {s.haut} --bas {s.bas} --marge {s.marge} "
          f"--marge_confusable {s.marge_confusable}")
    afficher("train", m, False)
    afficher("dev (jamais vu par la grille)",
             evaluer(BotNiveau1(Gazetteer(facteur_mot_cle=fmc, facteur_groupe=fg), conf, None, s), dev), False)
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fichier", default="data/phrases_patient.csv")
    ap.add_argument("--split", default="dev", choices=["train", "dev", "test", "all"])
    ap.add_argument("--llm", default="none", choices=["none", "ollama"])
    ap.add_argument("--modele", default="qwen2.5:3b-instruct")
    ap.add_argument("--details", action="store_true")
    ap.add_argument("--bruit", type=float, default=0.0, help="proba d'abîmer chaque mot (simule le bruit STT)")
    ap.add_argument("--graine", type=int, default=0)
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--fmc", type=float, default=None, help="facteur mot-clé du gazetteer")
    ap.add_argument("--fg", type=float, default=None, help="facteur groupe du gazetteer")
    for champ, defaut in vars(Seuils()).items():
        ap.add_argument(f"--{champ}", type=type(defaut), default=defaut)
    args = ap.parse_args()

    if args.grid:
        grille(args.fichier)
        return
    seuils = Seuils(**{c: getattr(args, c) for c in vars(Seuils())})
    gaz = Gazetteer(**{k: v for k, v in (("facteur_mot_cle", args.fmc), ("facteur_groupe", args.fg)) if v})
    llm = None
    if args.llm == "ollama":
        from src.bot.llm_fallback import OllamaFallback
        llm = OllamaFallback(args.modele, cache_path=None)
        print(f"[chargement du modèle {args.modele}...]", flush=True)
        err = llm.chauffer()
        if err:
            print(f"ATTENTION : le LLM ne répond pas ({err}). Le résultat ne vaudra pas « avec LLM ».")
        else:
            print(f"[modèle prêt en {llm.temps_chargement_s:.1f}s]")
    bot = BotNiveau1(gaz, Confusions(), llm, seuils)
    rows = charger(args.fichier, args.split)
    if args.bruit:
        import random
        rng = random.Random(args.graine)
        rows = [dict(r, phrase=degrader(r["phrase"], args.bruit, rng)) for r in rows]
    m = evaluer(bot, rows)
    bruit = f", bruit={args.bruit}" if args.bruit else ""
    afficher(f"{args.split}{' + LLM ' + args.modele if llm else ' (gazetteer seul)'}{bruit}", m, args.details)
    if llm:
        print(f"  compteurs LLM : {llm.compteurs.to_dict()}")


if __name__ == "__main__":
    main()