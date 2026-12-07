"""Évaluation de l'agent WP6 sur des dialogues scriptés (texte).

Mesures : rendez-vous menés à terme, bonne issue (rdv / transfert attendu), appels LLM par tour, jetons,
latence par tour, part des réponses écrites par le LLM, taux de clarification et d'escalade.

    python eval/eval_agent.py                    # faux LLM à règles (hors ligne)
    python eval/eval_agent.py --llm ollama       # vrai LLM local
    python eval/eval_agent.py --llm ollama --details
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agent.agenda import Agenda
from src.agent.dialogue import AgentVirtuel
from src.agent.llm_agent import AgentLLM, LLMRegles

LUNDI = date(2026, 12, 7)

# (nom, phrases du patient, issue attendue : "rdv" | motif de transfert)
SCENARIOS = [
    ("normal_genou", ["Bonjour, je voudrais une IRM du genou.", "Le gauche.", "Non, rien de tout ça.", "Plutôt jeudi matin.",
                      "Non, plutôt vendredi.", "10 heures.", "Ben Salah Sami, 20 11 22 33.", "Oui, c'est bon."], "rdv"),
    ("tout_d_un_coup", ["Je voudrais une IRM du genou gauche jeudi matin.", "Non.", "Le premier.", "Trabelsi Leila 55 44 33 22",
                        "Oui."], "rdv"),
    ("echographie_grossesse", ["Une échographie abdominale s'il vous plaît.", "Non pas du tout.", "Mardi après-midi.",
                               "Le deuxième.", "Gharbi Amine, 98 76 54 32.", "Oui, confirmé."], "rdv"),
    ("scanner_thorax", ["Je veux un scanner du thorax.", "Le premier.", "Non.", "Non.", "Demain.", "Le dernier.", "Hamdi Salma 71 22 33 44", "Oui"], "rdv"),
    ("securite_positive", ["IRM du genou droit.", "Oui, j'ai un stimulateur cardiaque."], "securite_positive"),
    ("securite_floue", ["IRM du genou droit.", "Je ne sais pas trop.", "Peut-être."], "ambiguite"),
    ("demande_humain", ["Bonjour, je voudrais parler à un humain."], "demande_humain"),
    ("frustration", ["IRM du genou.", "Vous ne comprenez rien, c'est nul !"], "frustration"),
    ("question_medicale", ["J'ai de la fièvre, c'est grave ?"], "hors_perimetre_medical"),
    ("changement_d_avis", ["IRM du genou gauche.", "Non.", "Jeudi.", "Le premier.", "Ben Ali Sara 20 33 44 55", "Non, finalement mardi.",
                           "Le premier.", "Oui."], "rdv"),
]


def jouer(nom, phrases, attendu, llm, details):
    agent = AgentVirtuel(llm, Agenda(aujourdhui=LUNDI))
    avant = llm.compteurs.appels
    tours = clarifs = llm_ecrit = 0
    lat, issue = [], None
    for p in phrases:
        t0 = time.perf_counter()
        r = agent.tour(p)
        lat.append(time.perf_counter() - t0)
        tours += 1
        clarifs += r.action == "continuer" and r.etape in ("examen", "cote")
        llm_ecrit += r.source_reponse == "llm"
        if details:
            print(f"    P: {p}\n    A[{r.etape}/{r.source_reponse}]: {r.texte}")
        if r.action != "continuer":
            issue = "rdv" if r.action == "fin" else r.motif
            break
    ok = issue == attendu and (attendu != "rdv" or len(agent.agenda.liste_rdv()) == 1)
    return dict(nom=nom, ok=ok, issue=issue, attendu=attendu, tours=tours, appels=llm.compteurs.appels - avant,
                lat=lat, clarifs=clarifs, llm_ecrit=llm_ecrit, transfert=issue not in (None, "rdv"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", choices=["regles", "ollama"], default="regles")
    ap.add_argument("--modele", default="qwen2.5:3b-instruct")
    ap.add_argument("--details", action="store_true")
    args = ap.parse_args()
    if args.llm == "ollama":
        llm = AgentLLM(args.modele)
        err = llm.chauffer()
        print(f"[modèle prêt en {llm.temps_chargement_s:.1f}s]" if not err else f"ATTENTION : LLM indisponible ({err})")
    else:
        llm = LLMRegles()

    res = []
    for nom, phrases, attendu in SCENARIOS:
        if args.details:
            print(f"\n== {nom}")
        res.append(jouer(nom, phrases, attendu, llm, args.details))

    print(f"\n=== agent WP6 — {args.llm}{' ' + args.modele if args.llm == 'ollama' else ''} — {len(res)} dialogues ===")
    for r in res:
        print(f"  {'OK ' if r['ok'] else 'ECHEC'} {r['nom']:<24} issue={r['issue']} (attendu {r['attendu']}) tours={r['tours']}")
    ok = sum(r["ok"] for r in res)
    tours = sum(r["tours"] for r in res)
    lats = sorted(x for r in res for x in r["lat"])
    rdv_att = [r for r in res if r["attendu"] == "rdv"]
    print(f"\n  dialogues réussis        : {ok}/{len(res)}")
    print(f"  rdv menés à terme        : {sum(r['ok'] for r in rdv_att)}/{len(rdv_att)}")
    print(f"  transferts corrects      : {sum(r['ok'] for r in res if r['attendu'] != 'rdv')}/{len(res) - len(rdv_att)}")
    print(f"  appels LLM / tour        : {sum(r['appels'] for r in res) / tours:.2f}   (cible : 1)")
    print(f"  réponses écrites par LLM : {sum(r['llm_ecrit'] for r in res)}/{tours}")
    print(f"  taux de clarification    : {sum(r['clarifs'] for r in res) / tours:.0%} des tours")
    print(f"  taux d'escalade          : {sum(r['transfert'] for r in res) / len(res):.0%} des dialogues")
    print(f"  latence agent / tour     : médiane {lats[len(lats) // 2]:.2f}s, max {lats[-1]:.2f}s (hors STT et TTS)")
    print(f"  compteurs LLM            : {llm.compteurs.to_dict()}")


if __name__ == "__main__":
    main()