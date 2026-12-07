"""Dialogue en TEXTE avec l'agent (sans audio) pour l'essayer et mesurer le LLM.

    python -m src.agent.chat                     # Ollama (qwen2.5:3b-instruct)
    python -m src.agent.chat --regles            # sans LLM (règles seules)
    python -m src.agent.chat --modele llama3.2:3b
"""
from __future__ import annotations

import argparse
import time

from src.agent.agenda import Agenda
from src.agent.dialogue import AgentVirtuel
from src.agent.llm_agent import AgentLLM, LLMRegles


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regles", action="store_true", help="faux LLM à règles (aucune dépendance)")
    ap.add_argument("--modele", default="qwen2.5:3b-instruct")
    ap.add_argument("--db", default=":memory:", help="fichier SQLite de l'agenda (défaut : en mémoire)")
    args = ap.parse_args()

    llm = LLMRegles() if args.regles else AgentLLM(args.modele)
    if not args.regles:
        err = llm.chauffer()
        print("[LLM prêt]" if not err else f"[LLM indisponible : {err}] -> règles seules")
    agent = AgentVirtuel(llm, Agenda(args.db))
    print("Dialogue de test (Ctrl+C ou ligne vide pour quitter).")
    while True:
        try:
            texte = input("\nPatient : ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not texte:
            break
        t0 = time.perf_counter()
        r = agent.tour(texte)
        print(f"Agent   : {r.texte}")
        print(f"          [{r.etape} | {r.source_reponse} | {r.action} | {time.perf_counter() - t0:.2f}s | "
              f"LLM valide={r.llm_valide}{' | ' + r.motif if r.motif else ''}]")
        if r.action != "continuer":
            print(f"\n--- fin de l'appel ({r.action}) --- rendez-vous : {agent.agenda.liste_rdv()}")
            agent.reinitialiser()
    print("Compteurs LLM :", llm.compteurs.to_dict())


if __name__ == "__main__":
    main()