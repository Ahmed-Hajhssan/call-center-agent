"""Routeur WP3 : qualification (règles) -> RAG FAQ -> décision finale, sans LLM.

    texte (STT) ──► qualifier() ──┬─ nouveau_rdv   -> continuer_agent  (WP4 : identifier l'examen)
                                  ├─ rdv_existant  -> continuer_agent  (WP6 : agenda SQLite)
                                  ├─ info_generale -> RAG FAQ ─┬─ trouvé   -> reponse_directe
                                  │                            └─ sinon    -> transfert_humain (faq_sans_reponse)
                                  └─ autre_humain  -> transfert_humain (motif)
    Cas flou (deux branches plausibles, ou rien compris) -> question fermée à 4 choix (1 seule fois),
    puis transfert humain si ça ne s'éclaircit pas.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.nlu.faq_rag import FAQMatch, FAQRetriever
from src.nlu.qualification import (HUMAIN, INFO, NOUVEAU_RDV, RDV_EXISTANT,
                                   Qualification, qualifier)

REPONSE_DIRECTE = "reponse_directe"
CONTINUER_AGENT = "continuer_agent"
TRANSFERT_HUMAIN = "transfert_humain"
CLARIFIER = "clarifier"
SEUIL_FAQ_PREUVE_FAIBLE = 0.60

QUESTION_FERMEE = ("Souhaitez-vous prendre un nouveau rendez-vous, modifier ou annuler un rendez-vous "
                   "existant, ou obtenir une information générale ? Sinon, je vous passe un conseiller.")


@dataclass
class Decision:
    branche: str                 # branche finale (après RAG)
    action: str                  # reponse_directe | continuer_agent | transfert_humain | clarifier
    motif: str | None            # motif d'escalade ou de clarification
    reponse: str | None          # texte à dire (FAQ ou question fermée), sinon None
    faq_id: str | None
    a_confirmer: bool            # confiance STT moyenne : confirmer avant d'agir
    qualification: Qualification
    faq: FAQMatch | None = None

    def to_dict(self) -> dict:
        return {"branche": self.branche, "action": self.action, "motif": self.motif,
                "faq_id": self.faq_id, "a_confirmer": self.a_confirmer,
                "cues": self.qualification.cues, "confiance_regles": self.qualification.confiance,
                "score_faq": self.faq.score if self.faq else None}


class Router:
    def __init__(self, faq_path: str = "data/faq.csv"):
        self.faq = FAQRetriever(faq_path)

    def decider(self, texte: str, stt_confiance: float | None = None,
                clarifications_deja_posees: int = 0) -> Decision:
        q = qualifier(texte, stt_confiance)
        base = dict(a_confirmer=q.a_confirmer, qualification=q)

        if q.branche == HUMAIN and q.motif == "non_compris" and clarifications_deja_posees == 0:
            return Decision(HUMAIN, CLARIFIER, "non_compris", QUESTION_FERMEE, None, **base)
        if q.branche == HUMAIN:
            return Decision(HUMAIN, TRANSFERT_HUMAIN, q.motif, None, None, **base)

        if q.ambigu and clarifications_deja_posees == 0:
            return Decision(q.branche, CLARIFIER, "ambigu", QUESTION_FERMEE, None, **base)

        if q.branche == INFO:
            # peu de preuve que c'est une vraie question FAQ (confiance règles faible) -> seuil plus strict
            m = self.faq.search(texte, seuil=SEUIL_FAQ_PREUVE_FAIBLE if q.confiance < 0.6 else None)
            if m.accepte:
                return Decision(INFO, REPONSE_DIRECTE, None, m.reponse, m.faq_id, faq=m, **base)
            return Decision(HUMAIN, TRANSFERT_HUMAIN, "faq_sans_reponse", None, None, faq=m, **base)

        # nouveau_rdv / rdv_existant : la suite est gérée par le Bot (WP4) / l'agent (WP6)
        return Decision(q.branche, CONTINUER_AGENT, None, None, None, **base)


if __name__ == "__main__":
    r = Router()
    for t in ["Je voudrais une IRM du genou", "Vous êtes ouverts le samedi ?", "J'ai un pacemaker, je peux passer l'IRM ?",
              "Vous avez une salle de prière ?", "Mon rendez-vous, je veux pas l'annuler, plutôt prendre un autre"]:
        d = r.decider(t); print(f"{t!r}\n  -> {d.branche} / {d.action} / {d.motif} / {d.faq_id}")