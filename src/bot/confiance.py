"""Confiance du Bot niveau 1 : confusions du catalogue + choix de la zone de décision.

Quatre zones, décidées sur le score du meilleur candidat (s1) et sa marge sur le suivant :

    s1 < bas                         -> FAIBLE  : pas assez de preuve -> question ouverte
    marge < marge requise            -> AMBIGU  : plusieurs examens aussi plausibles -> question fermée
    s1 >= haut                       -> ACCEPTE : examen identifié sans LLM
    sinon                            -> LLM     : le gazetteer hésite -> LLM en secours (candidats seulement)

Un LLM ne peut pas départager deux examens que la demande ne distingue pas (« IRM de la colonne ») :
les ex æquo vont donc directement en clarification, jamais au LLM. Le LLM sert quand le texte est
bruité (le gazetteer comprend à moitié), pas quand la demande est floue.

`confusions.csv` durcit la marge exigée quand le 2e candidat est un vrai concurrent confondable
(région voisine, même région dans une autre modalité). Les paires « avec/sans injection » et
« variante technique » ne bloquent pas : l'examen de base est retenu et un drapeau est levé pour que
l'agent (WP6) pose la question.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field

from src.bot.gazetteer import Candidat

ACCEPTE, AMBIGU, LLM, FAIBLE = "accepte", "ambigu", "llm", "faible"

TYPES_BLOQUANTS = {"region_voisine_meme_modalite", "meme_region_autre_modalite"}
TYPE_INJECTION = "avec_sans_injection"
TYPE_VARIANTE = "variante_technique"


@dataclass(frozen=True)
class Seuils:
    haut: float = 0.70               # >= : accepté sans LLM
    bas: float = 0.50                # <  : trop faible, on demande
    marge: float = 0.05              # écart minimal avec le 2e candidat
    marge_confusable: float = 0.10   # écart exigé si le 2e est une confusion connue
    plancher_llm: float = 0.30       # un candidat sous ce score n'est jamais soumis au LLM
    k_llm: int = 4                   # nb de candidats montrés au LLM
    ratio_concurrent: float = 0.70   # un 2e est « concurrent » s'il fait >= 70 % du score du 1er


class Confusions:
    def __init__(self, path: str = "data/confusions.csv"):
        self.paires: dict[frozenset, str] = {}
        self.regles: dict[frozenset, str] = {}
        with open(path, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                cle = frozenset((r["id_a"], r["id_b"]))
                self.paires[cle] = r["type"]
                self.regles[cle] = r["regle_attendue"]

    def type(self, a: str, b: str) -> str | None:
        return self.paires.get(frozenset((a, b)))

    def voisins(self, exam_id: str, type_: str) -> list[str]:
        return [next(iter(k - {exam_id})) for k, t in self.paires.items() if t == type_ and exam_id in k]


@dataclass
class Verdict:
    zone: str
    meilleur: Candidat | None
    proches: list = field(default_factory=list)   # candidats à poser au patient ou au LLM
    marge: float = 0.0
    confusion: str | None = None                  # type de confusion entre le 1er et le 2e


def decider(cands: list[Candidat], conf: Confusions, s: Seuils = Seuils()) -> Verdict:
    if not cands:
        return Verdict(FAIBLE, None)
    c1 = cands[0]
    s2 = cands[1].score if len(cands) > 1 else 0.0
    marge = c1.score - s2
    type_conf = None
    if len(cands) > 1 and s2 >= s.ratio_concurrent * c1.score:
        type_conf = conf.type(c1.examen.id, cands[1].examen.id)
    marge_req = s.marge_confusable if type_conf in TYPES_BLOQUANTS else s.marge

    if c1.score < s.bas:
        return Verdict(FAIBLE, c1, [c for c in cands[:s.k_llm]], marge, type_conf)
    if marge < marge_req - 1e-9:
        proches = [c for c in cands if c.score >= c1.score - max(marge_req, s.marge) - 1e-9][:5]
        return Verdict(AMBIGU, c1, proches, marge, type_conf)
    if c1.score >= s.haut:
        return Verdict(ACCEPTE, c1, [c1], marge, type_conf)
    proches = [c for c in cands[:s.k_llm] if c.score >= s.plancher_llm]
    return Verdict(LLM, c1, proches, marge, type_conf)