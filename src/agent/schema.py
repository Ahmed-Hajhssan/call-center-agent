"""Contrat de sortie du LLM de l'agent (WP6) : un JSON par tour, validé par le code."""
from __future__ import annotations

from dataclasses import dataclass

SENTIMENTS = ("neutre", "mecontent", "frustre")
INTENTIONS = ("rdv", "question", "medical", "humain", "autre")
OUI_NON = ("oui", "non")

JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "examen": {"type": ["string", "null"]},                       # l'examen dit par le patient, en mots
        "lateralite": {"enum": ["D", "G", "B", None]},
        "oui_non": {"enum": ["oui", "non", None]},                    # réponse à la question posée
        "jour": {"type": ["string", "null"]},                         # « jeudi », « demain », « 12 décembre »
        "plage": {"enum": ["matin", "apres_midi", None]},
        "heure": {"type": ["string", "null"]},                        # « 10:00 »
        "choix": {"enum": [1, 2, 3, None]},                           # « le premier » = 1
        "nom": {"type": ["string", "null"]},
        "prenom": {"type": ["string", "null"]},
        "telephone": {"type": ["string", "null"]},
        "sentiment": {"enum": list(SENTIMENTS)},
        "intention": {"enum": list(INTENTIONS)},
        "reponse": {"type": "string"},
    },
    "required": ["sentiment", "intention", "reponse"],
}


@dataclass
class SortieLLM:
    examen: str | None = None
    lateralite: str | None = None
    oui_non: str | None = None
    jour: str | None = None
    plage: str | None = None
    heure: str | None = None
    choix: int | None = None
    nom: str | None = None
    prenom: str | None = None
    telephone: str | None = None
    sentiment: str = "neutre"
    intention: str = "rdv"
    reponse: str = ""
    valide: bool = True             # False : sortie de secours (JSON invalide ou LLM indisponible)
    erreur: str | None = None

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in ("examen", "lateralite", "oui_non", "jour", "plage", "heure", "choix",
                                               "nom", "prenom", "telephone", "sentiment", "intention", "reponse")}


def _texte(v) -> str | None:
    if v is None:
        return None
    v = str(v).strip()
    return v or None


def valider(brut) -> SortieLLM:
    """Valide un dict venant du LLM ; toute valeur hors contrat est ramenée à None (jamais d'exception)."""
    if not isinstance(brut, dict):
        return SortieLLM(valide=False, erreur="sortie non JSON")
    s = SortieLLM()
    s.examen = _texte(brut.get("examen"))
    s.lateralite = brut.get("lateralite") if brut.get("lateralite") in ("D", "G", "B") else None
    s.oui_non = brut.get("oui_non") if brut.get("oui_non") in OUI_NON else None
    s.jour, s.heure = _texte(brut.get("jour")), _texte(brut.get("heure"))
    s.plage = brut.get("plage") if brut.get("plage") in ("matin", "apres_midi") else None
    s.choix = brut.get("choix") if brut.get("choix") in (1, 2, 3) else None
    s.nom, s.prenom, s.telephone = _texte(brut.get("nom")), _texte(brut.get("prenom")), _texte(brut.get("telephone"))
    s.sentiment = brut.get("sentiment") if brut.get("sentiment") in SENTIMENTS else "neutre"
    s.intention = brut.get("intention") if brut.get("intention") in INTENTIONS else "rdv"
    s.reponse = (_texte(brut.get("reponse")) or "")[:240]
    return s