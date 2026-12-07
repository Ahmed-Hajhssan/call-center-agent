"""Dates et heures dites par le patient -> valeurs exactes (jour de la semaine, demain, 12 décembre, 10 h 30...)."""
from __future__ import annotations

import re
from datetime import date, timedelta

from src.agent.agenda import JOURS_FR
from src.nlu.qualification import normaliser

MOIS = ["janvier", "fevrier", "mars", "avril", "mai", "juin", "juillet", "aout", "septembre", "octobre",
        "novembre", "decembre"]


def resoudre_jour(valeur: str | None, aujourdhui: date) -> date | None:
    """« jeudi », « demain », « le 12 décembre », « 2026-12-10 »... -> date future, sinon None."""
    if not valeur:
        return None
    t = normaliser(str(valeur))
    m = re.search(r"\b(\d{4}) (\d{2}) (\d{2})\b", t)
    if m:
        try:
            return date(int(m[1]), int(m[2]), int(m[3]))
        except ValueError:
            return None
    if "apres demain" in t:
        return aujourdhui + timedelta(days=2)
    if re.search(r"\bdemain\b", t):
        return aujourdhui + timedelta(days=1)
    for i, mois in enumerate(MOIS, 1):
        m = re.search(rf"\b(\d{{1,2}}) {mois}\b", t)
        if m:
            try:
                d = date(aujourdhui.year, i, int(m[1]))
            except ValueError:
                return None
            return d if d > aujourdhui else date(aujourdhui.year + 1, i, int(m[1]))
    for i, nom in enumerate(JOURS_FR):
        if re.search(rf"\b{nom}\b", t):
            delta = (i - aujourdhui.weekday()) % 7 or 7
            if "prochain" in t and delta < 7:
                delta += 7 if delta <= 2 else 0
            return aujourdhui + timedelta(days=delta)
    return None


def trouver_heure(texte: str | None) -> tuple[int, int] | None:
    """« 10 heures », « 10h30 », « à 14 h » -> (10, 0)."""
    if not texte:
        return None
    t = normaliser(str(texte))
    m = re.search(r"\b(\d{1,2}) ?(?:h|heures?|:) ?(\d{2})?\b", t)
    if not m:
        m = re.fullmatch(r"(\d{1,2}) (\d{2})", t)
    if not m:
        return None
    h, mn = int(m[1]), int(m[2] or 0)
    return (h, mn) if 0 <= h < 24 and 0 <= mn < 60 else None


def trouver_plage(texte: str | None) -> str | None:
    t = normaliser(texte or "")
    if re.search(r"\bmatin\b", t):
        return "matin"
    if re.search(r"\b(apres midi|apres-midi|aprem)\b", t):
        return "apres_midi"
    return None

# Numéro de téléphone dicté : « vingt douze trente-trois vingt et un » -> 20123321.
# Whisper écrit parfois les nombres en lettres, parfois en chiffres, et perd parfois un morceau (« 22 33 21 »).
# On ne fait confiance qu'à une suite CONTIGUË de mots-nombres/chiffres ; l'appelant exige exactement 8 chiffres
# (le « un » d'un article, comme dans « j'ai un problème », forme une suite trop courte et est ignoré).
# ---------------------------------------------------------------------------------------------- #
UNITES = {"zero": 0, "un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5, "six": 6, "sept": 7,
          "huit": 8, "neuf": 9}
ADOS = {"dix": 10, "onze": 11, "douze": 12, "treize": 13, "quatorze": 14, "quinze": 15, "seize": 16}
DIZAINES = {"vingt": 20, "trente": 30, "quarante": 40, "cinquante": 50, "soixante": 60}


def _apres_dizaine(tok: list[str], j: int, base: int) -> tuple[int, int]:
    """Complète une dizaine (20, 60, 80...) avec ce qui suit ; renvoie (valeur, indice suivant)."""
    if j < len(tok):
        if base < 80 and tok[j] == "et" and j + 1 < len(tok) and tok[j + 1] in ("un", "onze"):
            return base + UNITES.get(tok[j + 1], 11 if tok[j + 1] == "onze" else 0), j + 2
        if base in (60, 80) and tok[j] == "dix":                              # soixante-dix-sept, quatre-vingt-dix-neuf
            if j + 1 < len(tok) and tok[j + 1] in ("sept", "huit", "neuf"):
                return base + 10 + UNITES[tok[j + 1]], j + 2
            return base + 10, j + 1
        if base in (60, 80) and tok[j] in ADOS:
            return base + ADOS[tok[j]], j + 1
        if tok[j] in UNITES and UNITES[tok[j]] > 0:
            return base + UNITES[tok[j]], j + 1
    return base, j


def _lire(tok: list[str], i: int) -> tuple[str, int] | None:
    t = tok[i]
    if re.fullmatch(r"\d+", t):
        return t, i + 1
    if t == "quatre" and i + 1 < len(tok) and tok[i + 1] in ("vingt", "vingts"):
        v, j = _apres_dizaine(tok, i + 2, 80)
        return str(v), j
    if t in DIZAINES:
        v, j = _apres_dizaine(tok, i + 1, DIZAINES[t])
        return str(v), j
    if t == "dix" and i + 1 < len(tok) and tok[i + 1] in ("sept", "huit", "neuf"):
        return str(10 + UNITES[tok[i + 1]]), i + 2
    if t in ADOS:
        return str(ADOS[t]), i + 1
    if t in UNITES:
        return str(UNITES[t]), i + 1
    return None


def chiffres_dictes(texte: str) -> str:
    """Plus longue suite contiguë de nombres (en chiffres ou en lettres), concaténée. '' si aucune."""
    tok = normaliser(texte).split()
    meilleur, courant, i = "", "", 0
    while i < len(tok):
        r = _lire(tok, i)
        if r is None:
            courant, i = "", i + 1
            continue
        courant += r[0]
        i = r[1]
        if len(courant) > len(meilleur):
            meilleur = courant
    return meilleur