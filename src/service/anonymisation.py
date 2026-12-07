"""Masquage des données personnelles avant toute écriture dans un journal (WP7).

    masquer("Je m'appelle Amal Balti, mon numéro est le 55 14 36 27", noms=["Amal", "Balti"])
    -> ("Je m'appelle <NOM> <NOM>, mon numéro est le <TEL>", 3)

Cinq familles sont masquées : téléphone (chiffres ou dicté en mots), nom et prénom, date de naissance, identifiant
(« H102197 »), e-mail. Les noms sont masqués de deux façons : (1) les noms que l'agent a lui-même retenus pendant
l'appel (fiche et rendez-vous retrouvé), (2) les mots qui suivent « je m'appelle », « mon nom est », « au nom de »,
au cas où Whisper aurait écrit le nom autrement (« Balty »). Le masquage est volontairement prudent : mieux vaut
masquer un mot de trop qu'en laisser passer un.
"""
from __future__ import annotations

import re

_NB = (r"(?:z[ée]ro|une?|deux|trois|quatre|cinq|six|sept|huit|neuf|dix|onze|douze|treize|quatorze|quinze|seize|"
       r"vingts?|trente|quarante|cinquante|soixante|septante|octante|huitante|nonante|cent)")
_SEP = r"[\s,.\-]+(?:et[\s,.\-]+)?"
# 4 nombres dictés ou plus à la suite (« cinquante-cinq, quatorze, trente-six, vingt-sept ») : un numéro de téléphone
RE_TEL_DICTE = re.compile(rf"\b{_NB}(?:{_SEP}{_NB}){{3,}}\b", re.IGNORECASE)
RE_TEL_CHIFFRES = re.compile(r"(?<![\w/])\+?\d(?:[\s.\-]?\d){5,}(?![\w/])")        # 6 chiffres ou plus
RE_DATE = re.compile(r"\b\d{1,2}[/.\-]\d{1,2}[/.\-]\d{2,4}\b")                      # 14/03/1985
RE_ID = re.compile(r"\b[A-Za-z]{1,3}\d{4,}\b")                                      # H102197
RE_EMAIL = re.compile(r"[\w.+\-]+@[\w\-]+\.[\w.\-]+")
RE_DECLENCHEUR = re.compile(r"\b(?:je m['’ ]?appelle|je me nomme|mon nom (?:est|c['’]est)|mon pr[ée]nom (?:est|c['’]est)|"
                            r"au nom de)\s+", re.IGNORECASE)
RE_MOT = re.compile(r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'’\-]*")
MOTS_ARRET = frozenset("mon ma mes numero numéro et je c le la les de d du des est telephone téléphone voici svp merci "
                       "bonjour au pour un une sil s'il vous plait plaît ok oui non".split())


def _masquer_declencheurs(texte: str) -> tuple[str, int]:
    """« je m'appelle Amal Balti » -> « je m'appelle <NOM> <NOM> » : jusqu'à 3 mots, séparés par des espaces simples."""
    sortie, pos, n = [], 0, 0
    for m in RE_DECLENCHEUR.finditer(texte):
        if m.start() < pos:
            continue
        sortie.append(texte[pos:m.end()])
        pos = m.end()
        mots = 0
        while mots < 3:
            w = RE_MOT.match(texte, pos)
            if not w or w.group(0).lower() in MOTS_ARRET:
                break
            sortie.append("<NOM>")
            pos, mots, n = w.end(), mots + 1, n + 1
            if texte[pos:pos + 1] == " ":
                sortie.append(" ")
                pos += 1
            else:
                break
    sortie.append(texte[pos:])
    return "".join(sortie), n


def mots_de_nom(*valeurs) -> set[str]:
    """Découpe « Amal », « Ben Ali » en mots à masquer (2 lettres ou plus)."""
    return {m.lower() for v in valeurs if v for m in RE_MOT.findall(str(v)) if len(m) >= 2 and m.lower() not in MOTS_ARRET}


def masquer(texte: str, noms=()) -> tuple[str, int]:
    """Retourne (texte masqué, nombre d'éléments masqués)."""
    if not texte:
        return "", 0
    n_total = 0

    def sub(regex, balise, t):
        nonlocal n_total
        t, n = regex.subn(balise, t)
        n_total += n
        return t

    t = sub(RE_EMAIL, "<EMAIL>", texte)
    t = sub(RE_DATE, "<DATE>", t)
    t = sub(RE_ID, "<ID>", t)
    t = sub(RE_TEL_CHIFFRES, "<TEL>", t)
    t = sub(RE_TEL_DICTE, "<TEL>", t)
    t, n = _masquer_declencheurs(t)
    n_total += n
    for mot in sorted(mots_de_nom(*noms), key=len, reverse=True):          # noms retenus par l'agent pendant l'appel
        t = sub(re.compile(rf"(?<![\w<]){re.escape(mot)}(?![\w>])", re.IGNORECASE), "<NOM>", t)
    return t, n_total