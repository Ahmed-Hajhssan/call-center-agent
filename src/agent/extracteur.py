"""Extraction à règles (sans LLM) : sert de FAUX LLM pour les tests hors ligne, et de filet de sécurité qui
complète la sortie du LLM quand il oublie une information évidente (oui/non, heure, téléphone...).
"""
from __future__ import annotations

import re

from src.agent.dates import trouver_heure, trouver_plage
from src.agent.schema import SortieLLM
from src.nlu.qualification import normaliser

RE_NON = re.compile(r"\b(non|pas du tout|aucun|aucune|jamais|rien de tout ca|je n ai pas|je n en ai pas|negatif)\b")
RE_OUI = re.compile(r"\b(oui|ouais|d accord|ok|c est bon|confirme|exact|tout a fait|affirmatif|parfait|avec plaisir)\b")
RE_HUMAIN = re.compile(r"\b(un humain|une personne|quelqu un|un conseiller|un agent|le secretariat|un responsable)\b")
RE_FRUSTRE = re.compile(r"(vous ne comprenez|ca m enerve|c est nul|j en ai marre|ras le bol|inadmissible|n importe quoi|"
                        r"je vous l ai deja dit|incompetent|ridicule|vous etes nul)")
RE_MECONTENT = re.compile(r"\b(deja dit|encore|toujours pas|tres long|c est long|trop long|pas comme ca)\b")
RE_MEDICAL = re.compile(r"\b(dangereux|grave|urgent|douleur|saigne|symptome|medicament|dois je|diagnostic|cancer)\b")
RE_TEL = re.compile(r"(?:\+?216)?[\s.-]?((?:\d[\s.-]?){8})")
RE_CHOIX = [(re.compile(r"\b(premier|premiere|1er|le 1)\b"), 1), (re.compile(r"\b(deuxieme|second|seconde|2eme|le 2)\b"), 2),
            (re.compile(r"\b(troisieme|dernier|derniere|3eme|le 3)\b"), 3)]
JOURS = ("lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche", "demain", "apres demain")


def extraire(texte: str) -> SortieLLM:
    t = normaliser(texte)
    s = SortieLLM()
    if RE_NON.search(t) and not (RE_OUI.search(t) and t.find("oui") < t.find("non")):
        s.oui_non = "non"
    elif RE_OUI.search(t):
        s.oui_non = "oui"
    m = re.search(r"\b(droit|droite|gauche|les deux|deux cotes|bilateral)\b", t)
    if m:
        s.lateralite = {"droit": "D", "droite": "D", "gauche": "G"}.get(m[1], "B")
    m = re.search(r"\b(" + "|".join(JOURS) + r")\b", t)
    j = re.findall(r"\b(" + "|".join(JOURS) + r")\b", t)
    if j:
        s.jour = j[-1] if "plutot" in t or "finalement" in t or "non" in t.split() else j[0]
    m = re.search(r"\b\d{1,2} (janvier|fevrier|mars|avril|mai|juin|juillet|aout|septembre|octobre|novembre|decembre)\b", t)
    if m:
        s.jour = m[0]
    s.plage = trouver_plage(texte)
    h = trouver_heure(texte)
    if h:
        s.heure = f"{h[0]:02d}:{h[1]:02d}"
    for rx, n in RE_CHOIX:
        if rx.search(t):
            s.choix = n
            break
    m = RE_TEL.search(texte)
    if m:
        s.telephone = re.sub(r"\D", "", m[1])
    m = re.search(r"(?:je m appelle|mon nom est|c est|je suis|nom)[ :]+([a-z]+)(?: ([a-z]+))?", t)
    if m and not s.heure:
        s.prenom, s.nom = m[1], m[2]
    if RE_HUMAIN.search(t):
        s.intention = "humain"
    elif RE_MEDICAL.search(t):
        s.intention = "medical"
    s.sentiment = "frustre" if RE_FRUSTRE.search(t) else ("mecontent" if RE_MECONTENT.search(t) else "neutre")
    return s


def completer(sortie: SortieLLM, texte: str) -> SortieLLM:
    """Complète les champs que le LLM a laissés vides avec les règles (jamais l'inverse : le LLM prime)."""
    r = extraire(texte)
    for champ in ("lateralite", "oui_non", "jour", "plage", "heure", "choix", "telephone"):
        if getattr(sortie, champ) is None:
            setattr(sortie, champ, getattr(r, champ))
    if sortie.intention == "rdv" and r.intention in ("humain", "medical"):
        sortie.intention = r.intention
    if sortie.sentiment == "neutre":
        sortie.sentiment = r.sentiment
    return sortie