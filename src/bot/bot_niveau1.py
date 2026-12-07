"""Bot niveau 1 (WP4) : identifier l'examen demandé parmi les ~180 du catalogue.

    texte (STT) ─► analyser ─► filtre A modalité ─► filtre B examen (gazetteer + RapidFuzz) ─► confiance
                                                                         │
        ACCEPTE ─────────────────────────────────────────────────────────┼─► examen identifié
        LLM (zone grise, bruit) ─► Ollama sur les candidats ─► revalidation par le gazetteer
        AMBIGU / FAIBLE ─────────────────────────────────────────────────┴─► 1 question fermée

Sortie : BotResult.action = « continuer_agent » (examen identifié, latéralité connue si exigée)
                          ou « clarifier » (avec la question à dire et la précision attendue).
La suite d'un « clarifier » est gérée avec `Contexte` (candidats, modalité, examen en attente) pour que
la réponse du patient (« le gauche », « l'IRM ») soit lue dans le bon cadre.
Le bot ne juge jamais un contenu médical : il ne fait que nommer l'examen.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.bot.confiance import (ACCEPTE, AMBIGU, FAIBLE, LLM, TYPE_INJECTION, TYPE_VARIANTE,
                               Confusions, Seuils, decider)
from src.bot.gazetteer import Analyse, Examen, Gazetteer

QUESTION_LATERALITE = "Pour quel côté : le côté droit, le côté gauche, ou les deux côtés ?"
QUESTION_MODALITE = "S'agit-il d'une IRM, d'un scanner, d'une radio, d'une échographie ou d'une mammographie ?"
QUESTION_NON_COMPRIS = ("Quel examen souhaitez-vous passer ? Par exemple une IRM du genou, "
                        "un scanner du thorax ou une radio du poignet.")
QUESTION_EXAMEN_GENERIQUE = "Pouvez-vous me préciser l'examen exact indiqué sur votre ordonnance ?"


def _minuscule(libelle: str) -> str:
    return libelle[:1].lower() + libelle[1:]


_FEMININ = ("radiographie", "échographie", "echographie", "mammographie", "ostéodensitométrie",
            "osteodensitometrie", "irm", "arthro", "uro", "entéro", "entero", "cholangio", "angio")


def avec_article(libelle: str) -> str:
    """« Radiographie du poignet » -> « une radiographie du poignet » (un/une selon la modalité)."""
    premier = libelle.split(" ")[0]
    texte = libelle if premier.isupper() and len(premier) > 1 else _minuscule(libelle)   # « IRM » reste en capitales
    return ("une " if premier.lower().startswith(_FEMININ) else "un ") + texte


@dataclass
class Contexte:
    """Mémoire d'un tour à l'autre quand le bot a posé une question."""
    candidats: list = field(default_factory=list)      # ids proposés
    modalite: str | None = None
    lateralite: str | None = None
    examen_id: str | None = None                       # examen déjà identifié (latéralité en attente)
    precision: str | None = None


@dataclass
class BotResult:
    statut: str                                        # identifie | clarifier
    examen_id: str | None = None
    libelle: str | None = None
    modalite: str | None = None
    lateralite: str | None = None                      # D | G | B | None
    precision: str | None = None                       # examen | lateralite | modalite | non_compris
    question: str | None = None
    candidats: list = field(default_factory=list)      # [{id, libelle, score}]
    confiance: float = 0.0
    source: str | None = None                          # gazetteer | llm
    zone: str | None = None
    llm_appele: bool = False
    flags: list = field(default_factory=list)          # injection_non_precisee | variante_non_precisee
    motif: str | None = None
    faisabilite: dict | None = None                    # WP4 « faisabilité » : ce qu'il faut encore vérifier

    @property
    def action(self) -> str:
        return "continuer_agent" if self.statut == "identifie" else "clarifier"

    def contexte(self) -> Contexte:
        return Contexte([c["id"] for c in self.candidats], self.modalite, self.lateralite,
                        self.examen_id if self.precision == "lateralite" else None, self.precision)

    def to_dict(self) -> dict:
        return {"statut": self.statut, "action": self.action, "examen_id": self.examen_id,
                "libelle": self.libelle, "modalite": self.modalite, "lateralite": self.lateralite,
                "precision": self.precision, "confiance": round(self.confiance, 3), "source": self.source,
                "zone": self.zone, "llm_appele": self.llm_appele, "flags": self.flags, "motif": self.motif,
                "candidats": self.candidats,
                "faisabilite": self.faisabilite}


class BotNiveau1:
    def __init__(self, gazetteer: Gazetteer | None = None, confusions: Confusions | None = None,
                 llm=None, seuils: Seuils | None = None):
        self.gaz = gazetteer or Gazetteer()
        self.conf = confusions or Confusions()
        self.llm = llm                                   # OllamaFallback ou None (gazetteer seul)
        self.seuils = seuils or Seuils()
        self.derniere_erreur_llm: str | None = None

    # ------------------------------------------------------------------ #
    def identifier(self, texte: str, contexte: Contexte | None = None) -> BotResult:
        a = self.gaz.analyser(texte)
        restreindre = None
        if contexte:
            if contexte.examen_id and contexte.precision == "lateralite" and a.lateralite:
                ex = self.gaz.par_id[contexte.examen_id]
                return self._final(ex, a, "gazetteer", 1.0, ACCEPTE, [])
            if contexte.candidats:
                restreindre = set(contexte.candidats)
            if not a.modalites and contexte.modalite:
                a.modalites = (contexte.modalite,)
            if a.lateralite is None:
                a.lateralite = contexte.lateralite

        if not a.contenu:                                # rien d'exploitable dans la phrase
            if a.modalites:
                return self._clarifier(a, "examen", [], 0.0, "faible",
                                       f"Quel examen {self._de(self._nom_modalite(a.modalites[0]))} souhaitez-vous ?")
            return self._clarifier(a, "non_compris", [], 0.0, "faible", QUESTION_NON_COMPRIS)

        cands = self.gaz.noter(a, restreindre)
        v = decider(cands, self.conf, self.seuils)
        liste = [self._dict(c) for c in v.proches]

        if v.zone == ACCEPTE:
            return self._final(v.meilleur.examen, a, "gazetteer", v.meilleur.score, v.zone, liste)

        if v.zone == LLM:
            if self.llm is None or not v.proches:
                return self._clarifier(a, "examen", v.proches, v.meilleur.score, v.zone,
                                       motif="llm_indisponible")
            choix = self.llm.choisir(a.propre, [(c.examen.id, c.examen.libelle) for c in v.proches])
            if choix.examen_id:
                ex = self.gaz.par_id[choix.examen_id]
                score = next(c.score for c in v.proches if c.examen.id == ex.id)
                r = self._final(ex, a, "llm", score, v.zone, liste)
                r.llm_appele = True
                return r
            self.derniere_erreur_llm = choix.erreur            # visible pour le diagnostic
            r = self._clarifier(a, "examen", v.proches, v.meilleur.score, v.zone,
                                motif="llm_erreur" if choix.erreur else "llm_aucun_choix")
            r.llm_appele = True
            return r

        # AMBIGU ou FAIBLE : une seule question fermée
        modalites_possibles = {c.examen.modalite for c in v.proches}
        if v.zone == AMBIGU and not a.modalites and len(modalites_possibles) > 1:
            return self._clarifier(a, "modalite", v.proches, v.meilleur.score, v.zone, QUESTION_MODALITE)
        if v.zone == FAIBLE and not v.proches:
            return self._clarifier(a, "non_compris", [], 0.0, v.zone, QUESTION_NON_COMPRIS)
        return self._clarifier(a, "examen", v.proches, v.meilleur.score if v.meilleur else 0.0, v.zone)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _de(nom: str) -> str:
        """« de scanner », « d'IRM » (élision seulement devant une voyelle)."""
        return ("d'" if nom[:1].lower() in "aeiouyéèê" else "de ") + nom

    @staticmethod
    def _nom_modalite(m: str) -> str:
        return {"IRM": "IRM", "Scanner": "scanner", "Radiographie": "radiographie",
                "Échographie": "échographie", "Mammographie": "mammographie",
                "Ostéodensitométrie": "ostéodensitométrie"}.get(m, m.lower())

    @staticmethod
    def _dict(c) -> dict:
        return {"id": c.examen.id, "libelle": c.examen.libelle, "score": round(c.score, 3)}

    def _clarifier(self, a: Analyse, precision: str, cands, score: float, zone: str,
                   question: str | None = None, motif: str | None = None) -> BotResult:
        liste = [self._dict(c) for c in cands]
        if question is None:
            if len(liste) == 1:                      # un seul candidat : question oui/non
                question = f"Vous souhaitez bien {avec_article(liste[0]['libelle'])} ?"
            elif 1 < len(liste) <= 4:
                noms = [avec_article(c["libelle"]) for c in liste]
                question = "Souhaitez-vous " + ", ".join(noms[:-1]) + " ou " + noms[-1] + " ?"
            else:
                question = QUESTION_EXAMEN_GENERIQUE
        return BotResult("clarifier", modalite=a.modalites[0] if len(a.modalites) == 1 else None,
                         lateralite=a.lateralite, precision=precision, question=question, candidats=liste,
                         confiance=score, zone=zone, motif=motif or precision)

    def _final(self, ex: Examen, a: Analyse, source: str, score: float, zone: str, liste: list) -> BotResult:
        flags = []
        if a.injection is None and self.conf.voisins(ex.id, TYPE_INJECTION):
            flags.append("injection_non_precisee")
        if self.conf.voisins(ex.id, TYPE_VARIANTE) and not self._variante_dite(ex, a):
            flags.append("variante_non_precisee")
        lat = a.lateralite if ex.lat_requise else None
        base = dict(examen_id=ex.id, libelle=ex.libelle, modalite=ex.modalite, lateralite=lat,
                    candidats=liste or [{"id": ex.id, "libelle": ex.libelle, "score": round(score, 3)}],
                    confiance=score, source=source, zone=zone, flags=flags)
        if ex.lat_requise and lat is None:               # latéralité exigée et non dite
            return BotResult("clarifier", precision="lateralite", question=QUESTION_LATERALITE,
                             motif="lateralite", **base)
        return BotResult("identifie", faisabilite=self._faisabilite(ex, lat, flags), **base)

    @staticmethod
    def _faisabilite(ex: Examen, lat: str | None, flags: list) -> dict:
        """Faisabilité d'après le catalogue seul (aucun jugement médical) : ce que l'agent WP6 doit
        collecter ou faire confirmer. Les réponses de sécurité positives vont à un humain."""
        a_verifier = []
        if ex.prescription:
            a_verifier.append("ordonnance")
        if ex.preparation not in ("", "aucune"):
            a_verifier.append("preparation")
        if ex.contraste in ("oui", "optionnel") and "injection_non_precisee" in flags:
            a_verifier.append("injection_a_preciser")
        return {"examen_complet": not (ex.lat_requise and lat is None),
                "questions_securite": list(ex.securite),      # script fixe, hors LLM
                "contraste": ex.contraste, "preparation": ex.preparation,
                "duree_min": ex.duree_min, "prescription_requise": ex.prescription,
                "a_verifier": a_verifier}

    @staticmethod
    def _variante_dite(ex: Examen, a: Analyse) -> bool:
        mots = {r for _, r in a.contenu}
        return bool(mots & {"charge", "debout", "dynamique", "flexion", "extension", "profil"})


if __name__ == "__main__":
    bot = BotNiveau1()
    for t in ["Je voudrais une IRM du genou", "une IRM du genou gauche", "radio du poignet droit",
              "une écho du ventre", "c'est pour une échographie", "un scanner thoraco abdomino pelvien",
              "scanner du bassin"]:
        r = bot.identifier(t)
        print(f"{t!r}\n  -> {r.action} | {r.examen_id} {r.libelle} | lat={r.lateralite} | "
              f"précision={r.precision} | {r.zone} {r.confiance:.2f} | {r.question or ''} {r.flags or ''}")