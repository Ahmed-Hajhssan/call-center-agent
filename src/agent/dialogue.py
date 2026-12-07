"""Agent virtuel niveau 2 (WP6) : fiche + machine à états + un seul appel LLM par tour.

Principe : le LLM COMPREND la phrase (entités, sentiment) ; le CODE décide de l'étape suivante, pose les questions
sensibles avec des textes fixes (examen/côté = bot WP4, sécurité, agenda) et ne laisse jamais le LLM décider
d'une question de sécurité. Toute réponse de sécurité positive, demande d'humain, sujet médical ou frustration
transfère à un humain.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime

from src.agent.agenda import Agenda, Creneau, JOURS_FR
from src.agent.dates import chiffres_dictes, resoudre_jour, trouver_heure, trouver_plage
from src.agent.extracteur import completer, extraire
from src.agent.schema import SortieLLM
from src.bot.bot_niveau1 import BotNiveau1, QUESTION_LATERALITE
from src.nlu.qualification import RE_DEMANDE_HUMAIN, RE_MEDICAL, normaliser
from src.nlu.frustration import RE_MOT_DE_COLERE

EXAMEN, COTE, SECURITE, JOUR, CRENEAU, IDENTITE, CONFIRMATION, FIN, TRANSFERT = (
    "examen", "cote", "securite", "jour", "creneau", "identite", "confirmation", "fin", "transfert")

# Questions de sécurité pré-examen : texte FIXE (jamais écrit par le LLM). Toute réponse « oui » -> humain.
SECURITE_TEXTES = {
    "irm": "Avez-vous un stimulateur cardiaque, une pompe, un implant ou des éclats métalliques dans le corps ?",
    "contraste": "Avez-vous déjà eu une réaction à un produit de contraste, ou un problème de reins ?",
    "grossesse": "Une grossesse est-elle possible ou en cours ?",
}
MSG_TRANSFERT = "Je vous mets en relation avec un conseiller qui va poursuivre avec vous. Ne quittez pas."
MSG_OUI_NON = "Pouvez-vous répondre par oui ou par non ?"
_RE_NEG = re.compile(r"\b(non|pas|aucun|aucune|jamais|rien)\b")
_RE_DOUTE = re.compile(r"\b(oui|mais|peut|sais|sûr|sûre|sure|doute|j'ai)\b")


def est_negation_claire(texte: str) -> bool:
    """« Pas de grossesse », « Non, tout est bon » : négation courte et sans doute (réponse à une question de sécurité)."""
    t = (texte or "").lower().replace("’", "'")
    return 2 <= len(t.split()) <= 6 and "?" not in t and bool(_RE_NEG.search(t)) and not _RE_DOUTE.search(t)

MSG_HORS_SUJET = "Je ne peux pas vous renseigner là-dessus ici."
MSG_MODIFICATION = "Pour déplacer ou modifier un rendez-vous, je vous mets en relation avec un conseiller. Ne quittez pas."
RE_ANNULER = re.compile(r"\b(annul\w*|supprim\w*|retir\w*)")
RE_MODIFIER = re.compile(r"\b(deplac\w*|modifi\w*|chang\w*|report\w*|decal\w*|avanc\w*|reculer)")
RE_NEGATION_ANNULER = re.compile(r"\b(pas|jamais|sans)\b\W+(?:\w+\W+){0,3}annul")
SEUIL_ECHECS = {SECURITE: 2, CONFIRMATION: 2}      # tours consécutifs sans progrès avant transfert (3 par défaut)
FILLER = frozenset("je m appelle mon nom est c et numero de telephone le la voici bonjour oui non s il vous plait merci "
                   "prenom ma mes suis monsieur madame mr mme a au pour mais alors donc ok d accord mon".split())


@dataclass
class Fiche:
    etape: str = EXAMEN
    examen_id: str | None = None
    examen: str | None = None
    lateralite: str | None = None
    securite_ok: list = field(default_factory=list)       # types de sécurité déjà répondus « non »
    jour: date | None = None
    plage: str | None = None
    propositions: list = field(default_factory=list)      # [Creneau] proposés
    creneau: datetime | None = None
    nom: str | None = None
    prenom: str | None = None
    telephone: str | None = None
    tel_refuse: bool = False                              # un numéro a été entendu mais n'a pas 8 chiffres
    mode: str = "rdv"                                     # rdv | choix_existant | annulation (rendez-vous déjà pris)
    rdv_trouves: list = field(default_factory=list)       # rendez-vous retrouvés dans l'agenda (annulation)
    rdv_index: int = 0
    essais_identite: int = 0
    attente: str | None = None                            # question posée : securite | confirmation | annulation | None
    rdv_id: int | None = None
    flags: list = field(default_factory=list)
    echecs: int = 0
    mecontent: int = 0
    tours: int = 0

    def signature(self) -> tuple:
        return (self.examen_id, self.lateralite, tuple(self.securite_ok), self.jour, self.plage,
                self.creneau, self.nom, self.prenom, self.telephone, self.etape)


@dataclass
class ReponseAgent:
    texte: str
    action: str                       # continuer | transfert_humain | fin
    etape: str
    source_reponse: str               # code_wp4 | code_wp6 | llm
    motif: str | None = None
    llm: dict | None = None
    llm_valide: bool = True
    llm_appels: int = 1
    fiche: dict | None = None

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def _nom_complet(f) -> str:
    return " ".join(x for x in (f.prenom, f.nom) if x)


def _poli(nom: str) -> str:
    return " ".join(m.capitalize() for m in nom.split())


RE_CHOIX_SEUL = re.compile(
    r"(le |la |les )?(premier|premiere|deuxieme|second|seconde|troisieme|dernier|derniere|1er|2eme|3eme|"
    r"un|deux|trois)( choix| proposition| option| creneau)?( s il vous plait| svp)?")


class AgentVirtuel:
    def __init__(self, llm, agenda: Agenda, bot: BotNiveau1 | None = None, faq=None, detecteur_frustration=None,
                 aujourdhui: date | None = None, annulation_par_humain: bool = True):
        self.llm, self.agenda = llm, agenda
        self.annulation_par_humain = annulation_par_humain   # True : le bot prépare l'annulation, un humain la valide
        self.demande_annulation: dict | None = None          # dernier rendez-vous à annuler, transmis au conseiller
        self.bot = bot or BotNiveau1()                      # gazetteer seul : le seul appel LLM du tour est celui de l'agent
        self.faq = faq                                      # callable(texte) -> réponse FAQ ou None (WP3)
        self.detecteur = detecteur_frustration              # callable(texte) -> bool (WP5, branché plus tard)
        self.aujourdhui = aujourdhui or agenda.aujourdhui
        self.fiche = Fiche()
        self._ctx_bot = None

    @property
    def en_cours(self) -> bool:
        """Vrai si une conversation de rendez-vous est ouverte (au moins un tour, ni terminée ni transférée)."""
        return self.fiche.tours > 0 and self.fiche.etape not in (FIN, TRANSFERT)

    def reinitialiser(self) -> None:
        self.fiche, self._ctx_bot = Fiche(), None

    # ------------------------------------------------------------------ #
    @property
    def _ex(self):
        return self.bot.gaz.par_id[self.fiche.examen_id] if self.fiche.examen_id else None

    def _contexte_llm(self) -> str:
        f = self.fiche
        bouts = [f"étape={f.etape}"]
        if f.attente == "securite":
            bouts.append("question posée : sécurité (réponse oui ou non)")
        elif f.attente == "confirmation":
            bouts.append("question posée : confirmation du rendez-vous (oui ou non)")
        elif f.attente == "annulation":
            bouts.append("question posée : annuler ce rendez-vous (oui ou non)")
        if f.propositions:
            bouts.append("propositions : " + " | ".join(f"{i}) {c.heure()}" for i, c in enumerate(f.propositions, 1)))
        return " ; ".join(bouts)

    def _verifier_champs(self, s: SortieLLM, texte: str) -> None:
        """Le LLM propose, le code vérifie : plage, heure et jour doivent figurer dans la phrase du patient."""
        s.plage = trouver_plage(texte)
        if not trouver_heure(texte):
            s.heure = None
        if s.jour and resoudre_jour(texte, self.aujourdhui) is None:
            s.jour = None

    # ------------------------------------------------------------------ #
    def tour(self, texte: str, intention: str | None = None) -> ReponseAgent:
        """intention : « rdv_existant » si le routeur a reconnu un rendez-vous déjà pris (1er tour seulement)."""
        f = self.fiche
        if f.tours == 0 and intention == "rdv_existant":
            f.mode, f.etape = "choix_existant", IDENTITE
        f.tours += 1
        avant_appels = self.llm.compteurs.appels
        sortie = self.llm.analyser(texte, self._contexte_llm())               # UN SEUL appel LLM
        if not sortie.valide:                                                  # LLM indisponible : règles seules
            sortie = extraire(texte)
            sortie.valide, sortie.erreur = False, "llm_indisponible"
        else:
            sortie = completer(sortie, texte)
            self._verifier_champs(sortie, texte)
        t = normaliser(texte)

        motif = self._escalade(sortie, t, texte)
        if motif:
            return self._transfert(motif, sortie, avant_appels)
        if f.mode != "rdv":
            return self._tour_existant(texte, t, sortie, avant_appels)

        hors_sujet = sortie.intention in ("question", "autre") and not self._reponse_a_la_question(sortie, t)
        if hors_sujet:
            sensible = f.attente in ("securite", "confirmation")
            sans_objet = bool(sortie.oui_non) and not f.attente    # « oui » sans question en attente : on redemande, sans remarque
            prefixe, source = ("", "code_wp6") if (sensible or sans_objet) else self._reponse_hors_sujet(texte, sortie)
            f.echecs += 1
            if f.echecs >= SEUIL_ECHECS.get(f.etape, 3):
                return self._transfert("ambiguite" if sensible else "hors_perimetre", sortie, avant_appels)
            q, src = self._poser_question()
            return self._rep(f"{prefixe} {q}".strip(), "continuer", source if prefixe else src, None, sortie, avant_appels)

        signe = f.signature()
        terminal = self._traiter(texte, t, sortie)
        if terminal:
            return self._rep(terminal[0], terminal[1], terminal[2], terminal[3], sortie, avant_appels)
        if f.signature() == signe and f.tours > 1:
            f.echecs += 1
        else:
            f.echecs = 0
        if f.echecs >= SEUIL_ECHECS.get(f.etape, 3):
            return self._transfert("ambiguite", sortie, avant_appels)
        q, src = self._poser_question()
        return self._rep(q, "continuer", src, None, sortie, avant_appels)

    # ------------------------------------------------------------------ #
    def _a_extrait_quelque_chose(self, s: SortieLLM, t: str = "") -> bool:
        if any(getattr(s, k, None) is not None for k in
               ("examen", "lateralite", "oui_non", "jour", "plage", "heure", "choix", "nom", "prenom", "telephone")):
            return True
        a = self.bot.gaz.analyser(t) if t else None                      # le gazetteer reconnaît-il un examen ?
        return bool(a and (a.modalites or a.contenu or a.lateralite))

    def _est_une_reponse(self, s: SortieLLM, t: str) -> bool:
        """La phrase apporte une vraie information à la fiche. Nom/prénom comptent seulement à l'étape identité
        (l'extracteur à règles en « trouve » dans n'importe quelle phrase)."""
        if any(getattr(s, k, None) is not None for k in
               ("examen", "lateralite", "oui_non", "jour", "plage", "heure", "choix", "telephone")):
            return True
        if self.fiche.etape == IDENTITE and (s.nom or s.prenom):
            return True
        a = self.bot.gaz.analyser(t) if t else None
        return bool(a and (a.modalites or a.contenu or a.lateralite))

    def _niveau_frustration(self, texte: str, s: SortieLLM | None = None, t: str = "") -> int:
        """0 calme | 1 signal faible | 2 frustration nette. Accepte un simple callable(texte) -> bool (niveau 0 ou 2).

        Le détecteur a été entraîné sur des phrases de plainte, pas sur des réponses à une question fermée : une réponse
        courte qui apporte une information (« Non, je n'ai rien de tout ça », « Le genou gauche ») n'est pas jugée,
        sauf mot de colère. Une longue phrase de plainte, même avec un examen dedans, reste jugée."""
        d = self.detecteur
        if d is None:
            return 0
        ref = t or texte
        if self.fiche.attente in ("securite", "confirmation", "annulation") and len(ref.split()) <= 8 \
                and not RE_MOT_DE_COLERE.search(ref):
            return 0        # réponse courte à une question fermée : jamais jugée ; un échec de lecture passe par SEUIL_ECHECS
        if s is not None and self._est_une_reponse(s, t) and (len(t.split()) <= 8 or self.fiche.attente) \
                and not RE_MOT_DE_COLERE.search(t):
            return 0
        return d.niveau(texte) if hasattr(d, "niveau") else (2 if d(texte) else 0)

    def _escalade(self, s: SortieLLM, t: str, texte: str = "") -> str | None:
        f = self.fiche
        # Un label « humain/medical » du LLM seul ne suffit pas (le 3B l'abuse) : on l'accepte seulement
        # si la phrase n'a rien apporté à la fiche (examen, côté, oui/non, date, nom...). Les regex, elles, décident toujours.
        llm_humain = f.etape != IDENTITE and s.intention == "humain" and not self._a_extrait_quelque_chose(s, t)
        llm_medical = f.etape != IDENTITE and s.intention == "medical" and not self._a_extrait_quelque_chose(s, t)
        if llm_humain or RE_DEMANDE_HUMAIN.search(t):
            return "demande_humain"
        if f.attente != "securite" and RE_MEDICAL.search(t):
            return "hors_perimetre_medical"
        if s.sentiment == "frustre":
            return "frustration"
        
        niveau = self._niveau_frustration(texte or t, s, t)                     # WP5 : texte brut, comme à l'entraînement
        if niveau >= 2:
            return "frustration"
        if s.sentiment == "mecontent" or niveau == 1:                           # signal faible : le 2e transfère
            f.mecontent += 1
            if f.mecontent >= 2:
                return "frustration"
        if f.attente != "securite" and llm_medical:
            return "hors_perimetre_medical"
        return None

    # ------------------------------------------------------------------ #
    # rendez-vous déjà pris : annulation (le déplacement est confié à un conseiller)
    def _dire_rdv(self, r: dict) -> str:
        lat = {"D": " côté droit", "G": " côté gauche", "B": " des deux côtés"}.get(r.get("lateralite"), "")
        return f"{r['examen']}{lat}, {Creneau(datetime.strptime(r['debut'], '%Y-%m-%dT%H:%M')).dire()}"

    def _question_annulation(self) -> str:
        f = self.fiche
        r = f.rdv_trouves[f.rdv_index]
        debut = "J'ai trouvé votre rendez-vous" if f.rdv_index == 0 else "J'ai aussi un rendez-vous"
        return f"{debut} : {self._dire_rdv(r)}. Souhaitez-vous l'annuler ?"

    def _tour_existant(self, texte: str, t: str, s: SortieLLM, avant: int) -> ReponseAgent:
        f = self.fiche
        premier_tour = f.mode == "choix_existant"
        if f.mode == "choix_existant":
            if RE_ANNULER.search(t) and not RE_NEGATION_ANNULER.search(t):
                f.mode, f.echecs = "annulation", 0
            elif RE_MODIFIER.search(t):
                f.etape = TRANSFERT
                return self._rep(MSG_MODIFICATION, "transfert_humain", "code_wp6", "modification_rdv", s, avant)
            else:
                f.echecs += 1
                if f.echecs >= 2:
                    return self._transfert("ambiguite", s, avant)
                return self._rep("Souhaitez-vous annuler votre rendez-vous ou le déplacer ?", "continuer", "code_wp6",
                                 None, s, avant)

        if f.attente == "annulation":                                    # « Souhaitez-vous l'annuler ? »
            if s.oui_non == "oui":
                r = f.rdv_trouves[f.rdv_index]
                if self.annulation_par_humain:                       # décision finale réservée à un humain (sécurité)
                    self.demande_annulation = dict(r)                # le conseiller reçoit le rendez-vous déjà identifié
                    f.etape, f.attente, f.rdv_id = TRANSFERT, None, r["id"]
                    return self._rep(f"J'ai bien noté votre demande d'annulation pour : {self._dire_rdv(r)}. "
                                     "Je vous passe un conseiller qui va la valider avec vous. Ne quittez pas.",
                                     "transfert_humain", "code_wp6", "annulation_a_valider", s, avant)
                self.agenda.annuler(r["id"])
                f.etape, f.attente, f.rdv_id = FIN, None, r["id"]
                return self._rep(f"C'est fait, le rendez-vous suivant est annulé : {self._dire_rdv(r)}. Bonne journée !",
                                 "annule", "code_wp6", None, s, avant)
            if s.oui_non == "non":
                f.rdv_index += 1
                if f.rdv_index < len(f.rdv_trouves):
                    return self._rep(self._question_annulation(), "continuer", "code_wp6", None, s, avant)
                f.etape, f.attente = FIN, None
                return self._rep("D'accord, votre rendez-vous est conservé. Bonne journée !", "termine", "code_wp6",
                                 None, s, avant)
            f.echecs += 1
            if f.echecs >= SEUIL_ECHECS[CONFIRMATION]:
                return self._transfert("ambiguite", s, avant)
            return self._rep(MSG_OUI_NON + " " + self._question_annulation(), "continuer", "code_wp6", None, s, avant)

        # identification du patient : nom + téléphone, tous les deux exigés pour retrouver le rendez-vous
        avant_etat = (f.nom, f.telephone, f.tel_refuse)
        self._lire_identite(texte, t, s, strict=premier_tour)
        if f.nom and f.telephone:
            trouves = self.agenda.chercher_rdv(f.telephone, f"{f.prenom or ''} {f.nom}")
            if trouves:
                f.rdv_trouves, f.rdv_index, f.echecs = trouves, 0, 0
                f.etape, f.attente = CONFIRMATION, "annulation"
                return self._rep(self._question_annulation(), "continuer", "code_wp6", None, s, avant)
            f.essais_identite += 1
            f.nom = f.prenom = f.telephone = None
            f.tel_refuse = False
            if f.essais_identite >= 2:
                return self._transfert("rdv_introuvable", s, avant)
            return self._rep("Je ne trouve pas de rendez-vous avec ces informations. Pouvez-vous me redonner votre nom "
                             "et prénom, puis votre numéro de téléphone ?", "continuer", "code_wp6", None, s, avant)
        if (f.nom, f.telephone, f.tel_refuse) == avant_etat and not premier_tour:
            f.echecs += 1
            if f.echecs >= 3:
                return self._transfert("ambiguite", s, avant)
        return self._rep(self._question_identite_existant(), "continuer", "code_wp6", None, s, avant)

    def _question_identite_existant(self) -> str:
        f = self.fiche
        if f.nom is None and f.telephone is None:
            return "Très bien. Pour retrouver votre rendez-vous, puis-je avoir votre nom et prénom, puis votre numéro de téléphone ?"
        if f.nom is None:
            return "Pouvez-vous me donner votre nom et prénom ?"
        if f.tel_refuse:
            return "Je n'ai pas bien saisi votre numéro. Pouvez-vous le redire lentement, deux chiffres par deux chiffres ?"
        return "Pouvez-vous me donner votre numéro de téléphone, 8 chiffres ?"

    def _transfert(self, motif: str, s: SortieLLM, avant: int) -> ReponseAgent:
        self.fiche.etape = TRANSFERT
        return self._rep(MSG_TRANSFERT, "transfert_humain", "code_wp6", motif, s, avant)

    def _rep(self, texte, action, source, motif, s, avant) -> ReponseAgent:
        f = self.fiche
        return ReponseAgent(texte, action, f.etape, source, motif, s.to_dict(), s.valide,
                            self.llm.compteurs.appels - avant, self._resume())

    def _resume(self) -> dict:
        f = self.fiche
        return {"etape": f.etape, "mode": f.mode, "examen_id": f.examen_id, "lateralite": f.lateralite,
                "securite_ok": list(f.securite_ok), "jour": f.jour.isoformat() if f.jour else None,
                "creneau": f.creneau.isoformat(timespec="minutes") if f.creneau else None,
                "nom": "***" if f.nom else None, "prenom": "***" if f.prenom else None, "telephone": "***" if f.telephone else None,
                "rdv_id": f.rdv_id, "flags": list(f.flags)}

    # ------------------------------------------------------------------ #
    # hors-sujet : question pratique -> FAQ (WP3) ; sinon phrase polie du LLM, jamais d'information inventée
    def _reponse_a_la_question(self, s: SortieLLM, t: str) -> bool:
        """Vrai si la phrase contient quand même une réponse utile à l'étape (donc pas vraiment hors sujet)."""
        f = self.fiche
        return any([s.oui_non and f.attente, s.jour, s.heure, s.choix, s.lateralite, s.telephone, s.nom,
                    f.etape == EXAMEN and bool(s.examen)])

    def _reponse_hors_sujet(self, texte: str, s: SortieLLM) -> tuple[str, str]:
        if self.faq is not None:
            r = self.faq(texte)
            if r:
                return r, "code_wp6"
        r = s.reponse.strip()
        if s.valide and r and len(r) <= 160 and not re.search(r"\d", r):
            return r, "llm"
        return MSG_HORS_SUJET, "code_wp6"

    # ------------------------------------------------------------------ #
    def _traiter(self, texte: str, t: str, s: SortieLLM):
        """Range ce que dit le patient dans la fiche. Renvoie (texte, action, source, motif) si l'appel se termine."""
        f = self.fiche
        # 1) examen (WP4) : le bot, puis la proposition du LLM revalidée par le gazetteer
        if f.examen_id is None:
            # « le premier » / « le deuxième » : un choix, pas un nom d'examen (sinon « premier trimestre »)
            texte_bot = "" if RE_CHOIX_SEUL.fullmatch(t.strip()) else texte
            r = self.bot.identifier(texte_bot, self._ctx_bot)
            choisi = self._choix_parmi_candidats(s, t)                    # « le premier », « oui » après une question fermée
            if choisi:
                r = self.bot.identifier(self.bot.gaz.par_id[choisi].libelle, None)
            if not r.examen_id and s.examen:
                r2 = self.bot.identifier(s.examen, None)
                if r2.examen_id:
                    r = r2
            if r.examen_id:
                f.examen_id, f.examen, self._ctx_bot = r.examen_id, r.libelle, None
                f.flags = list(r.flags)
                if r.lateralite:
                    f.lateralite = r.lateralite
                f.etape = COTE
            else:
                self._ctx_bot = r.contexte()
                self._derniere_question_bot = r.question
                self._candidats_bot = [c["id"] for c in r.candidats]
        # 2) latéralité
        lat = s.lateralite or self.bot.gaz.analyser(texte).lateralite
        if f.examen_id and self._ex.lat_requise and lat and f.lateralite is None:
            f.lateralite = lat
        # 3) sécurité : la réponse n'est lue que si la question vient d'être posée
        if f.attente == "securite":
            oui_non = s.oui_non or ("non" if est_negation_claire(texte) else None)   # filet si le LLM n'a pas extrait le « non »
            if oui_non == "oui":
                return MSG_TRANSFERT, "transfert_humain", "code_wp6", "securite_positive"
            if oui_non == "non":
                f.securite_ok.append(self._securite_courante())
                f.attente = None
        # 4) jour, plage, créneau
        if s.jour:
            d = resoudre_jour(s.jour, self.aujourdhui) or resoudre_jour(texte, self.aujourdhui)
            if d and d != f.jour:
                f.jour, f.propositions, f.creneau = d, [], None
        if s.plage and s.plage != f.plage:
            f.plage, f.propositions = s.plage, []
        if f.attente == "confirmation" and (s.jour or s.heure) and s.oui_non != "oui":
            f.creneau, f.attente = None, None                      # le patient modifie : on repart du créneau
        if f.creneau is None and f.jour is not None and f.etape in (CRENEAU, CONFIRMATION, IDENTITE, JOUR):
            self._choisir_creneau(s, texte)
        # 5) identité
        self._lire_identite(texte, t, s)
        # 6) confirmation
        if f.attente == "confirmation":
            if s.oui_non == "oui" and f.creneau and f.nom and f.telephone:
                ex = self._ex
                rid = self.agenda.reserver(f.creneau, ex.duree_min, {"nom": f.nom, "prenom": f.prenom, "telephone": f.telephone},
                                           ex.id, ex.libelle, f.lateralite)
                if rid is None:
                    f.creneau, f.propositions, f.attente = None, [], None
                    self._indispo = True
                    return None
                f.rdv_id, f.etape, f.attente = rid, FIN, None
                return self._texte_fin(), "fin", "code_wp6", None
            if s.oui_non == "non":
                f.creneau, f.propositions, f.jour, f.attente = None, [], None, None
        return None

    _indispo = False
    _derniere_question_bot = None
    _candidats_bot: list = []

    def _choix_parmi_candidats(self, s: SortieLLM, t: str) -> str | None:
        """Le patient répond à « Souhaitez-vous A ou B ? » par « le premier », « le dernier » ou « oui »."""
        c = self._candidats_bot
        if not c or not self._derniere_question_bot or not self._derniere_question_bot.startswith(("Souhaitez", "Vous souhaitez")):
            return None
        if s.choix:
            if s.choix <= len(c):
                return c[s.choix - 1]
            if "dernier" in t:
                return c[-1]
        if s.oui_non == "oui" and len(c) == 1:
            return c[0]
        return None

    # ------------------------------------------------------------------ #
    def _securite_courante(self) -> str | None:
        for typ in self._ex.securite:
            if typ not in self.fiche.securite_ok:
                return typ
        return None

    def _choisir_creneau(self, s: SortieLLM, texte: str) -> None:
        f, ex = self.fiche, self._ex
        h = trouver_heure(s.heure) or trouver_heure(texte)
        choisi: datetime | None = None
        if f.propositions and s.choix and s.choix <= len(f.propositions):
            choisi = f.propositions[s.choix - 1].debut
        elif f.propositions and h:
            for c in f.propositions:
                if (c.debut.hour, c.debut.minute) == h:
                    choisi = c.debut
            if choisi is None:
                essai = datetime(f.jour.year, f.jour.month, f.jour.day, *h)
                if self.agenda.est_libre(essai, ex.duree_min):
                    choisi = essai
                else:
                    self._indispo = True
        elif len(f.propositions) == 1 and s.oui_non == "oui":
            choisi = f.propositions[0].debut
        if choisi:
            f.creneau, f.jour = choisi, choisi.date()

    def _lire_identite(self, texte: str, t: str, s: SortieLLM, strict: bool = False) -> None:
        f = self.fiche
        chiffres = re.sub(r"\D", "", texte)
        if len(chiffres) != 8:                                     # numéro dicté en lettres (« vingt douze trente-trois… »)
            dicte = chiffres_dictes(texte)
            if len(dicte) == 8:
                chiffres = dicte
        tel = re.sub(r"\D", "", s.telephone or "") or chiffres
        if f.telephone is None and f.etape == IDENTITE and 4 <= len(chiffres) <= 11 and len(tel) != 8 \
                and not (len(tel) == 11 and tel.startswith("216")):
            f.tel_refuse = True                                     # entendu mais incomplet : on le dira au patient
        if tel.startswith("216") and len(tel) == 11:
            tel = tel[3:]
        if len(tel) == 8 and f.telephone is None and (tel in chiffres or not s.telephone):
            f.telephone = f"{tel[:2]} {tel[2:4]} {tel[4:6]} {tel[6:]}"
        if f.nom is None and f.etape in (IDENTITE, CONFIRMATION, CRENEAU, JOUR):
            mots_t = t.split()
            pre = [m for m in normaliser(s.prenom or "").split() if m in mots_t]
            nom = [m for m in normaliser(s.nom or "").split() if m in mots_t]
            if pre and nom:                                   # le LLM a séparé prénom et nom : on le suit
                prenom, famille = pre, nom
            else:                                             # sinon : 1er mot = prénom, le reste = nom de famille
                mots = pre + nom or [m for m in re.findall(r"[a-z]+", t) if m not in FILLER and len(m) > 1
                                     and m not in JOURS_FR and not re.fullmatch(r"(heures?|h|matin|apres|midi)", m)]
                if strict:                                        # 1er tour d'une annulation : « je veux annuler mon rendez-vous »
                    mots = pre + nom                              # n'est pas un nom : on n'accepte que ce que le LLM a séparé
                prenom, famille = mots[:1], mots[1:4]
            if f.etape == IDENTITE and prenom and famille:
                f.prenom, f.nom = _poli(" ".join(prenom)), _poli(" ".join(famille))

    # ------------------------------------------------------------------ #
    def _poser_question(self) -> tuple[str, str]:
        """Prochaine question selon l'état de la fiche (pas d'effet de bord sur les réponses du patient)."""
        f = self.fiche
        indispo, self._indispo = self._indispo, False
        if f.examen_id is None:
            f.etape, f.attente = EXAMEN, None
            from src.bot.bot_niveau1 import QUESTION_NON_COMPRIS
            return (self._derniere_question_bot or QUESTION_NON_COMPRIS), "code_wp4"
        ex = self._ex
        if ex.lat_requise and f.lateralite is None:
            f.etape, f.attente = COTE, None
            return QUESTION_LATERALITE, "code_wp4"
        typ = self._securite_courante()
        if typ:
            f.etape, f.attente = SECURITE, "securite"
            return (SECURITE_TEXTES[typ] if f.echecs == 0 else MSG_OUI_NON + " " + SECURITE_TEXTES[typ]), "code_wp6"
        if f.jour is None:
            f.etape, f.attente = JOUR, None
            return "Quel jour vous conviendrait pour le rendez-vous ?", "code_wp6"
        if f.jour.weekday() >= 5:
            f.jour = None
            f.etape = JOUR
            return "Le centre est fermé le week-end. Quel autre jour vous conviendrait, du lundi au vendredi ?", "code_wp6"
        if f.creneau is None:
            f.etape, f.attente = CRENEAU, None
            if not f.propositions:
                f.propositions = self.agenda.creneaux_libres(f.jour, f.plage, ex.duree_min, 3)
                if not f.propositions:
                    f.propositions = self.agenda.prochains_creneaux(f.jour, f.plage, ex.duree_min, 3)
                    liste = " ou ".join(c.dire() for c in f.propositions)
                    return f"Je n'ai plus de place ce jour-là. Les prochains créneaux libres sont {liste}. Lequel préférez-vous ?", "code_wp6"
            liste = ", ".join(c.heure() for c in f.propositions[:-1]) + (" ou " if len(f.propositions) > 1 else "") + f.propositions[-1].heure()
            jour = f"{JOURS_FR[f.jour.weekday()]} {f.jour.day}"
            pre = "Ce créneau n'est pas disponible. " if indispo else ""
            if len({c.debut.date() for c in f.propositions}) > 1:
                return pre + "J'ai " + " ou ".join(c.dire() for c in f.propositions) + ". Lequel préférez-vous ?", "code_wp6"
            return pre + f"Le {jour}, j'ai {liste}. Lequel préférez-vous ?", "code_wp6"
        if f.nom is None or f.telephone is None:
            f.etape, f.attente = IDENTITE, None
            if f.nom is None and f.telephone is None:
                return "Puis-je avoir votre nom et prénom, puis votre numéro de téléphone ?", "code_wp6"
            if f.nom is None:
                return "Pouvez-vous me donner votre nom et prénom ?", "code_wp6"
            if f.tel_refuse:
                return ("Je n'ai pas bien saisi votre numéro. Pouvez-vous le redire lentement, "
                        "deux chiffres par deux chiffres ?"), "code_wp6"
            return "Pouvez-vous me donner votre numéro de téléphone, 8 chiffres ?", "code_wp6"
        f.etape, f.attente = CONFIRMATION, "confirmation"
        lat = {"D": " côté droit", "G": " côté gauche", "B": " des deux côtés"}.get(f.lateralite, "")
        pre = "Ce créneau vient d'être pris, " if indispo else ""
        return (f"{pre}Je récapitule : {ex.libelle}{lat}, {f.creneau and Creneau(f.creneau).dire()}, "
                f"au nom de {_nom_complet(f)}, numéro {f.telephone}. Confirmez-vous ?"), "code_wp6"

    def _texte_fin(self) -> str:
        ex = self._ex
        txt = f"Votre rendez-vous est confirmé pour le {Creneau(self.fiche.creneau).dire()}. Pensez à apporter votre ordonnance."
        if ex.preparation and ex.preparation != "aucune":
            txt += f" Préparation : {ex.preparation}."
        return txt + " Bonne journée !"