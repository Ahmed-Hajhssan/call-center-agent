"""Qualification d'un appel : routage en 4 branches, par règles (sans LLM).

Branches :
    nouveau_rdv   -> Bot niveau 1 (identifier l'examen) puis agent virtuel
    rdv_existant  -> agent virtuel + agenda SQLite
    info_generale -> RAG sur la FAQ (si rien d'assez proche : transfert humain)
    autre_humain  -> transfert vers un humain (avec un motif)

Principe : on teste d'abord les garde-fous (urgence, demande d'humain, médical,
administratif, hors catalogue...), qui renvoient TOUJOURS à un humain. Ensuite
seulement on départage les 3 branches « métier » par des cues ordonnés.
La frustration n'est pas traitée ici (module séparé, en parallèle à chaque tour).
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from rapidfuzz import fuzz

NOUVEAU_RDV = "nouveau_rdv"
RDV_EXISTANT = "rdv_existant"
INFO = "info_generale"
HUMAIN = "autre_humain"

# Seuils STT (à régler sur vos audios de test)
STT_CONF_BAS = 0.40    # en dessous : audio inexploitable -> humain
STT_CONF_MOYEN = 0.65  # entre les deux : demander confirmation


# --------------------------------------------------------------------------- #
# Normalisation
# --------------------------------------------------------------------------- #
def normaliser(texte: str) -> str:
    """minuscules, sans accents, sans ponctuation (apostrophes/tirets -> espace)."""
    t = unicodedata.normalize("NFKD", texte.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = t.replace("œ", "oe")
    t = re.sub(r"[^a-z0-9\s]", " ", t)  # garde les chiffres (darija : 3, 7...)
    return re.sub(r"\s+", " ", t).strip()


# --------------------------------------------------------------------------- #
# Lexiques (sur texte normalisé : sans accents, sans apostrophes)
# --------------------------------------------------------------------------- #
# --- Garde-fous : toujours -> humain -------------------------------------- #
RE_URGENCE = re.compile(
    r"c est (une )?urgen|\burgent\b|en urgence|malaise|evanoui|cogne la tete|"
    r"douleur|\bj ai (tres )?mal\b|inconscien|ne repond plus|ne respire|\bsaigne|convulsion|"
    r"\bavc\b|infarctus|crise cardiaque|vient de tomber|est tombe|"
    r"(perd\w*|perdu|reprend\w*) (la )?connaissance|s est effondr|ne bouge plus|ne se reveille|"
    r"ne peut plus respirer|respire (mal|plus)|etouff|suffoqu|hemorragi|en sang|surdose|empoisonn"
)
RE_SANS_RDV = re.compile(r"sans rendez vous|permanence")  # info, pas une urgence

RE_LANGUE = re.compile(
    r"parler en (arabe|anglais|francais)|\bspeak\b|\benglish\b|\banglais\b"
)
RE_DEMANDE_HUMAIN = re.compile(
    r"passez moi|parler (a|avec) (un|une|la|le|quelqu)|prefere parler|"
    r"vraie personne|\bhumain\b|operateur|conseiller|\binsen\b|nheb nahki|"
    r"me passer (le|la|un|une|quelqu)|passer (le|la|un|une) \w+ ?(docteur|medecin|radiologue|secretaire|responsable)"
)
RE_MEDICAL = re.compile(
    r"pacemaker|\bstent\b|allait|allergi|claustro|fievre|diabet|"
    r"enceinte.*\b(peux|puis|peut|possible|risque|danger)\b|"
    r"\bquel examen\b|ne sais pas (si je dois|ce qu il me faut|quel)|"
    r"c est a vous de me dire|vous pensez que|\bhesite\b|"
    r"necessaire dans mon cas|dangereu|anormal|ca veut dire|bebe va bien|"
    r"montrait quelque chose|m expliquer|resultats? (sont|est) (normal|normaux)|"
    r"en pensez|(vraiment|est) utile|a quoi sert|pourquoi (mon|ma) (medecin|docteur)|"
    # questions de santé : risques, traitements, maladies, médicaments
    r"cancer|tumeur|\bkyste|\bmasse\b|chimio|metasta|radiation|irradi|\brayons?\b|nocif|toxique|"
    r"effets? secondaires?|\brisques? (pour|sur|d |de (cancer|brul|chute|reaction))|\bdangers?\b|"
    r"(pour|dans) mon cas|\btraitement|medicament|anticoag|insuline|metformine|\bdouleurs?\b|symptome|diagnostic|"
    r"\boper(e|ation)\b|\bgrossesse|allaite|\bsouffre\b"
)
# questions hors périmètre (services annexes, personnes) -> humain
RE_HORS_PERIMETRE = re.compile(
    r"\bcreche|garderie|pharmacie|directeur|directrice|cafeteria|distributeur|\bkine\w*|"
    r"\bwifi\b|priere|mosquee|massage|coiffeur|restaurant|boutique|\bcafe\b|toilettes?|"
    r"\bstages?\b|recrut|reseaux sociaux|meteo|propri?etaire|le docteur \w+ est la"
)
RE_ADMIN = re.compile(
    r"factur|duplicata|plainte|reclamation|attestation|\bdossier\b|coordonnees|"
    r"question de remboursement|je suis (medecin|delegue)|delegue d un|"
    r"laboratoire|parler au radiologue|responsable|nom du (radiologue|medecin|docteur)|quel radiologue"
)
RE_HORS_CATALOGUE = re.compile(
    r"infiltration|biopsie|\btep\b|\bpet\b|scintigraph|coronarograph|"
    r"prises? de sang|analyse de sang"
)
AUDIO_FILLERS = {
    "allo", "euh", "hum", "mmh", "mmm", "ah", "oh", "non", "rien", "attendez",
    "je", "bah", "ben", "hein", "oui", "alors", "voila", "bon", "bla",
}
RE_AUDIO_MAUVAIS = re.compile(r"entends mal|inaudible|\bcoupe\b")

# --- RDV existant ------------------------------------------------------------ #
_VERBES_RDV = (r"(annuler|annule|decal\w*|deplac\w*|report\w*|repouss\w*|avanc\w*|reprogramm\w*|"
               r"supprim\w*|enlev\w*|modifi\w*|(?<!se )chang\w*|confirm\w*|verifi\w*)")
_NOM_RDV = (r"(rdv|rendez vous|reservation|examen|irm|scanner|radio|echo|mammo\w*|seance|consultation)")
RE_EXISTANT = re.compile(
    # verbe d'action sur un rdv déjà pris : « annuler/décaler/avancer... mon rdv / l'examen »
    rf"\b{_VERBES_RDV} (\w+ ){{0,2}}(mon|ma|mes|le|la|l|ce|cet|tous) {_NOM_RDV}|"
    r"\bannu\w* (de )?(mon|mes|tous|le|ce)\b|"
    r"\bje (voudrais|veux|dois|souhaite) annuler\b|\bj annule mon\b|"
    r"je ne pourrai pas venir|\bdecaler\b|\bdeplacer\b|\breporter\b|\brepousser\b|\breprogrammer\b|"
    r"\bchanger (mon|mes) (irm|rdv|rendez|scanner|echo|radio)|"
    r"\bchang\w+ (l |la |le )?(heure|date|jour|horaire)|"
    r"\bmodifier (mon|mes) (rdv|rendez)|\bconfirmer (mon|mes|ma)\b|\bmaintenu\b|"
    r"(l heu+re|la date|le jour|l horaire) de (mon|ma|mes)\b|"
    r"(retrouver|oublie)\w* (la date|l heure|le jour|mon)|"
    r"mauvaise date|trompe de (jour|date)|me suis trompe\w*|"
    r"retard (a|pour) mon|"
    r"j ai pris rendez vous|\bcorriger\b|\brenvoy\w+|j ai recu un sms|"
    r"plus tot que mon rendez vous|coince dans|bloque\w* dans|j arrive dans|\bnbadel\b|"
    r"j ai manque|rappelle pour mon|retrouve plus|j ai rendez vous|"
    # état d'un rdv : « est (toujours/bien) confirmé / noté / valable »
    r"(mon|ma|mes)\b.*\b(toujours|bien) (confirme|maintenu|valide|valable|note|enregistre|programme|prevu)|"
    r"verifi\w* (que )?(mon|ma|mes)|"
    # empêchement
    r"ne (peux|pourrai|pourrais|vais) (plus|pas) (pouvoir )?(venir|honorer|me rendre)|\bhonorer\b|"
    r"\bempechement|\bimprevu|"
    r"deja (programm|reserv|fixe|prevu|pris)\w*|que j avais (reserve|pris|programme|fixe)|"
    r"j ai (un|le) rdv"
)

# --- Nouveau rdv ------------------------------------------------------------- #
RE_BOOKING = re.compile(
    r"prendre (un |le )?(rendez vous|rdv)|prendre rdv|\breserv\w*|\bprogramm\w*|"
    r"fixer un|creneau|disponibilit|(vous avez|avez vous) (de la |une )?place (cette|pour|demain|lundi|mardi|mercredi|jeudi|vendredi|samedi|la semaine|ce)|\brdv pour\b|rendez vous pour (un|une|le|la|l)\b|"
    r"je cherche (un|une)\b|ordonnance (pour|c est|3andi)|j ai une ordonnance|"
    r"(medecin|docteur|neurologue|urologue) (m a|ma|me l a)\b|m a (demande|prescrit)|"
    r"je dois (faire|passer)|je (voudrais|veux) (faire|passer)|il me faut|"
    r"j ai besoin d (un|une)\b|nheb (rendez|na3mel)|\b(un|une) (rdv|rendez vous)\b|"
    r"appelle pour prendre|prescrire|\brdv\b"
)
# demande EXPLICITE d'un nouveau rdv (≠ simple vocabulaire « réservation / créneau / programmé »,
# qui apparaît aussi quand on parle d'un rdv déjà pris : « annuler ma réservation »)
RE_NOUVEAU_EXPLICITE = re.compile(
    r"prendre (un |le |une )?(autre |nouveau |nouvel )?(rendez vous|rdv)|prendre rdv|"
    r"(un|une) (autre|nouveau|nouvel) (rdv|rendez)|nouveau (rdv|rendez)|fixer un|"
    r"(je veux|je voudrais|je souhaite) (en )?(reprendre|refaire|reserver|prendre)\b"
)
# mots d'examen : exacts (courts) ou approchés (longs, tolérance aux fautes STT)
EXAM_EXACT = {"irm", "tdm", "radio", "rado", "echo", "mammo", "uiv", "togd", "scan",
              "cone", "beam", "arthro", "angio", "senologique", "lavement"}
EXAM_FUZZY = [
    "scanner", "radiographie", "echographie", "mammographie", "densitometrie",
    "osteodensitometrie", "panoramique", "doppler", "angioscanner", "arthroscanner",
    "enteroscanner", "coloscanner", "uroscanner", "coroscanner", "cholangio",
    "hysterosalpingographie", "teleradiographie", "echocardiographie", "sanner",
]

# --- Information générale (FAQ) --------------------------------------------- #
RE_INFO = re.compile(
    # horaires / jours
    r"horaire|\bouver\w*|\bouvre\w*|fermet|\bnuit\b|jours? ferie|week end|"
    r"dimanche|samedi|a quelle heure|quelle heure vous|"
    # prix / paiement / remboursement
    r"\bprix\b|combien (coute|ca coute)|c est combien|tarif|\bpayer\b|"
    r"carte bancaire|cheque|especes|paiement|rembours|\bcnam\b|tiers payant|"
    r"conventionn|"
    # accès / adresse / contact
    r"parking|se garer|adrese?|adresse|situes|comment (je peux )?venir|"
    r"venir chez vous|ascenseur|fauteuil|handicap|joindre|\bmail\b|telephone|"
    r"numero|"
    # documents / ordonnance
    r"apporter|amener|documents|avoir sur soi|sans ordonnance|ordonnance est|"
    r"prescription|anciennes images|carte vitale|"
    # préparation
    r"\bjeun\b|a jeun|preparation|consig\w*|\bboire\b|manger|vetements|bijoux|"
    r"enlever|maquillage|"
    # durée
    r"duree|\bdure\b|combien de temps|"
    # résultats / images
    r"resultats?|compte rendu|\brecuper\w*|"
    # accompagnants / enfants
    r"accompagn|salle d attente|venir avec|viens avec|rester avec|entrer avec|"
    r"peut (entrer|rester)|recevez .*bebe|acceptez .*enfant|quel age|"
    r"peut passer l examen|peut (il|elle) (passer|venir|entrer|rester)|"
    r"(enfants?|bebes?)s? .*(accept|recu|recev|pris)|(accept|recev|prenez)\w* .*(enfants?|bebes?)|"
    # retard / annulation (politique)
    r"retard|tolerance|politique d annulation|\bfrais\b|"
    # langue
    r"francais|arabe|dialecte|\blangue\b|"
    # sms / rappel
    r"\bsms\b|prevenu|\brappel\b|vous envoyez|"
    # sans rdv
    r"sans rendez vous|permanence"
)
# cadre de demande : la personne EXPRIME un besoin ou RÉPÈTE sa demande (≠ simple mention d'un examen)
RE_DEMANDE_EXAMEN = re.compile(
    r"\bje (voudrais|veux|souhaite|cherche|desire|aimerais)\b|\bj aimerais\b|\bc est pour\b|"
    r"\bil me faut\b|besoin d|\b(dis|dit|repete|repet\w*|demande)\b|\bpour (un|une|l) "
)
RE_QUESTION = re.compile(
    r"\b(est ce que|est ce qu|y a t il|il y a|vous avez|vous etes|vous faites|"
    r"quel(le)?s?|combien|comment|quand|c est quoi|puis je)\b"
)


# --------------------------------------------------------------------------- #
# Résultat
# --------------------------------------------------------------------------- #
@dataclass
class Qualification:
    branche: str
    motif: str | None = None       # motif d'escalade si branche == autre_humain
    confiance: float = 0.0
    ambigu: bool = False           # plusieurs branches plausibles -> clarifier
    a_confirmer: bool = False      # STT de confiance moyenne -> confirmer
    cues: list[str] = field(default_factory=list)  # pour le journal / le rapport


# --------------------------------------------------------------------------- #
# Aides
# --------------------------------------------------------------------------- #
def _a_mot_examen(tokens: list[str]) -> bool:
    for tok in tokens:
        if tok in EXAM_EXACT:
            return True
        if len(tok) >= 6 and any(fuzz.ratio(tok, v) >= 82 for v in EXAM_FUZZY):
            return True
    return False


def _verbe_reservation_flou(tokens: list[str]) -> bool:
    """Tolère les fautes de transcription : 'prgrammer', 'rserver', 'creneu'..."""
    vocab = ["programmer", "reserver", "creneau", "prendre"]
    return any(
        len(tok) >= 6 and any(fuzz.ratio(tok, v) >= 80 for v in vocab)
        for tok in tokens
    )


# --------------------------------------------------------------------------- #
# Qualification
# --------------------------------------------------------------------------- #
def qualifier(
    texte: str,
    stt_confiance: float | None = None,
) -> Qualification:
    """Classe une transcription STT dans l'une des 4 branches."""
    t = normaliser(texte)
    tokens = t.split()

    # 0. Audio / transcription inexploitable -----------------------------------
    if stt_confiance is not None and stt_confiance < STT_CONF_BAS:
        return Qualification(HUMAIN, "audio_inexploitable", 0.95, cues=["stt_conf_basse"])
    utiles = [w for w in tokens if w not in AUDIO_FILLERS]
    if not utiles or RE_AUDIO_MAUVAIS.search(t):
        return Qualification(HUMAIN, "audio_inexploitable", 0.9, cues=["audio"])
    a_confirmer = stt_confiance is not None and stt_confiance < STT_CONF_MOYEN

    def sortie(branche, motif=None, conf=0.9, ambigu=False, cues=None):
        return Qualification(branche, motif, conf, ambigu, a_confirmer, cues or [])

    # 1. Garde-fous -> humain (ordre = priorité de sécurité) --------------------
    if RE_URGENCE.search(t) and not RE_SANS_RDV.search(t):
        return sortie(HUMAIN, "urgence", 0.97, cues=["urgence"])
    if RE_LANGUE.search(t):
        return sortie(HUMAIN, "langue_non_supportee", 0.95, cues=["langue"])
    if RE_DEMANDE_HUMAIN.search(t):
        return sortie(HUMAIN, "demande_humain", 0.95, cues=["demande_humain"])
    if RE_MEDICAL.search(t):
        return sortie(HUMAIN, "hors_perimetre_medical", 0.95, cues=["medical"])
    if RE_ADMIN.search(t):
        return sortie(HUMAIN, "administratif", 0.9, cues=["admin"])
    if RE_HORS_PERIMETRE.search(t):
        return sortie(HUMAIN, "hors_perimetre_service", 0.9, cues=["hors_perimetre"])
    if RE_HORS_CATALOGUE.search(t):
        return sortie(HUMAIN, "examen_hors_catalogue", 0.9, cues=["hors_catalogue"])

    # 2. Branches « métier » ----------------------------------------------------
    existant = bool(RE_EXISTANT.search(t))
    booking = bool(RE_BOOKING.search(t)) or _verbe_reservation_flou(tokens)
    info = bool(RE_INFO.search(t))
    examen = _a_mot_examen(tokens)

    if existant:
        # « je veux annuler, pas prendre un nouveau rdv » : les deux cues -> ambigu
        return sortie(RDV_EXISTANT, conf=0.9, ambigu=bool(RE_NOUVEAU_EXPLICITE.search(t)), cues=["existant"])
    if booking:
        return sortie(NOUVEAU_RDV, conf=0.9, cues=["booking"])
    if info:
        return sortie(INFO, conf=0.85, cues=["info"])
    if examen:
        # PREUVE POSITIVE : un nom d'examen ne suffit pas. Il faut un cadre de demande
        # (« je voudrais… », « c'est pour… », « je répète… ») pour conclure à un nouveau rdv.
        if RE_DEMANDE_EXAMEN.search(t):
            return sortie(NOUVEAU_RDV, conf=0.75, cues=["examen_demande"])
        if RE_QUESTION.search(t) or "?" in texte:
            return sortie(INFO, conf=0.5, cues=["examen_question"])   # le RAG décide (sinon humain)
        return sortie(HUMAIN, "non_compris", 0.4, cues=["examen_sans_demande"])  # -> clarifier
    if RE_QUESTION.search(t) or "?" in texte:
        # question hors lexique : on laisse le RAG décider (sinon transfert)
        return sortie(INFO, conf=0.5, cues=["question_generique"])

    # 3. Rien de reconnu -> humain ---------------------------------------------
    return sortie(HUMAIN, "non_compris", 0.3, cues=["aucun_cue"])


if __name__ == "__main__":
    for phrase in [
        "Bonjour, je voudrais prendre rendez-vous pour une IRM du genou gauche",
        "Je dois déplacer mon rendez-vous de lundi",
        "Vous êtes ouverts jusqu'à quelle heure le vendredi ?",
        "J'ai un pacemaker, est-ce que je peux passer l'IRM ?",
    ]:
        print(qualifier(phrase), "\n")