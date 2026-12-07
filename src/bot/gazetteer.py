"""Bot niveau 1 : gazetteer du catalogue + recherche floue (sans LLM).

    texte STT ──► analyser() ──► modalités (filtre A) + latéralité + injection + mots du domaine
                  noter()    ──► score de chaque examen du catalogue (filtre B), entre 0 et 1

Principe du score (par « phrase » de l'examen : libellé, parties du libellé, mots-clés) :
    couverture_requête = part (pondérée IDF) des mots du patient expliqués par l'examen (toutes ses phrases)
    couverture_phrase  = part (pondérée IDF) de la phrase retrouvée dans ce qu'a dit le patient
    score_phrase       = F1(couverture_requête, couverture_phrase) x facteur (libellé/groupe 1.0, mot-clé < 1)
    score_examen       = max des phrases, puis x facteur « injection »
Un examen plus spécifique que la demande (« avec injection », « dynamique », « haute résolution »)
est donc pénalisé tant que le patient ne l'a pas dit : la demande de base gagne.

Les mots du patient hors vocabulaire du catalogue (« bonjour », « semaine », « merci »...) sont ignorés.
Les fautes de frappe / STT sont corrigées par RapidFuzz sur le vocabulaire du catalogue uniquement,
et jamais sur un mot courant du français (data/lexique_fr.txt) pour éviter « matin » -> « main ».
"""
from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path

from rapidfuzz import fuzz, process

from src.nlu.qualification import normaliser

# --------------------------------------------------------------------------- #
# Constantes linguistiques (sur texte normalisé : sans accents ni ponctuation)
# --------------------------------------------------------------------------- #
STOP = frozenset("""a au aux avec ce ces cet cette c d de des du en et l la le les ou par pour sans sur un une
je j m me mon ma mes ton ta tes sa son ses tu il elle on nous vous ils elles ai as est es suis sont ont avons avez
qu que qui quoi y n ne pas plus se s t si dans chez ya ahla salam bonjour bonsoir salut allo merci svp""".split())

PREFIXES = ("angio", "arthro", "entero", "colo", "uro", "coro", "cholangio")
RE_COMPOSE = re.compile(r"\b(" + "|".join(PREFIXES) + r")(scanner|irm|tdm)\b")  # angioscanner -> angio scanner

MOTS_LAT = frozenset({"gauche", "droite", "droit", "bilateral", "bilaterale", "bilateraux", "deux"})
MOTS_INJ = frozenset({"injection", "injecte", "injectee", "produit", "contraste", "gado", "gadolinium"})
SYN = {"1er": "premier", "1ere": "premier", "2eme": "deuxieme", "2e": "deuxieme",
       "3eme": "troisieme", "3e": "troisieme"}

# mots courants à ne jamais « corriger » vers le vocabulaire médical (en plus de data/lexique_fr.txt)
LEXIQUE_DE_BASE = frozenset("""matin soir demain semaine mois lundi mardi mercredi jeudi vendredi samedi dimanche
prochain prochains prochaine jours jour possible disponibilites creneau rendez vous decembre novembre janvier
ordonnance medecin docteur madame monsieur controle fin debut heure heures apres avant tard tot meme autre""".split())

# mots qui précisent un examen sans désigner une région : poids réduit, et jamais un « ancrage » à eux seuls
MODIFICATEURS = frozenset("""face profil charge debout dynamique flexion extension haute resolution triphasique
complet entier premier deuxieme troisieme bas haut""".split())
POIDS_MODIFICATEUR = 0.35
RE_AVANT = re.compile(r"\bavant (bras|pied)\b")        # « avant-bras » : sinon « avant la fin du mois » le pollue

RE_SANS_INJ = re.compile(r"\bsans (?:injection|produit|contraste|gado\w*)\b")
RE_INJ = re.compile(r"\b(?:injection|injecte\w*|produit|contraste|gado\w*)\b")
RE_LAT_B = re.compile(r"\b(?:deux cotes?|bilateral\w*|des deux|les deux|droite? et (?:a )?gauche|gauche et (?:a )?droite?)\b")
RE_LAT_G = re.compile(r"\bgauche\b")
RE_LAT_D = re.compile(r"\bdroite?\b")
RE_FAUX_DROIT = re.compile(r"\b(?:ai|a|avoir|tout) (?:le )?droit\b")
# « côté droit », « des deux côtés » = latéralité ; « côtes » (os) reste un mot du domaine
RE_COTE_LAT = re.compile(r"\b(?:(?:du|de|au|sur le) )?cote (?=droit|gauche)")
RE_DEUX_COTES = re.compile(r"\b(?:des )?deux cotes?\b")

FACTEUR_LIBELLE = 1.0
FACTEUR_MOT_CLE = 0.85
FACTEUR_GROUPE = 0.92         # entre mot-clé et libellé : départage « épaule » de « arthro-épaule »
QUALITE_STEM = 0.9           # mot retrouvé via sa racine (pluriel, féminin) plutôt que tel quel


def racine(tok: str) -> str:
    """Racine grossière (pluriel, féminin) : cervicales -> cervical, pelvienne -> pelvien."""
    t = tok
    if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        t = t[:-1]
    if len(t) > 4 and t.endswith("e"):
        t = t[:-1]
    if len(t) > 4 and t.endswith("nn"):
        t = t[:-1]
    return t


def detecter_lateralite(texte_norm: str) -> str | None:
    t = RE_FAUX_DROIT.sub(" ", texte_norm)
    if RE_LAT_B.search(t):
        return "B"
    g, d = RE_LAT_G.search(t), RE_LAT_D.search(t) or re.search(r"\bdroit\b", t)
    if g and d:
        return "B"
    return "G" if g else "D" if d else None


_MOTS_LAT_CIBLES = ("gauche", "droite", "bilateral")


def corriger_lateralite(texte_norm: str) -> str:
    """Corrige les fautes de frappe sur les mots de latéralité (« gaucse » -> « gauche »).
    Seuls les mots d'au moins 5 lettres, de même initiale et très proches sont corrigés."""
    from rapidfuzz import fuzz
    sortie = []
    for w in texte_norm.split():
        if len(w) >= 5 and w not in ("gauche", "droite", "droit", "droits", "droites"):
            for cible in _MOTS_LAT_CIBLES:
                if w[0] == cible[0] and abs(len(w) - len(cible)) <= 2 and fuzz.ratio(w, cible) >= 80:
                    w = cible
                    break
        sortie.append(w)
    return " ".join(sortie)


def detecter_injection(texte_norm: str) -> bool | None:
    if RE_SANS_INJ.search(texte_norm):
        return False
    return True if RE_INJ.search(texte_norm) else None


# --------------------------------------------------------------------------- #
# Structures
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Phrase:
    facteur: float
    raws: frozenset
    stems: frozenset
    origine: str                      # "libelle" | "mots_cles"


@dataclass(frozen=True)
class Examen:
    id: str
    slug: str
    modalite: str
    region: str
    libelle: str
    lat_requise: bool
    lats: tuple
    contraste: str                    # non | oui | optionnel
    groupe: str
    inj_libelle: bool                 # « avec injection » dans le libellé
    sans_inj_libelle: bool            # « sans injection » dans le libellé
    phrases: tuple
    securite: tuple = ()              # questions de sécurité pré-examen (catalogue : irm|contraste|grossesse)
    preparation: str = "aucune"
    duree_min: int = 0
    prescription: bool = True


@dataclass
class Analyse:
    texte: str
    propre: str                       # texte normalisé + corrigé
    modalites: tuple                  # modalités dites par le patient (filtre A)
    lateralite: str | None
    injection: bool | None
    contenu: tuple                    # ((mot, racine), ...) mots du domaine retenus


@dataclass
class Candidat:
    examen: Examen
    score: float
    via: str                          # phrase qui a fait le score


# --------------------------------------------------------------------------- #
class Gazetteer:
    def __init__(self, catalogue: str = "data/catalogue.csv", modalites: str = "data/modalites.csv",
                 lexique: str | None = "data/lexique_fr.txt", facteur_mot_cle: float = FACTEUR_MOT_CLE,
                 facteur_groupe: float = FACTEUR_GROUPE):
        self.facteur_mot_cle, self.facteur_groupe = facteur_mot_cle, facteur_groupe
        self._charger_modalites(modalites)
        self.lexique = set(LEXIQUE_DE_BASE)
        if lexique and Path(lexique).exists():
            self.lexique |= {m.strip() for m in Path(lexique).read_text(encoding="utf-8").splitlines() if m.strip()}
        self.examens: list[Examen] = []
        self._charger_catalogue(catalogue)
        self._indexer()

    # ------------------------------ chargement ------------------------------ #
    def _charger_modalites(self, path: str) -> None:
        self.alias_tok: dict[str, str] = {}      # mot (ou racine) -> modalité canonique
        self.alias_phr: list[tuple[str, str]] = []
        self.modalites: list[str] = []
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                canon = row["modalite"].strip()
                self.modalites.append(canon)
                for alias in row["alias"].split("|"):
                    a = normaliser(alias)
                    if not a:
                        continue
                    if " " in a:
                        self.alias_phr.append((a, canon))
                    else:
                        self.alias_tok[a] = canon
                        self.alias_tok[racine(a)] = canon
        self.alias_phr.sort(key=lambda p: -len(p[0]))

    def _tokeniser(self, texte: str, corriger: bool) -> tuple[list[str], list[str], str]:
        """-> (mots hors mots-modalité, modalités dites, texte complet corrigé)."""
        t = RE_COMPOSE.sub(r"\1 \2", normaliser(texte))
        t = RE_AVANT.sub(r"avant\1", RE_DEUX_COTES.sub(" bilateral ", RE_COTE_LAT.sub(" ", t)))
        mods: list[str] = []
        for phrase, canon in self.alias_phr:
            if re.search(rf"\b{re.escape(phrase)}\b", t):
                t = re.sub(rf"\b{re.escape(phrase)}\b", " ", t)
                mods.append(canon)
        mots = [SYN.get(w, w) for w in t.split()]
        if corriger:
            mots = [self._corriger(w) for w in mots]
        sortie: list[str] = []
        i = 0
        while i < len(mots):
            w = mots[i]
            canon = self.alias_tok.get(w) or self.alias_tok.get(racine(w))
            if canon:
                # négation : « pas une radio, un scanner » -> la radio n'est pas demandée
                j = len(sortie) - 1
                while j >= 0 and sortie[j] in {"une", "un", "de", "d", "du", "la"}:
                    j -= 1
                if not (j >= 0 and sortie[j] == "pas"):
                    mods.append(canon)
            else:
                sortie.append(w)
            i += 1
        complet = " ".join(mots)
        return sortie, list(dict.fromkeys(mods)), complet

    def _phrases(self, libelle: str, mots_cles: str, groupe: str = "") -> tuple:
        morceaux = [libelle]
        sans_par = re.sub(r"\([^)]*\)", " ", libelle)
        morceaux += [sans_par] + re.findall(r"\(([^)]*)\)", libelle)
        sources = [(m, FACTEUR_LIBELLE, "libelle") for m in morceaux]
        sources += [(k, self.facteur_mot_cle, "mots_cles") for k in mots_cles.split("|") if k.strip()]
        # `groupe` = nom canonique de la région/du geste (cerebral, lombaire, bassin_osseux...) : à peine sous un libellé
        g = [w for w in groupe.replace("_", " ").split() if len(w) >= 3]
        if g and len(g) <= 3:
            sources.append((" ".join(g), self.facteur_groupe, "groupe"))
        out, vus = [], set()
        for texte, facteur, origine in sources:
            mots, _, _ = self._tokeniser(texte, corriger=False)
            mots = [w for w in mots if w not in STOP and w not in MOTS_LAT and w not in MOTS_INJ and not w.isdigit()]
            if not mots:
                continue
            cle = (facteur, tuple(sorted(set(mots))))
            if cle in vus:
                continue
            vus.add(cle)
            out.append(Phrase(facteur, frozenset(mots), frozenset(racine(w) for w in mots), origine))
        return tuple(out)

    def _charger_catalogue(self, path: str) -> None:
        with open(path, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                lib_norm = normaliser(r["examen"])
                self.examens.append(Examen(
                    id=r["id"], slug=r["slug"], modalite=r["modalite"], region=r["region"], libelle=r["examen"],
                    lat_requise=r["lateralite_requise"].strip().lower() == "oui",
                    lats=tuple(x for x in r["lateralites_possibles"].split("|") if x),
                    contraste=r["contraste"].strip().lower(), groupe=r["groupe"],
                    inj_libelle=bool(re.search(r"\bavec injection\b", lib_norm)),
                    sans_inj_libelle=bool(RE_SANS_INJ.search(lib_norm)),
                    phrases=self._phrases(r["examen"], r["mots_cles"], r["groupe"]),
                    securite=tuple(x for x in r["securite_requise"].split("|") if x),
                    preparation=r["preparation"].strip().lower(),
                    duree_min=int(r["duree_min"] or 0),
                    prescription=r["prescription_requise"].strip().lower() == "oui"))

    def _indexer(self) -> None:
        n = len(self.examens)
        df: dict[str, int] = {}
        raws: set[str] = set()
        for ex in self.examens:
            stems = set()
            for p in ex.phrases:
                stems |= p.stems
                raws |= p.raws
            for s in stems:
                df[s] = df.get(s, 0) + 1
        self.modif = frozenset(racine(m) for m in MODIFICATEURS)
        self.poids = {s: math.log(1 + n / d) * (POIDS_MODIFICATEUR if s in self.modif else 1.0)
                      for s, d in df.items()}
        self.domaine = frozenset(self.poids)                      # racines du domaine
        # vocabulaire de correction : mots du catalogue + mots-modalité + latéralité + injection
        voc = set(raws) | set(MOTS_LAT) | set(MOTS_INJ) | {a for a in self.alias_tok if " " not in a}
        voc = {w for w in voc if len(w) >= 4 and w not in STOP}
        self.vocab = frozenset(voc)
        self._vocab_par_initiale: dict[str, list[str]] = {}
        for w in sorted(voc):
            self._vocab_par_initiale.setdefault(w[0], []).append(w)
        self.par_id = {ex.id: ex for ex in self.examens}
        self._union = {ex.id: (frozenset().union(*(p.raws for p in ex.phrases)),
                               frozenset().union(*(p.stems for p in ex.phrases))) for ex in self.examens}

    # ------------------------------ correction ------------------------------ #
    def _corriger(self, w: str) -> str:
        if len(w) < 4 or w.isdigit() or w in self.vocab or w in self.lexique or w in STOP:
            return w
        cut = 88 if len(w) == 4 else 84 if len(w) <= 6 else 82
        m = process.extractOne(w, self._vocab_par_initiale.get(w[0], ()), scorer=fuzz.ratio, score_cutoff=cut)
        # une faute de frappe change la longueur de 1 au plus : « massage » ne devient jamais « masse »
        return m[0] if m and abs(len(m[0]) - len(w)) <= 1 else w

    # ------------------------------- analyse -------------------------------- #
    def analyser(self, texte: str) -> Analyse:
        mots, mods, complet = self._tokeniser(texte, corriger=True)
        contenu, vus = [], set()
        for w in mots:
            if w in STOP or w in MOTS_LAT or w in MOTS_INJ or w.isdigit():
                continue
            r = racine(w)
            if r in self.domaine and r not in vus:
                vus.add(r)
                contenu.append((w, r))
        return Analyse(texte, complet, tuple(mods), detecter_lateralite(complet) or detecter_lateralite(corriger_lateralite(complet)),
                       detecter_injection(complet),
                       tuple(contenu))

    # -------------------------------- score --------------------------------- #
    @staticmethod
    def _facteur_injection(ex: Examen, inj: bool | None) -> float:
        if inj is True:
            if ex.inj_libelle:
                return 1.0
            return {"oui": 0.97, "optionnel": 0.88}.get(ex.contraste, 0.75)
        if inj is False:
            if ex.inj_libelle:
                return 0.5
            return 0.85 if (ex.contraste == "oui" and not ex.sans_inj_libelle) else 1.0
        return 0.88 if ex.inj_libelle else 1.0

    def noter(self, a: Analyse, restreindre: set | None = None) -> list[Candidat]:
        """Filtre A (modalité dite) puis filtre B (score) -> candidats triés, meilleur d'abord."""
        if not a.contenu:
            return []
        wq = {r: self.poids[r] for _, r in a.contenu}
        total_q = sum(wq.values())
        ancres = {r for _, r in a.contenu if r not in self.modif}      # mots de région : au moins un doit être expliqué
        sortie: list[Candidat] = []
        for ex in self.examens:
            if a.modalites and ex.modalite not in a.modalites:
                continue
            if restreindre is not None and ex.id not in restreindre:
                continue
            # couverture de la demande : un mot du patient est « expliqué » s'il apparaît dans n'importe
            # quelle phrase de l'examen (libellé OU mot-clé), pas seulement dans la phrase qui score
            u_raws, u_stems = self._union[ex.id]
            if ancres and not (ancres & u_stems):
                continue
            inter_u = sum((1.0 if raw in u_raws else QUALITE_STEM) * wq[r] for raw, r in a.contenu
                          if raw in u_raws or r in u_stems)
            cq = inter_u / total_q
            meilleur, via = 0.0, ""
            for p in ex.phrases:
                hit_p = sum((1.0 if raw in p.raws else QUALITE_STEM) * wq[r] for raw, r in a.contenu
                            if raw in p.raws or r in p.stems)
                if hit_p == 0:
                    continue
                cp = min(1.0, hit_p / sum(self.poids[s] for s in p.stems))
                s_phrase = 2 * cq * cp / (cq + cp) * p.facteur
                if s_phrase > meilleur:
                    meilleur, via = s_phrase, p.origine
            if meilleur > 0:
                sortie.append(Candidat(ex, meilleur * self._facteur_injection(ex, a.injection), via))
        sortie.sort(key=lambda c: (-c.score, c.examen.id))
        return sortie


if __name__ == "__main__":
    g = Gazetteer()
    for phrase in ["Je voudrais une IRM du genou gauche", "un scanner du gnou", "bonjour une radiograpphie du poignet",
                   "IRM de la colonne", "TDM thoraco-abdomino-pelvien", "un angioscanner des vaisseaux du cou"]:
        a = g.analyser(phrase)
        top = g.noter(a)[:3]
        print(f"{phrase!r}\n  mod={a.modalites} lat={a.lateralite} inj={a.injection} mots={[m for m, _ in a.contenu]}")
        for c in top:
            print(f"   {c.score:.2f} {c.examen.id} {c.examen.libelle} ({c.via})")