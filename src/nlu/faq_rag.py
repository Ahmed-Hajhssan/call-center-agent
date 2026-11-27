"""RAG simple sur la FAQ (branche « information générale »), sans LLM.

Format de data/faq.csv : id, theme, question, reponse, transfert_si_doute (fichier d'origine, non modifié).
Synonymes optionnels dans data/faq_mots_cles.csv (id, mots_cles), fusionnés au chargement.

Retrieval : TF-IDF sur n-grammes de caractères (robuste aux fautes du STT). Chaque entrée de FAQ
est représentée par sa question canonique + les phrases d'APPRENTISSAGE (split `train` uniquement)
du dataset qui portent son faq_id. Le score d'une entrée = meilleure similarité parmi ses documents.

La réponse est lue telle quelle dans la FAQ : aucune génération, donc aucune invention possible.
Si aucune entrée n'est assez proche -> pas de réponse -> transfert humain.
`transfert_si_doute = 1` (ex. préparation avant l'examen) : on exige en plus une confiance élevée
et une marge nette sur la 2e entrée, sinon on transfère plutôt que de risquer une mauvaise consigne.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from src.nlu.qualification import normaliser

FAQ_PATH = Path("data/faq.csv")
EXEMPLES_PATH = Path("data/phrases_patient.csv")
PARAPHRASES_PATH = Path("data/faq_paraphrases.csv")       # optionnel : faq_id, phrase
HORS_PERIMETRE_PATH = Path("data/faq_hors_perimetre.csv") # optionnel : phrase (questions SANS réponse)
MOTS_CLES_PATH = Path("data/faq_mots_cles.csv")   # optionnel : id, mots_cles (synonymes)

AUCUNE = "__aucune__"   # classe « question hors FAQ » (exemples négatifs du train)
SEUIL = 0.20          # score minimal pour répondre
SEUIL_DOUTE = 0.45    # score minimal si l'entrée est marquée transfert_si_doute
MARGE_DOUTE = 0.10    # écart minimal avec la 2e entrée si transfert_si_doute

STOPWORDS = {
    "je", "j", "vous", "tu", "il", "elle", "on", "nous", "me", "m", "moi", "ma", "mon", "mes",
    "est", "ce", "que", "qu", "y", "a", "t", "le", "la", "les", "l", "un", "une", "des", "de",
    "du", "d", "en", "et", "au", "aux", "dans", "sur", "pour", "pas", "peut", "peux", "puis",
    "pouvez", "dites", "bonjour", "bonsoir", "svp", "s", "plait", "si", "ca", "c", "quoi",
    "faut", "dois", "doit", "avez", "etes", "ai", "avoir", "etre", "se", "chez", "ou",
    "salam", "allo", "excusez", "merci",
}


def _prepare(texte: str) -> str:
    return " ".join(w for w in normaliser(texte).split() if w not in STOPWORDS)


@dataclass
class FAQMatch:
    faq_id: str | None
    score: float
    reponse: str | None
    second_score: float
    accepte: bool          # on peut répondre directement
    doute: bool = False    # refusé à cause de transfert_si_doute (et non d'un score trop bas)


class FAQRetriever:
    def __init__(self, faq_path: str | Path = FAQ_PATH, exemples_path: str | Path | None = EXEMPLES_PATH,
                 mots_cles_path: str | Path | None = MOTS_CLES_PATH,
                 seuil: float = SEUIL, seuil_doute: float = SEUIL_DOUTE, marge_doute: float = MARGE_DOUTE,
                 splits_exemples: tuple[str, ...] = ("train",), loo: bool = False):
        """loo=True (leave-one-out) : ignore les documents identiques à la requête. À n'utiliser
        que pour calibrer/évaluer sur le split train (sinon la phrase se retrouve elle-même)."""
        faq = pd.read_csv(faq_path)
        self.id_col = "id" if "id" in faq.columns else "faq_id"
        faq["transfert_si_doute"] = faq.get("transfert_si_doute", 0)
        if mots_cles_path is not None and Path(mots_cles_path).exists():
            mk = pd.read_csv(mots_cles_path).rename(columns={"id": self.id_col, "faq_id": self.id_col})
            faq = faq.merge(mk, on=self.id_col, how="left")
        self.faq = faq.set_index(self.id_col)
        self.seuil, self.seuil_doute, self.marge_doute, self.loo = seuil, seuil_doute, marge_doute, loo

        docs, owners = [], []
        for fid, row in self.faq.iterrows():
            docs.append(_prepare(row["question"] + " " + str(row.get("mots_cles", "") or "")))
            owners.append(fid)
        if exemples_path is not None and Path(exemples_path).exists():
            ex = pd.read_csv(exemples_path)
            ex = ex[(ex.branche == "info_generale") & ex.split.isin(splits_exemples)]
            for _, r in ex.iterrows():
                docs.append(_prepare(r["phrase"]))
                owners.append(r["faq_id"] if pd.notna(r["faq_id"]) else AUCUNE)
        if PARAPHRASES_PATH.exists():
            for _, r in pd.read_csv(PARAPHRASES_PATH).iterrows():
                docs.append(_prepare(r["phrase"])); owners.append(r["faq_id"])
        if HORS_PERIMETRE_PATH.exists():
            for ph in pd.read_csv(HORS_PERIMETRE_PATH)["phrase"]:
                docs.append(_prepare(ph)); owners.append(AUCUNE)
        self.docs, self.owners = docs, pd.Series(owners)
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.matrix = self.vec.fit_transform(docs)

    def _scores_par_faq(self, q: str) -> pd.Series:
        sims = linear_kernel(self.vec.transform([q]), self.matrix)[0]
        if self.loo:
            sims = sims.copy()
            for i, d in enumerate(self.docs):
                if d == q:
                    sims[i] = 0.0
        return pd.Series(sims).groupby(self.owners.values).max().sort_values(ascending=False)

    def search(self, texte: str, seuil: float | None = None) -> FAQMatch:
        """seuil : surcharge de SEUIL (plus strict quand les règles ont peu de preuve que c'est une question FAQ)."""
        seuil = self.seuil if seuil is None else max(self.seuil, seuil)
        q = _prepare(texte)
        if not q:
            return FAQMatch(None, 0.0, None, 0.0, False)
        s = self._scores_par_faq(q)
        fid, best, second = s.index[0], float(s.iloc[0]), float(s.iloc[1])
        if fid == AUCUNE:   # le plus proche est une question connue pour ne pas avoir de réponse
            return FAQMatch(None, round(best, 3), None, round(second, 3), False)
        if best < seuil:
            return FAQMatch(None, round(best, 3), None, round(second, 3), False)
        s = s.drop(AUCUNE, errors="ignore")
        second = float(s.iloc[1]) if len(s) > 1 else 0.0
        row = self.faq.loc[fid]
        if int(row["transfert_si_doute"]) == 1 and (best < self.seuil_doute or best - second < self.marge_doute):
            return FAQMatch(None, round(best, 3), None, round(second, 3), False, doute=True)
        return FAQMatch(fid, round(best, 3), row["reponse"], round(second, 3), True)


if __name__ == "__main__":
    r = FAQRetriever()
    for q in ["Vous êtes ouverts jusqu'à quelle heure ?", "Il y a un ascenseur ?",
              "Vous avez une salle de prière ?", "Je dois être à jeun ?"]:
        print(q, "->", r.search(q))