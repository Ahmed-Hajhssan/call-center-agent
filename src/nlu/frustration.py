"""WP5 – Détecteur de frustration : embeddings MiniLM (gelés) + MLP, ensemble de 5 graines.

Entraînement : notebook Kaggle (wp5-call-center.ipynb), checkpoint `models/frustration.pt`.
Ici : inférence (sans torch, le MLP est rejoué en numpy), évaluation en ligne de commande et crochet pour l'agent.

Usage (depuis la racine du dépôt) :
    python -m src.nlu.frustration "Vous ne comprenez rien à ce que je dis !"
    python -m src.nlu.frustration --evaluer                                   # F1 dev/test de data/frustration.csv
    python -m src.nlu.frustration --evaluer --fichier data/phrases_patient.csv --texte phrase --label frustre

Branchement : AgentVirtuel(llm, agenda, detecteur_frustration=DetecteurFrustration.charger(seuil_transfert=0.60, seuil_alerte=0.28))

Deux niveaux (le code décide, le modèle propose) :
  score >= seuil_transfert  -> frustration nette : transfert immédiat (niveau 2)
  score >= seuil_alerte     -> signal faible : compté comme « mécontent », transfert au 2e signal (niveau 1)
Un veto par règle écarte les demandes polies de répétition (« pouvez-vous répéter ? »), que le modèle confond avec de la colère.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

CHECKPOINT = Path("models/frustration.pt")

# Demande polie de répétition / de reformulation : jamais une frustration, sauf mot de colère dans la phrase.
RE_DEMANDE_REPETITION = re.compile(
    r"\b(repeter|redire|reformuler|repetez|redites)\b|\bje n ai pas (bien )?(compris|entendu|saisi)\b|"
    r"\bj ai pas (bien )?(compris|entendu)\b")
RE_MOT_DE_COLERE = re.compile(
    r"\b(comprenez rien|comprend rien|comprends rien|compris rien|marre|nul|nulle|ridicule|inadmissible|n importe quoi|"
    r"perds mon temps|inutile|honte|incapable|ras le bol)\b")


class DetecteurFrustration:
    """score(texte) -> probabilité de frustration ; l'appel direct renvoie True au-delà de `seuil_transfert`."""

    def __init__(self, encodeur, etats: list[dict], seuil: float, seuil_transfert: float | None = None,
                 seuil_alerte: float | None = None, veto: bool = True):
        self.encodeur = encodeur                       # objet avec .encode(liste, normalize_embeddings=True) -> (n, 384)
        self.etats = [{k: np.asarray(v, dtype=np.float32) for k, v in e.items()} for e in etats]
        self.seuil = float(seuil)                      # seuil choisi sur dev (meilleur F1)
        self.seuil_transfert = float(seuil_transfert if seuil_transfert is not None else seuil)   # niveau 2 : transfert immédiat
        self.seuil_alerte = None if seuil_alerte is None else float(seuil_alerte)                  # niveau 1 : signal faible
        self.veto = veto

    @classmethod
    def charger(cls, chemin: str | Path = CHECKPOINT, device: str = "cpu", seuil_transfert: float | None = None,
                seuil_alerte: float | None = None, veto: bool = True):
        import torch                                   # présent avec sentence-transformers
        from sentence_transformers import SentenceTransformer
        ck = torch.load(chemin, map_location="cpu", weights_only=False)
        etats = [{k: v.numpy() for k, v in s.items()} for s in ck["states"]]
        # CPU par défaut : 4 Go de VRAM sont déjà partagés entre Whisper et Ollama ; ~20 ms par phrase
        return cls(SentenceTransformer(ck["model_name"], device=device), etats, ck["seuil"], seuil_transfert,
                   seuil_alerte, veto)

    @staticmethod
    def _mlp(e: dict, x: np.ndarray) -> np.ndarray:    # Linear -> ReLU -> (Dropout inactif) -> Linear -> sigmoïde
        h = np.maximum(x @ e["net.0.weight"].T + e["net.0.bias"], 0.0)
        z = (h @ e["net.3.weight"].T + e["net.3.bias"]).reshape(-1)
        return 1.0 / (1.0 + np.exp(-z))

    @staticmethod
    def _norm(texte: str) -> str:
        import unicodedata
        t = unicodedata.normalize("NFD", texte.lower())
        t = "".join(c for c in t if unicodedata.category(c) != "Mn")
        return re.sub(r"[^a-z0-9]+", " ", t).strip()

    def _vetoe(self, texte: str) -> bool:
        """Vrai pour « pouvez-vous répéter ? », « je n'ai pas compris » : une demande polie, pas de la colère."""
        t = self._norm(texte)
        return self.veto and bool(RE_DEMANDE_REPETITION.search(t)) and not RE_MOT_DE_COLERE.search(t)

    def scores(self, textes: list[str]) -> np.ndarray:
        x = np.asarray(self.encodeur.encode(list(textes), normalize_embeddings=True, show_progress_bar=False),
                       dtype=np.float32)
        p = np.mean([self._mlp(e, x) for e in self.etats], axis=0)
        return np.where([self._vetoe(t) for t in textes], 0.0, p)      # score 0 si veto

    def score(self, texte: str) -> float:
        return float(self.scores([texte])[0])

    def niveau(self, texte: str) -> int:
        """0 = calme, 1 = signal faible (compté), 2 = frustration nette (transfert immédiat)."""
        if not texte or not texte.strip():
            return 0
        s = self.score(texte)
        if s >= self.seuil_transfert:
            return 2
        return 1 if self.seuil_alerte is not None and s >= self.seuil_alerte else 0

    def __call__(self, texte: str) -> bool:
        return self.niveau(texte) == 2


# ---------------------------------------------------------------------- évaluation
def lire_csv(chemin: str | Path, sep: str | None = None) -> list[dict]:
    brut = Path(chemin).read_bytes()
    try:
        texte = brut.decode("utf-8-sig")
    except UnicodeDecodeError:
        texte = brut.decode("cp1252")                  # data/frustration.csv a pu être enregistré en Windows-1252
    sep = sep or (";" if texte.splitlines()[0].count(";") > texte.splitlines()[0].count(",") else ",")
    return list(csv.DictReader(texte.splitlines(), delimiter=sep))


def _f1(y: np.ndarray, pred: np.ndarray) -> tuple[float, float, float]:
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return (2 * p * r / (p + r) if p + r else 0.0), p, r


def evaluer(det: DetecteurFrustration, fichier: str, col_texte: str, col_label: str, details: bool) -> None:
    lignes = lire_csv(fichier)
    splits = sorted({l["split"] for l in lignes if l.get("split")}) or [""]
    for sp in splits:
        L = [l for l in lignes if not sp or l.get("split") == sp]
        y = np.array([int(l[col_label]) for l in L])
        p = det.scores([l[col_texte] for l in L])
        print(f"\n== {sp or 'tout'} : {len(L)} phrases, {int(y.sum())} frustrées ==")
        print("seuil   F1    précision  rappel   faux déclenchements / phrases calmes")
        for s in sorted({round(det.seuil, 2), 0.20, 0.30, 0.40, 0.50, 0.60, 0.70}):
            f1, pr, rc = _f1(y, (p >= s).astype(int))
            fp = int(((p >= s) & (y == 0)).sum())
            print(f"{s:5.2f}  {f1:5.3f}  {pr:8.3f}  {rc:7.3f}   {fp} / {int((y == 0).sum())}"
                  + ("   <- seuil du checkpoint" if abs(s - det.seuil) < 0.005 else ""))
        if details:
            for l, q, yy in zip(L, p, y):
                if (q >= det.seuil) != bool(yy):
                    print(f"  {'FAUX+' if not yy else 'MANQUÉ'}  {q:.2f}  {l[col_texte][:90]}  [{l.get('type', l.get('registre', ''))}]")


def main() -> None:
    ap = argparse.ArgumentParser(description="Détecteur de frustration (WP5)")
    ap.add_argument("texte", nargs="*", help="phrase à tester")
    ap.add_argument("--modele", default=str(CHECKPOINT))
    ap.add_argument("--evaluer", action="store_true", help="F1 / précision / rappel par split et par seuil")
    ap.add_argument("--fichier", default="data/frustration.csv")
    ap.add_argument("--texte-col", dest="texte_col", default="texte", help="colonne du texte (phrase pour phrases_patient.csv)")
    ap.add_argument("--label", default="label", help="colonne 0/1 (frustre pour phrases_patient.csv)")
    ap.add_argument("--details", action="store_true", help="liste les erreurs")
    ap.add_argument("--seuil", type=float, default=None, help="seuil de transfert immédiat (par défaut : celui du checkpoint)")
    ap.add_argument("--alerte", type=float, default=None, help="seuil du signal faible (niveau 1)")
    ap.add_argument("--sans-veto", action="store_true", help="désactive la règle des demandes de répétition (modèle seul)")
    a = ap.parse_args()
    if not Path(a.modele).exists():
        sys.exit(f"Checkpoint introuvable : {a.modele} (télécharge models/frustration.pt depuis Kaggle)")
    det = DetecteurFrustration.charger(a.modele, seuil_transfert=a.seuil, seuil_alerte=a.alerte, veto=not a.sans_veto)
    for ph in ([" ".join(a.texte)] if a.texte else []):
        nom = {0: "calme", 1: "SIGNAL FAIBLE", 2: "FRUSTRÉ"}[det.niveau(ph)]
        print(f"score {det.score(ph):.3f}  (transfert {det.seuil_transfert:.2f}, alerte {det.seuil_alerte})  ->  {nom}   {ph}")
    if a.evaluer:
        evaluer(det, a.fichier, a.texte_col, a.label, a.details)


if __name__ == "__main__":
    main()