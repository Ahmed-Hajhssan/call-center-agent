"""Journal anonymisé des appels (WP7) : une ligne par tour, aucune donnée personnelle.

Fichier : logs/journal_anonymise.csv (UTF-8 avec BOM, s'ouvre directement dans Excel).
Ne contient jamais : l'audio, un nom, un prénom, un numéro de téléphone, une date de naissance. Le texte du patient
et la réponse de l'agent sont masqués par `anonymisation.masquer` (balises <NOM>, <TEL>, <DATE>, <ID>, <EMAIL>) ;
l'appel est identifié par un code aléatoire de 8 caractères, pas par le patient.

Colonnes de frustration : `frustration_score` est la probabilité calculée par le détecteur WP5 sur la phrase brute ;
la DÉCISION de transférer se lit dans `motif` (l'agent ignore le score pour les réponses courtes qui apportent une
information, par exemple « Le genou gauche »).
"""
from __future__ import annotations

import csv
import threading
from datetime import datetime
from pathlib import Path

from src.service.anonymisation import masquer

CHEMIN = Path("logs/journal_anonymise.csv")
COLONNES = ["horodatage", "appel", "tour", "action", "etape", "motif", "issue", "source_reponse",
            "texte_patient", "reponse_agent", "nb_masques", "confiance_stt", "qualite_audio", "snr_db",
            "sentiment_llm", "frustration_score", "frustration_niveau", "appels_llm",
            "quality_s", "stt_s", "route_s", "tts_s", "total_s", "sous_5s"]


class Journal:
    def __init__(self, chemin: str | Path = CHEMIN, detecteur=None, verrou=None):
        self.chemin = Path(chemin)
        self.detecteur = detecteur                  # DetecteurFrustration (WP5) ou None
        self.verrou_modele = verrou                 # verrou du moteur : l'encodeur MiniLM n'est pas appelé en parallèle
        self._ecriture = threading.Lock()

    def _frustration(self, texte: str) -> tuple[str | float, str | int]:
        d = self.detecteur
        if d is None or not texte.strip() or not hasattr(d, "score"):
            return "", ""
        try:
            if self.verrou_modele is not None:
                with self.verrou_modele:
                    s = float(d.score(texte))
            else:
                s = float(d.score(texte))
        except Exception:
            return "", ""
        seuil_t = getattr(d, "seuil_transfert", None)
        seuil_a = getattr(d, "seuil_alerte", None)
        niveau = 2 if seuil_t is not None and s >= seuil_t else (1 if seuil_a is not None and s >= seuil_a else 0)
        return round(s, 3), niveau

    def enregistrer(self, appel_id: str, res, noms=()) -> None:
        """`res` : ResultatTour de src/service/session.py. `noms` : noms retenus par l'agent pendant cet appel."""
        patient, n1 = masquer(res.transcrit, noms)
        agent, n2 = masquer(res.reponse, noms)
        score, niveau = self._frustration(res.transcrit)         # phrase brute, comme à l'entraînement
        t = res.timings
        ligne = [datetime.now().isoformat(timespec="seconds"), appel_id, res.numero, res.action, res.etape,
                 res.motif or "", res.action if res.fin else "", res.source, patient, agent, n1 + n2,
                 round(res.confiance, 2), res.qualite or "", "" if res.snr_db is None else round(res.snr_db, 1),
                 res.sentiment or "", score, niveau, "" if res.appels_llm is None else res.appels_llm,
                 t["quality_s"], t["stt_s"], t["route_s"], t["tts_s"], t["total_s"], int(t["total_s"] < 5.0)]
        try:
            with self._ecriture:
                self.chemin.parent.mkdir(parents=True, exist_ok=True)
                nouveau = not self.chemin.exists()
                with open(self.chemin, "a", newline="", encoding="utf-8-sig") as f:
                    w = csv.writer(f)
                    if nouveau:
                        w.writerow(COLONNES)
                    w.writerow(ligne)
        except OSError as e:                          # fichier ouvert dans Excel (Windows) : l'appel ne doit pas échouer
            print(f"[journal] écriture impossible ({e}) : ligne ignorée")