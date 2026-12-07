"""Backend de la démo Gradio (WP7) : les modèles sont chargés UNE fois (Moteur), chaque visiteur a son appel (Appel).

    Moteur  : STT, TTS, LLM, bot, routeur, agenda SQLite, suivi des rendez-vous, ordonnance. Un verrou impose un tour
              à la fois (une seule carte GPU de 4 Go, un seul LLM local, une seule connexion SQLite).
    Appel   : une conversation = un AgentVirtuel + un Pipeline qui partagent les modèles du Moteur.

Aucune logique métier ici : tout passe par Pipeline.run_turn (qualité -> STT -> routage -> agent -> TTS).
Le « suivi » (table SQLite `suivi`, dans la même base que l'agenda) garde l'historique : un rendez-vous confirmé,
une annulation en attente du conseiller, un rendez-vous annulé. L'agenda, lui, ne contient que les rendez-vous actifs.
"""
from __future__ import annotations

import html
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from src.pipeline import DEFAULT_VOICE, Pipeline
from src.service.anonymisation import mots_de_nom
from src.service.journal import Journal

FIN_APPEL = {"rdv_confirme", "rdv_annule", "fin_appel", "transfert_humain"}
SEUIL_LATENCE_S = 5.0                               # cible du cahier des charges
DB_DEMO = Path("logs/agenda_web.db")
DOSSIER_AUDIO = Path("outputs/web")
DOSSIER_ORDONNANCES = DOSSIER_AUDIO / "ordonnances"
PATIENT_TEST = {"nom": "Balti", "prenom": "Amal", "telephone": "55 14 36 27", "exam": "IRM du genou gauche"}

CONFIRME, ANNULATION_DEMANDEE, ANNULE = "confirme", "annulation_demandee", "annule"
STATUTS = {CONFIRME: "🟢 Confirmé", ANNULATION_DEMANDEE: "🟠 Annulation à valider", ANNULE: "⚫ Annulé"}
COTES = {"D": "droit", "G": "gauche", "B": "des deux côtés"}


def masquer_tel(tel: str | None) -> str:
    """« 55 14 36 27 » -> « 55 ** ** 27 » (le tableau ne montre pas le numéro en entier)."""
    p = (tel or "").split()
    return f"{p[0]} ** ** {p[-1]}" if len(p) == 4 else "-"


@dataclass
class ResultatTour:
    """Contrat entre le backend et l'interface : l'UI ne lit que ces champs."""
    numero: int
    dit: str | None                 # texte tapé (voix simulée), None si vrai enregistrement
    transcrit: str
    confiance: float
    reponse: str
    audio: str
    action: str                     # repeter | confirmer | reponse_directe | clarifier | continuer_agent | rdv_confirme | ...
    etape: str
    source: str                     # code_wp4 | code_wp6 | llm | -
    motif: str | None
    appels_llm: int | None
    sentiment: str | None
    snr_db: float | None
    qualite: str | None
    timings: dict
    fiche: dict | None

    @property
    def fin(self) -> bool:
        return self.action in FIN_APPEL

    @property
    def trop_lent(self) -> bool:
        return self.timings["total_s"] >= SEUIL_LATENCE_S

    @property
    def rdv_id(self) -> int | None:
        return (self.fiche or {}).get("rdv_id")

    @classmethod
    def depuis(cls, numero: int, r, dit: str | None) -> "ResultatTour":
        ag = r.agent or {}
        llm = ag.get("llm") or {}
        return cls(numero, dit, r.transcript, r.confidence, r.reply_text, r.audio_out, r.action,
                   ag.get("etape") or "-", ag.get("source_reponse") or "-", ag.get("motif") or r.motif,
                   ag.get("llm_appels"), llm.get("sentiment"), r.quality.get("snr_db"), r.quality.get("status"),
                   r.timings, ag.get("fiche"))


class Moteur:
    """Chargé une seule fois au démarrage de l'application."""
    _instance: "Moteur | None" = None
    _verrou_init = threading.Lock()

    @classmethod
    def obtenir(cls) -> "Moteur":
        with cls._verrou_init:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def __init__(self, voice: str = DEFAULT_VOICE, avec_frustration: bool = True):
        from src.agent.agenda import Agenda
        from src.agent.llm_agent import AgentLLM
        from src.audio.stt import Transcriber
        from src.audio.tts import Synthesizer
        from src.bot.bot_niveau1 import BotNiveau1
        from src.nlu.router import Router

        self.verrou = threading.Lock()
        Path("logs").mkdir(exist_ok=True)
        DOSSIER_ORDONNANCES.mkdir(parents=True, exist_ok=True)
        self.llm = AgentLLM()
        self.erreur_llm = self.llm.chauffer()          # None si Ollama répond
        self.agenda = Agenda(str(DB_DEMO))
        self._init_suivi()
        self.bot = BotNiveau1()
        self.stt, self.tts, self.router = Transcriber(), Synthesizer(voice), Router()
        self.detecteur, self.info_frustration = self._charger_detecteur() if avec_frustration else (None, "désactivé")
        self.journal = Journal(detecteur=self.detecteur, verrou=self.verrou)    # WP7 : journal anonymisé
        self._chauffer()

    @staticmethod
    def _charger_detecteur():
        """WP5 : branché seulement s'il est disponible (le checkpoint models/frustration.pt doit exister)."""
        try:
            from src.nlu.frustration import DetecteurFrustration
            return DetecteurFrustration.charger(), "chargé"
        except Exception as e:                          # pas encore finalisé : l'agent garde ses autres signaux
            return None, f"indisponible ({type(e).__name__})"

    def _chauffer(self) -> None:
        """Le 1er appel Whisper/Piper charge les noyaux CUDA : on le sort de la mesure de latence."""
        tmp = DOSSIER_AUDIO / "chauffe.wav"
        self.tts.synthesize("Bonjour.", str(tmp))
        self.stt.transcribe(str(tmp))
        tmp.unlink(missing_ok=True)

    # ------------------------------------------------------------------ suivi des rendez-vous (historique)
    def _init_suivi(self) -> None:
        with self.agenda.db:
            self.agenda.db.execute("""CREATE TABLE IF NOT EXISTS suivi (
                rdv_id INTEGER PRIMARY KEY, patient TEXT, telephone TEXT, examen TEXT, lateralite TEXT,
                debut TEXT, statut TEXT, maj TEXT)""")
        for r in self.agenda.liste_rdv():               # rendez-vous déjà présents dans la base au démarrage
            self._suivre(r, CONFIRME, remplacer=False)

    def _suivre(self, r: dict, statut: str, remplacer: bool = True) -> None:
        """Enregistre un rendez-vous dans le suivi (sans verrou : l'appelant le prend)."""
        patient = f"{r['prenom'] or ''} {r['nom'] or ''}".strip()
        with self.agenda.db:
            self.agenda.db.execute(
                f"{'INSERT OR REPLACE' if remplacer else 'INSERT OR IGNORE'} INTO suivi VALUES (?,?,?,?,?,?,?,?)",
                (r["id"], patient, r["telephone"], r["examen"], r["lateralite"], r["debut"], statut,
                 datetime.now().strftime("%H:%M:%S")))

    def _statut(self, rdv_id: int, statut: str) -> None:
        with self.agenda.db:
            self.agenda.db.execute("UPDATE suivi SET statut=?, maj=? WHERE rdv_id=?",
                                   (statut, datetime.now().strftime("%H:%M:%S"), rdv_id))

    def lignes_demandes(self) -> list[list]:
        """Annulations à valider, avec toutes les informations du patient (réservé à la page Conseiller)."""
        with self.verrou:
            rows = self.agenda.db.execute(
                "SELECT rdv_id, patient, telephone, examen, lateralite, debut, maj FROM suivi WHERE statut=? ORDER BY maj",
                (ANNULATION_DEMANDEE,)).fetchall()
        return [[i, p, t or "-", ex, COTES.get(lat, "-"), d.replace("T", " "), maj] for i, p, t, ex, lat, d, maj in rows]

    def lignes_complet(self) -> list[list]:
        """Tous les rendez-vous avec le numéro de téléphone en entier (réservé à la page Conseiller)."""
        with self.verrou:
            rows = self.agenda.db.execute(
                "SELECT rdv_id, patient, telephone, examen, lateralite, debut, statut, maj FROM suivi ORDER BY debut").fetchall()
        return [[i, p, t or "-", ex, COTES.get(lat, "-"), d.replace("T", " "), STATUTS.get(s, s), maj]
                for i, p, t, ex, lat, d, s, maj in rows]

    def fiche_patient(self, rdv_id: int) -> str:
        """Fiche complète d'un patient (HTML), affichée au conseiller quand il sélectionne une demande."""
        with self.verrou:
            ligne = self._ligne(rdv_id)
            cree = self.agenda.db.execute("SELECT cree_le FROM rdv WHERE id=?", (rdv_id,)).fetchone()
        if ligne is None:
            return ""
        _, patient, tel, examen, lat, debut, statut, maj = ligne
        e = html.escape
        pris = datetime.fromisoformat(cree[0]).strftime("%d/%m/%Y %H:%M") if cree and cree[0] else "-"
        champs = [("Patient", patient), ("Téléphone", tel or "-"), ("Examen", examen), ("Côté", COTES.get(lat, "-")),
                  ("Rendez-vous", datetime.strptime(debut, "%Y-%m-%dT%H:%M").strftime("%d/%m/%Y à %H h %M")),
                  ("Statut", STATUTS.get(statut, statut)), ("Rendez-vous pris le", pris),
                  ("Dernière mise à jour", maj), ("N° de rendez-vous", str(rdv_id))]
        corps = "".join(f"<tr><td style='padding:4px 14px 4px 0;opacity:.7'>{e(k)}</td><td><b>{e(v)}</b></td></tr>"
                        for k, v in champs)
        return (f"<div style='border:1px solid #8886;border-radius:12px;padding:14px 18px;background:#8881'>"
                f"<div style='font-size:16px;font-weight:700;margin-bottom:6px'>Fiche patient</div>"
                f"<table>{corps}</table></div>")

    def _ligne(self, rdv_id: int):
        return self.agenda.db.execute(
            "SELECT rdv_id, patient, telephone, examen, lateralite, debut, statut, maj FROM suivi WHERE rdv_id=?",
            (rdv_id,)).fetchone()

    def enregistrer_confirmation(self, rdv_id: int) -> None:
        """Appelé quand l'agent confirme un rendez-vous : on le retrouve dans l'agenda et on le suit."""
        with self.verrou:
            row = next((r for r in self.agenda.liste_rdv() if r["id"] == rdv_id), None)
            if row:
                self._suivre(row, CONFIRME)

    def demander_annulation(self, rdv: dict) -> None:
        """Appelé quand le patient demande l'annulation : en attente de validation du conseiller (agenda inchangé)."""
        with self.verrou:
            self._suivre(rdv, ANNULATION_DEMANDEE)

    def decider_annulation(self, rdv_id: int, valider: bool) -> str:
        """Le conseiller tranche : seule cette méthode écrit dans l'agenda pour supprimer."""
        with self.verrou:
            ligne = self._ligne(rdv_id)
            if ligne is None:
                return f"Rendez-vous {rdv_id} introuvable."
            if ligne[6] != ANNULATION_DEMANDEE:
                return f"Le rendez-vous {rdv_id} n'attend pas de validation ({STATUTS.get(ligne[6], ligne[6])})."
            if valider:
                self.agenda.annuler(rdv_id)
                self._statut(rdv_id, ANNULE)
                return f"Annulation validée : le rendez-vous de {ligne[1]} est annulé, le créneau est libéré."
            self._statut(rdv_id, CONFIRME)
            return f"Annulation refusée : le rendez-vous de {ligne[1]} est conservé."

    def lignes_suivi(self) -> list[list]:
        with self.verrou:
            rows = self.agenda.db.execute(
                "SELECT rdv_id, patient, telephone, examen, lateralite, debut, statut, maj FROM suivi ORDER BY debut").fetchall()
        return [[i, p, masquer_tel(t), ex, COTES.get(lat, ""), d.replace("T", " "), STATUTS.get(s, s), maj]
                for i, p, t, ex, lat, d, s, maj in rows]

    def lignes_demandes(self) -> list[list]:
        with self.verrou:
            rows = self.agenda.db.execute(
                "SELECT rdv_id, patient, examen, debut, maj FROM suivi WHERE statut=? ORDER BY maj", (ANNULATION_DEMANDEE,)).fetchall()
        return [[i, p, ex, d.replace("T", " "), maj] for i, p, ex, d, maj in rows]

    def stats(self) -> dict:
        with self.verrou:
            q = self.agenda.db.execute
            n = {s: q("SELECT COUNT(*) FROM suivi WHERE statut=?", (s,)).fetchone()[0]
                 for s in (CONFIRME, ANNULATION_DEMANDEE, ANNULE)}
            n["libres"] = q("SELECT COUNT(*) FROM creneaux WHERE libre=1").fetchone()[0]
        return n

    def creneaux_libres(self) -> list[list]:
        with self.verrou:
            rows = self.agenda.db.execute("SELECT substr(debut,1,10), COUNT(*) FROM creneaux WHERE libre=1 "
                                          "GROUP BY 1 ORDER BY 1 LIMIT 10").fetchall()
        return [[d, n] for d, n in rows]

    # ------------------------------------------------------------------ outils de démo
    def reinitialiser_agenda(self) -> None:
        with self.verrou, self.agenda.db:
            self.agenda.db.execute("DELETE FROM rdv")
            self.agenda.db.execute("DELETE FROM suivi")
            self.agenda.db.execute("UPDATE creneaux SET libre=1")

    def creer_rdv_test(self) -> str:
        """Crée le rendez-vous que le patient viendra annuler (comme demo_appel.semer_rdv)."""
        p = PATIENT_TEST
        with self.verrou:
            ex = self.bot.identifier(p["exam"], None)
            debut = self.agenda.prochains_creneaux(self.agenda.aujourdhui, "matin", 30, 1)[0].debut
            rid = self.agenda.reserver(debut, 30, {k: p[k] for k in ("nom", "prenom", "telephone")}, ex.examen_id, ex.libelle, "G")
            row = next(r for r in self.agenda.liste_rdv() if r["id"] == rid)
            self._suivre(row, CONFIRME)
        return f"{debut:%d/%m/%Y %H:%M}"

    # ------------------------------------------------------------------ ordonnance (document statique simulé)
    def ordonnance_html(self, rdv_id: int) -> str:
        with self.verrou:
            ligne = self._ligne(rdv_id)
        if ligne is None:
            return ""
        _, patient, _, examen, lat, debut, _, _ = ligne
        e = html.escape
        cote = f" ({COTES[lat]})" if lat in COTES else ""
        quand = datetime.strptime(debut, "%Y-%m-%dT%H:%M")
        return f"""<div style="background:#fff;color:#111;border:1px solid #bbb;border-radius:10px;padding:24px 28px;
max-width:560px;font-family:Georgia,serif;line-height:1.5">
<div style="text-align:center;border-bottom:2px solid #111;padding-bottom:8px;margin-bottom:14px">
<div style="font-size:20px;font-weight:700;letter-spacing:1px">ORDONNANCE</div>
<div style="font-size:12px;color:#555">Document simulé pour la démonstration : aucune valeur médicale</div></div>
<div><b>Dr Ons Ben Salah</b> · Médecine générale<br>Cabinet médical, Avenue Habib Bourguiba, 1000 Tunis<br>
Tél : 71 000 000 · N° d'inscription à l'Ordre des médecins : 00000 (fictif)</div><div><b>Dr Exemple Médecin</b> · Médecine générale<br>Cabinet fictif, Tunis</div>
<div style="margin:14px 0"><b>Patient :</b> {e(patient)}<br><b>Date :</b> {datetime.now():%d/%m/%Y}</div>
<div style="margin:14px 0;padding:10px 12px;background:#f3f3f3;border-left:4px solid #111">
<b>Examen prescrit :</b> {e(examen)}{e(cote)}</div>
<div><b>Rendez-vous :</b> le {quand:%d/%m/%Y} à {quand:%H h %M}<br>
Merci de vous présenter 15 minutes avant l'heure, avec une pièce d'identité et cette ordonnance.</div>
<div style="margin-top:22px;text-align:right;font-style:italic">Cachet et signature (fictifs)</div></div>"""

    def ordonnance_fichier(self, rdv_id: int) -> str | None:
        contenu = self.ordonnance_html(rdv_id)
        if not contenu:
            return None
        chemin = DOSSIER_ORDONNANCES / f"ordonnance_{rdv_id}.html"
        chemin.write_text(f"<!doctype html><html lang='fr'><meta charset='utf-8'><title>Ordonnance</title>"
                          f"<body style='margin:30px'>{contenu}</body></html>", encoding="utf-8")
        return str(chemin)


class Appel:
    """Une conversation (un visiteur). Se réinitialise toute seule après une issue (confirmé, annulé, transféré)."""

    def __init__(self, moteur: Moteur):
        from src.agent.dialogue import AgentVirtuel
        self.m = moteur
        self.agent = AgentVirtuel(moteur.llm, moteur.agenda, bot=moteur.bot, detecteur_frustration=moteur.detecteur)
        self.pipe = Pipeline(stt=moteur.stt, tts=moteur.tts, router=moteur.router, agent=self.agent)
        self.nouveau()

    def nouveau(self) -> None:
        self.id = uuid.uuid4().hex[:8]
        self.numero, self.clarifications = 0, 0
        self.tours: list[ResultatTour] = []
        self.agent.reinitialiser()
        self.agent.demande_annulation = None
        self.termine = False
        self.noms_connus: set[str] = set()              # WP7 : noms entendus pendant cet appel (pour masquer le journal)
        (DOSSIER_AUDIO / self.id).mkdir(parents=True, exist_ok=True)

    def tour(self, audio_in: str, dit: str | None = None) -> ResultatTour:
        if self.termine:
            self.nouveau()
        self.numero += 1
        sortie = DOSSIER_AUDIO / self.id / f"tour_{self.numero:02d}_agent.wav"
        with self.m.verrou:                            # un tour à la fois (GPU, LLM, SQLite)
            r = self.pipe.run_turn(audio_in, str(sortie), clarifications_deja_posees=self.clarifications)
        if r.action == "clarifier":
            self.clarifications += 1
        res = ResultatTour.depuis(self.numero, r, dit)
        self.tours.append(res)
        self._retenir_noms()
        self.m.journal.enregistrer(self.id, res, self.noms_connus)           # WP7 : une ligne anonymisée par tour
        if res.fin:
            self.termine = True
            if res.action == "rdv_confirme" and res.rdv_id:
                self.m.enregistrer_confirmation(res.rdv_id)
            elif res.motif == "annulation_a_valider" and self.agent.demande_annulation:
                self.m.demander_annulation(dict(self.agent.demande_annulation))
        return res

    def _retenir_noms(self) -> None:
        """Les noms entendus servent à masquer le journal (la fiche est vidée à la fin du dialogue)."""
        f, d = self.agent.fiche, (self.agent.demande_annulation or {})
        self.noms_connus |= mots_de_nom(f.nom, f.prenom, d.get("nom"), d.get("prenom"))

    def tour_texte(self, texte: str) -> ResultatTour:
        """Voix du patient simulée : le texte tapé est synthétisé (Piper) puis suit le même chemin qu'un vrai appel."""
        if self.termine:
            self.nouveau()
        chemin = DOSSIER_AUDIO / self.id / f"tour_{self.numero + 1:02d}_patient.wav"
        with self.m.verrou:
            self.m.tts.synthesize(texte, str(chemin))
        return self.tour(str(chemin), dit=texte)