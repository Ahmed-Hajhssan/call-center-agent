"""Agenda simulé (SQLite) : créneaux de 30 min, lundi-vendredi, + réservation sans double-booking.

Tout est fictif. `Agenda(":memory:")` pour les tests ; `Agenda("data/agenda.db")` en démo.
"""
from __future__ import annotations

import math
import re
import sqlite3
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime, timedelta

PAS_MIN = 30
JOURS_FR = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]


@dataclass(frozen=True)
class Creneau:
    debut: datetime

    @property
    def id(self) -> str:
        return self.debut.strftime("%Y-%m-%dT%H:%M")

    def dire(self) -> str:
        return f"{JOURS_FR[self.debut.weekday()]} {self.debut.day} à {self.debut.hour} h {self.debut.minute:02d}"

    def heure(self) -> str:
        return f"{self.debut.hour} h {self.debut.minute:02d}"


class Agenda:
    def __init__(self, chemin: str = ":memory:", aujourdhui: date | None = None, semaines: int = 4,
                 ouverture: int = 8, fermeture: int = 17):
        self.aujourdhui = aujourdhui or date.today()
        self.db = sqlite3.connect(chemin, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS creneaux (debut TEXT PRIMARY KEY, libre INTEGER NOT NULL DEFAULT 1)")
        self.db.execute("""CREATE TABLE IF NOT EXISTS rdv (
            id INTEGER PRIMARY KEY AUTOINCREMENT, debut TEXT NOT NULL, nb_creneaux INTEGER NOT NULL,
            examen_id TEXT, examen TEXT, lateralite TEXT, nom TEXT, prenom TEXT, telephone TEXT, cree_le TEXT)""")
        if self.db.execute("SELECT COUNT(*) FROM creneaux").fetchone()[0] == 0:
            self._generer(semaines, ouverture, fermeture)

    def _generer(self, semaines: int, ouverture: int, fermeture: int) -> None:
        jour = self.aujourdhui + timedelta(days=1)                    # pas de créneau le jour même
        lignes = []
        for _ in range(semaines * 7):
            if jour.weekday() < 5:
                t = datetime(jour.year, jour.month, jour.day, ouverture)
                fin = datetime(jour.year, jour.month, jour.day, fermeture)
                while t < fin:
                    lignes.append((t.strftime("%Y-%m-%dT%H:%M"),))
                    t += timedelta(minutes=PAS_MIN)
            jour += timedelta(days=1)
        self.db.executemany("INSERT OR IGNORE INTO creneaux(debut) VALUES (?)", lignes)
        self.db.commit()

    # ------------------------------------------------------------------ #
    @staticmethod
    def nb_creneaux(duree_min: int) -> int:
        return max(1, math.ceil(duree_min / PAS_MIN))

    def _libre(self, debut: datetime, n: int) -> bool:
        for i in range(n):
            t = (debut + timedelta(minutes=PAS_MIN * i)).strftime("%Y-%m-%dT%H:%M")
            r = self.db.execute("SELECT libre FROM creneaux WHERE debut=?", (t,)).fetchone()
            if not r or not r[0]:
                return False
        return True

    def est_libre(self, debut: datetime, duree_min: int = 30) -> bool:
        return self._libre(debut, self.nb_creneaux(duree_min))

    def creneaux_libres(self, jour: date, plage: str | None = None, duree_min: int = 30, n: int = 3) -> list[Creneau]:
        """Jusqu'à n créneaux libres ce jour-là, répartis (début, milieu, fin de la plage)."""
        nb = self.nb_creneaux(duree_min)
        rows = self.db.execute("SELECT debut FROM creneaux WHERE debut LIKE ? AND libre=1 ORDER BY debut",
                               (jour.isoformat() + "%",)).fetchall()
        out = []
        for (d,) in rows:
            t = datetime.strptime(d, "%Y-%m-%dT%H:%M")
            if plage == "matin" and t.hour >= 12:
                continue
            if plage == "apres_midi" and t.hour < 12:
                continue
            if self._libre(t, nb):
                out.append(Creneau(t))
        if len(out) <= n:
            return out
        if n == 1:
            return out[:1]
        pas = (len(out) - 1) / (n - 1)
        return [out[round(i * pas)] for i in range(n)]

    def prochains_creneaux(self, a_partir_de: date, plage: str | None = None, duree_min: int = 30, n: int = 3) -> list[Creneau]:
        """Premiers créneaux libres à partir d'un jour (pour proposer une alternative)."""
        out, jour = [], a_partir_de
        for _ in range(60):
            if jour.weekday() < 5:
                c = self.creneaux_libres(jour, plage, duree_min, 1)
                out += c
                if len(out) >= n:
                    break
            jour += timedelta(days=1)
        return out[:n]

    def reserver(self, debut: datetime, duree_min: int, patient: dict, examen_id: str, examen: str,
                 lateralite: str | None) -> int | None:
        """Réserve atomiquement ; renvoie l'id du RDV, ou None si le créneau n'est plus libre."""
        nb = self.nb_creneaux(duree_min)
        with self.db:                                          # transaction
            if not self._libre(debut, nb):
                return None
            for i in range(nb):
                t = (debut + timedelta(minutes=PAS_MIN * i)).strftime("%Y-%m-%dT%H:%M")
                self.db.execute("UPDATE creneaux SET libre=0 WHERE debut=?", (t,))
            cur = self.db.execute(
                "INSERT INTO rdv(debut, nb_creneaux, examen_id, examen, lateralite, nom, prenom, telephone, cree_le) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (debut.strftime("%Y-%m-%dT%H:%M"), nb, examen_id, examen, lateralite, patient.get("nom"),
                 patient.get("prenom"), patient.get("telephone"), datetime.now().isoformat(timespec="seconds")))
            return cur.lastrowid

    def annuler(self, rdv_id: int) -> bool:
        with self.db:
            r = self.db.execute("SELECT debut, nb_creneaux FROM rdv WHERE id=?", (rdv_id,)).fetchone()
            if not r:
                return False
            debut = datetime.strptime(r[0], "%Y-%m-%dT%H:%M")
            for i in range(r[1]):
                t = (debut + timedelta(minutes=PAS_MIN * i)).strftime("%Y-%m-%dT%H:%M")
                self.db.execute("UPDATE creneaux SET libre=1 WHERE debut=?", (t,))
            self.db.execute("DELETE FROM rdv WHERE id=?", (rdv_id,))
            return True

    @staticmethod
    def _mots(texte: str) -> set[str]:
        t = unicodedata.normalize("NFD", (texte or "").lower())
        return set(re.findall(r"[a-z]+", "".join(c for c in t if unicodedata.category(c) != "Mn")))

    def chercher_rdv(self, telephone: str, nom_complet: str) -> list[dict]:
        """Rendez-vous À VENIR du patient : même téléphone (8 chiffres) ET au moins un mot du nom en commun."""
        tel = re.sub(r"\D", "", telephone or "")
        mots = self._mots(nom_complet)
        if len(tel) != 8 or not mots:
            return []
        trouves = []
        for r in self.liste_rdv():
            if re.sub(r"\D", "", r["telephone"] or "") != tel:
                continue
            if not (mots & self._mots(f"{r['nom'] or ''} {r['prenom'] or ''}")):
                continue
            if datetime.strptime(r["debut"], "%Y-%m-%dT%H:%M").date() >= self.aujourdhui:
                trouves.append(r)
        return trouves

    def liste_rdv(self) -> list[dict]:
        cur = self.db.execute("SELECT id, debut, examen, lateralite, nom, prenom, telephone FROM rdv ORDER BY debut")
        cles = ["id", "debut", "examen", "lateralite", "nom", "prenom", "telephone"]
        return [dict(zip(cles, r)) for r in cur.fetchall()]