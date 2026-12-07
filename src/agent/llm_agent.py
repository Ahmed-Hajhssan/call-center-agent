"""Appel LLM unique par tour (WP6) : Ollama local, JSON contraint par schéma, compteurs, jamais d'exception."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass

from src.agent.schema import JSON_SCHEMA, SortieLLM, valider

MODELE_DEFAUT = "qwen2.5:3b-instruct"

SYSTEM = """Tu es l'agent vocal d'un centre d'imagerie médicale. Tu lis UNE phrase d'un patient et tu remplis un JSON.
Règles :
- Remplis seulement ce que le patient a dit dans CETTE phrase ; sinon null. N'invente rien.
- examen : l'examen demandé, avec les mots du patient (ex. "IRM du genou"). lateralite : D, G ou B (les deux).
- oui_non : si le patient répond oui ou non à la question posée. jour : tel que dit ("jeudi", "demain", "12 décembre").
- plage : matin ou apres_midi. heure : "HH:MM". choix : 1, 2 ou 3 si le patient choisit une proposition ("le deuxième" = 2).
- nom, prenom, telephone : seulement s'ils sont dits.
- sentiment : neutre, mecontent ou frustre. intention : rdv, question (il pose une question pratique),
  medical (il parle de symptômes ou demande un avis médical), humain (il veut un conseiller), autre.
- reponse : UNE phrase courte et polie (20 mots max), sans aucune information médicale, d'horaire ou de prix.
Réponds uniquement par le JSON."""


@dataclass
class Compteurs:
    appels: int = 0
    erreurs: int = 0
    invalides: int = 0
    jetons_entree: int = 0
    jetons_sortie: int = 0
    secondes: float = 0.0

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["secondes"] = round(self.secondes, 2)
        return d


def _lire(obj, *chemin):
    for cle in chemin:
        obj = obj[cle] if isinstance(obj, dict) else getattr(obj, cle)
    return obj


class AgentLLM:
    """Un seul appel par tour. `analyser(texte, contexte)` -> SortieLLM (valide=False si le LLM est indisponible)."""

    def __init__(self, modele: str = MODELE_DEFAUT, host: str | None = None, timeout: float = 12.0,
                 num_ctx: int = 2048, keep_alive: str = "30m", client=None):
        self.modele, self.num_ctx, self.keep_alive = modele, num_ctx, keep_alive
        self.compteurs = Compteurs()
        self._client, self._host, self._timeout = client, host, timeout
        self.temps_chargement_s = 0.0

    @property
    def client(self):
        if self._client is None:
            import ollama
            self._client = ollama.Client(host=self._host, timeout=self._timeout)
        return self._client

    def chauffer(self, timeout: float = 180.0) -> str | None:
        t0 = time.perf_counter()
        try:
            client = self._client
            if client is None:
                import ollama
                client = ollama.Client(host=self._host, timeout=timeout)
            client.chat(model=self.modele, messages=[{"role": "user", "content": "ok"}],
                        options={"num_predict": 1, "num_ctx": self.num_ctx}, keep_alive=self.keep_alive)
            self.temps_chargement_s = time.perf_counter() - t0
            return None
        except Exception as exc:
            return f"{type(exc).__name__}: {exc}"

    def analyser(self, texte: str, contexte: str) -> SortieLLM:
        """contexte : une ligne décrivant l'étape (« question posée : ... ; propositions : ... »)."""
        prompt = f"Contexte : {contexte}\nPhrase du patient : « {texte} »"
        t0 = time.perf_counter()
        try:
            r = self.client.chat(
                model=self.modele, format=JSON_SCHEMA, keep_alive=self.keep_alive,
                messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                options={"temperature": 0, "num_predict": 200, "num_ctx": self.num_ctx})
            brut = json.loads(_lire(r, "message", "content"))
            self.compteurs.appels += 1
            self.compteurs.secondes += time.perf_counter() - t0
            for champ, attr in (("jetons_entree", "prompt_eval_count"), ("jetons_sortie", "eval_count")):
                try:
                    setattr(self.compteurs, champ, getattr(self.compteurs, champ) + int(_lire(r, attr)))
                except (KeyError, AttributeError, TypeError, ValueError):
                    pass
        except Exception as exc:
            self.compteurs.erreurs += 1
            return SortieLLM(valide=False, erreur=f"{type(exc).__name__}: {exc}")
        s = valider(brut)
        if not s.valide:
            self.compteurs.invalides += 1
        return s


class LLMRegles:
    """Faux LLM à règles : mêmes entrées/sorties qu'AgentLLM, aucune dépendance (tests, évaluation hors ligne)."""

    def __init__(self):
        self.compteurs = Compteurs()

    def analyser(self, texte: str, contexte: str) -> SortieLLM:
        from src.agent.extracteur import extraire
        self.compteurs.appels += 1
        return extraire(texte)