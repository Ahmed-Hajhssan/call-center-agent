"""LLM de secours du Bot niveau 1, en local via Ollama.

Le LLM ne voit QUE les candidats que le gazetteer lui soumet (3-4 examens) et doit répondre par
l'identifiant de l'un d'eux, ou null. Sa réponse est ensuite revalidée par le gazetteer
(src/bot/bot_niveau1.py) : un examen sans appui lexical dans la phrase n'est jamais accepté.

    ollama pull qwen2.5:3b-instruct          # ou qwen2.5:1.5b-instruct, llama3.2:3b
    pip install ollama

Coût maîtrisé (exigence du cahier des charges) : cache disque, compteur d'appels et de jetons.
Un appel qui échoue (Ollama éteint, délai dépassé) ne plante jamais l'appel téléphonique : le bot
retombe sur une question de clarification.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

SYSTEM = """Tu aides un centre d'imagerie médicale à identifier l'examen demandé par un patient au téléphone.
La phrase vient d'une transcription automatique : elle peut contenir des erreurs de reconnaissance.
Choisis dans la liste de candidats l'examen que le patient demande, et réponds uniquement par le JSON demandé.
Règles :
- Si aucun candidat ne correspond clairement, ou si la demande peut correspondre à plusieurs candidats, réponds null.
- N'invente jamais un examen qui n'est pas dans la liste.
- Ne juge jamais d'un contenu médical : tu identifies seulement le nom de l'examen.

Exemples :
Phrase : « je voudrais une irm du genoux » ; candidats : EX026 IRM du genou, EX071 Scanner du genou -> {"examen_id": "EX026"}
Phrase : « une écho du ventre » ; candidats : EX137 Échographie abdominale, EX138 Échographie abdomino-pelvienne -> {"examen_id": null}"""

MODELE_DEFAUT = "qwen2.5:3b-instruct"


@dataclass
class ChoixLLM:
    examen_id: str | None
    depuis_cache: bool = False
    latence_s: float = 0.0
    erreur: str | None = None


@dataclass
class Compteurs:
    appels: int = 0
    cache: int = 0
    erreurs: int = 0
    jetons_entree: int = 0
    jetons_sortie: int = 0
    secondes: float = 0.0

    def to_dict(self) -> dict:
        return {"appels": self.appels, "cache": self.cache, "erreurs": self.erreurs,
                "jetons_entree": self.jetons_entree, "jetons_sortie": self.jetons_sortie,
                "secondes": round(self.secondes, 2)}


def _lire(obj, *chemin):
    """Lit obj.a.b ou obj['a']['b'] (le client ollama renvoie un objet ou un dict selon la version)."""
    for cle in chemin:
        obj = obj[cle] if isinstance(obj, dict) else getattr(obj, cle)
    return obj


class OllamaFallback:
    def __init__(self, modele: str = MODELE_DEFAUT, host: str | None = None, timeout: float = 6.0,
                 cache_path: str | None = "logs/llm_cache.json", num_ctx: int = 1024,
                 keep_alive: str = "30m", client=None):
        self.modele, self.num_ctx, self.keep_alive = modele, num_ctx, keep_alive
        self.compteurs = Compteurs()
        self.temps_chargement_s = 0.0
        self._client = client
        self._host, self._timeout = host, timeout
        self._cache_path = Path(cache_path) if cache_path else None
        self._cache: dict[str, str | None] = {}
        if self._cache_path and self._cache_path.exists():
            self._cache = json.loads(self._cache_path.read_text(encoding="utf-8"))

    @property
    def client(self):
        if self._client is None:
            import ollama  # import tardif : le reste du bot marche sans ollama installé
            self._client = ollama.Client(host=self._host, timeout=self._timeout)
        return self._client

    def chauffer(self, timeout: float = 180.0) -> str | None:
        """Charge le modèle en mémoire (le 1er chargement peut prendre 30 s+ sur une petite carte).
        Délai long, distinct de celui des appels normaux. Renvoie None si OK, sinon le message d'erreur."""
        t0 = time.perf_counter()
        try:
            if self._client is not None:
                client = self._client
            else:
                import ollama
                client = ollama.Client(host=self._host, timeout=timeout)
            client.chat(model=self.modele, messages=[{"role": "user", "content": "ok"}],
                        options={"num_predict": 1, "num_ctx": self.num_ctx}, keep_alive=self.keep_alive)
            self.temps_chargement_s = time.perf_counter() - t0
            return None
        except Exception as exc:
            return f"{type(exc).__name__}: {exc}"

    @staticmethod
    def _cle(modele: str, texte: str, ids: list[str]) -> str:
        return hashlib.sha1(f"{modele}|{texte}|{','.join(sorted(ids))}".encode()).hexdigest()

    def choisir(self, texte: str, candidats: list[tuple[str, str]]) -> ChoixLLM:
        """candidats : [(id, libellé)]. Renvoie l'id choisi ou None (aucun / ambigu / erreur)."""
        ids = [i for i, _ in candidats]
        cle = self._cle(self.modele, texte, ids)
        if cle in self._cache:
            self.compteurs.cache += 1
            return ChoixLLM(self._cache[cle], depuis_cache=True)

        schema = {"type": "object", "properties": {"examen_id": {"enum": ids + [None]}},
                  "required": ["examen_id"]}
        liste = "\n".join(f"- {i} : {lib}" for i, lib in candidats)
        prompt = (f"Phrase du patient : « {texte} »\nCandidats :\n{liste}\n"
                  f'Réponds {{"examen_id": "<id>"}} ou {{"examen_id": null}}.')
        t0 = time.perf_counter()
        try:
            r = self.client.chat(
                model=self.modele, format=schema, keep_alive=self.keep_alive,
                messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                options={"temperature": 0, "num_predict": 30, "num_ctx": self.num_ctx})
            brut = json.loads(_lire(r, "message", "content"))
            choix = brut.get("examen_id")
            choix = choix if choix in ids else None        # jamais hors liste
            dt = time.perf_counter() - t0
            self.compteurs.appels += 1
            self.compteurs.secondes += dt
            for champ, attr in (("jetons_entree", "prompt_eval_count"), ("jetons_sortie", "eval_count")):
                try:
                    setattr(self.compteurs, champ, getattr(self.compteurs, champ) + int(_lire(r, attr)))
                except (KeyError, AttributeError, TypeError, ValueError):
                    pass
        except Exception as exc:                            # Ollama éteint, délai, JSON invalide...
            self.compteurs.erreurs += 1
            return ChoixLLM(None, latence_s=time.perf_counter() - t0, erreur=f"{type(exc).__name__}: {exc}")

        self._cache[cle] = choix
        if self._cache_path:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            self._cache_path.write_text(json.dumps(self._cache, ensure_ascii=False), encoding="utf-8")
        return ChoixLLM(choix, latence_s=dt)