"""Pipeline de bout en bout : audio -> qualité -> STT -> routage (WP3) -> réponse -> TTS.

Usage (depuis la racine du dépôt) :
    python -m src.pipeline --audio data/audios/appel_01.wav
    python -m src.pipeline --audio data/audios/appel_01.wav --repeat 3   # latence à chaud
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path
from src.bot.bot_niveau1 import BotNiveau1
from src.bot.llm_fallback import OllamaFallback

from src.audio.quality import assess_quality
from src.nlu.router import (CLARIFIER, CONTINUER_AGENT, REPONSE_DIRECTE, TRANSFERT_HUMAIN,
                            Decision, Router)

LOG_PATH = Path("logs/turns.csv")
DEFAULT_VOICE = "models/piper/fr_FR-siwis-medium.onnx"

# Motifs d'escalade qui passent AVANT toute demande de confirmation (sécurité) :
# même avec un audio dégradé, on ne fait pas répéter quelqu'un qui décrit une urgence.
MOTIFS_PRIORITAIRES = {"urgence", "demande_humain"}

# Réponses fixes (le Bot WP4 et l'agent WP6 remplaceront les réponses « continuer_agent »)
MSG_REPETER = "Je n'ai pas bien entendu votre message. Pourriez-vous répéter, s'il vous plaît ?"
MSG_CONFIRMER = "Je ne suis pas certain d'avoir bien compris. Avez-vous dit : {text} ?"
MSG_NOUVEAU_RDV = "Très bien, je vais vous aider à prendre un rendez-vous. Quel examen souhaitez-vous passer ?"
MSG_RDV_EXISTANT = ("Je vais vous aider avec votre rendez-vous. "
                    "Pouvez-vous me donner votre nom et la date de votre rendez-vous ?")
MSG_TRANSFERT_URGENCE = "Je vous mets immédiatement en relation avec un conseiller. Ne quittez pas."
MSG_TRANSFERT = "Je vous transfère vers un conseiller qui pourra vous aider. Veuillez patienter."
MSG_FIN_FAQ = " Puis-je vous aider pour autre chose ?"


@dataclass
class TurnResult:
    audio_in: str
    audio_out: str
    action: str                 # repeter | confirmer | reponse_directe | continuer_agent | clarifier | transfert_humain
    branche: str | None
    motif: str | None
    faq_id: str | None
    transcript: str
    confidence: float
    reply_text: str
    quality: dict
    timings: dict = field(default_factory=dict)
    examen_id: str | None = None        # WP4 : examen identifié
    bot: dict | None = None             # WP4 : sortie complète du bot niveau 1

    def to_dict(self) -> dict:
        return asdict(self)


class Pipeline:
    def __init__(self, voice_path: str = DEFAULT_VOICE, stt=None, tts=None, router: Router | None = None, bot=None):
        # stt / tts injectables : permet de tester la logique sans GPU ni voix Piper
        if stt is None:
            from src.audio.stt import Transcriber
            stt = Transcriber()
        if tts is None:
            from src.audio.tts import Synthesizer
            tts = Synthesizer(voice_path)
        self.stt, self.tts = stt, tts
        self.router = router or Router()
        self.bot = bot              # BotNiveau1 (WP4) ; None = comportement WP3 inchangé
        self.contexte = None        # état du bot entre deux tours

    @staticmethod
    def _reponse(decision: Decision) -> tuple[str, str]:
        """(action, texte à dire) pour une décision de routage."""
        if decision.action == REPONSE_DIRECTE:
            return REPONSE_DIRECTE, decision.reponse + MSG_FIN_FAQ
        if decision.action == CLARIFIER:
            return CLARIFIER, decision.reponse
        if decision.action == TRANSFERT_HUMAIN:
            msg = MSG_TRANSFERT_URGENCE if decision.motif == "urgence" else MSG_TRANSFERT
            return TRANSFERT_HUMAIN, msg
        msg = MSG_NOUVEAU_RDV if decision.branche == "nouveau_rdv" else MSG_RDV_EXISTANT
        return CONTINUER_AGENT, msg

    def run_turn(self, audio_in: str, audio_out: str = "outputs/reponse.wav",
                 clarifications_deja_posees: int = 0) -> TurnResult:
        t_start = time.perf_counter()

        # 1) Qualité audio (SNR)
        t0 = time.perf_counter()
        quality = assess_quality(audio_in)
        t_quality = time.perf_counter() - t0

        # 2) STT (sauté si l'audio est inexploitable)
        text, conf, t_stt = "", 0.0, 0.0
        if quality.status != "unusable":
            res = self.stt.transcribe(audio_in)
            text, conf, t_stt = res.text, res.confidence, res.latency_s

        # 3) Routage WP3 (règles + RAG FAQ) puis choix de la réponse
        t0 = time.perf_counter()
        decision: Decision | None = None
        bot_out: dict | None = None
        if quality.status == "unusable" or not text:
            action, reply = "repeter", MSG_REPETER
        else:
            decision = self.router.decider(text, conf, clarifications_deja_posees)
            if decision.motif == "audio_inexploitable":
                action, reply = "repeter", MSG_REPETER
            elif ((quality.status == "degraded" or decision.a_confirmer)
                  and decision.motif not in MOTIFS_PRIORITAIRES):
                action, reply = "confirmer", MSG_CONFIRMER.format(text=text)
            else:
                action, reply = self._reponse(decision)
                if (self.bot is not None and action == CONTINUER_AGENT
                        and decision.branche == "nouveau_rdv"):
                    bot_res = self.bot.identifier(text, self.contexte)
                    self.contexte = bot_res.contexte() if bot_res.statut == "clarifier" else None
                    bot_out = bot_res.to_dict()
                    if bot_res.statut == "clarifier":
                        action, reply = CLARIFIER, bot_res.question
                    else:
                        reply = f"Très bien, {bot_res.libelle}. À quelle date souhaitez-vous le rendez-vous ?"
        t_route = time.perf_counter() - t0

        # 4) TTS
        out_path, t_tts = self.tts.synthesize(reply, audio_out)

        total = time.perf_counter() - t_start
        timings = {"quality_s": round(t_quality, 3), "stt_s": round(t_stt, 3),
                   "route_s": round(t_route, 3), "tts_s": round(t_tts, 3), "total_s": round(total, 3)}
        return TurnResult(audio_in, out_path, action,
                          decision.branche if decision else None, decision.motif if decision else None,
                          decision.faq_id if decision else None,
                          text, conf, reply, quality.to_dict(), timings,
                          (bot_out or {}).get("examen_id"), bot_out)


def log_turn(result: TurnResult) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    new = not LOG_PATH.exists()
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["audio", "action", "branche", "motif", "faq_id", "snr_db", "confidence",
                        "quality_s", "stt_s", "route_s", "tts_s", "total_s"])
        t = result.timings
        w.writerow([result.audio_in, result.action, result.branche, result.motif, result.faq_id,
                    result.quality["snr_db"], result.confidence,
                    t["quality_s"], t["stt_s"], t["route_s"], t["tts_s"], t["total_s"]])


def main() -> None:
    ap = argparse.ArgumentParser(description="Pipeline audio -> audio (WP2 + WP3)")
    ap.add_argument("--audio", required=True, help="fichier audio patient (wav/mp3...)")
    ap.add_argument("--out", default="outputs/reponse.wav")
    ap.add_argument("--voice", default=DEFAULT_VOICE)
    ap.add_argument("--repeat", type=int, default=1, help="nb d'exécutions (la 1re inclut le warm-up)")
    args = ap.parse_args()

    llm = OllamaFallback()          # modèle par défaut : qwen2.5:3b-instruct
    bot = BotNiveau1(llm=llm)
    pipe = Pipeline(args.voice, bot=bot)

    print(f"[chargement] STT {pipe.stt.load_time_s:.1f}s ({pipe.stt.device}) | TTS {pipe.tts.load_time_s:.1f}s")

    for i in range(args.repeat):
        r = pipe.run_turn(args.audio, args.out)
        log_turn(r)
        print(f"\n--- Tour {i + 1}/{args.repeat} ---")
        print(json.dumps(r.to_dict(), ensure_ascii=False, indent=2))
        flag = "OK" if r.timings["total_s"] < 5 else "TROP LENT"
        print(f"Latence audio->audio : {r.timings['total_s']:.2f}s (cible < 5s) -> {flag}")


if __name__ == "__main__":
    main()