"""Pipeline minimal de bout en bout : audio -> qualité -> STT -> réponse fixe -> TTS.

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

from src.audio.quality import assess_quality
from src.audio.stt import Transcriber
from src.audio.tts import Synthesizer, DEFAULT_VOICE

CONF_MIN = 0.60   # sous ce seuil, on demande confirmation (à calibrer)
LOG_PATH = Path("logs/latency.csv")

# Réponses fixes (seront remplacées par la qualification + le bot + l'agent LLM)
MSG_UNUSABLE = "Je n'ai pas bien entendu votre message. Pourriez-vous répéter, s'il vous plaît ?"
MSG_CONFIRM = "Je ne suis pas certain d'avoir bien compris. Avez-vous dit : {text} ?"
MSG_OK = "Merci, j'ai bien compris votre demande : {text}. Je m'en occupe."


@dataclass
class TurnResult:
    audio_in: str
    audio_out: str
    action: str                 # "reply" | "confirm" | "repeat"
    transcript: str
    confidence: float
    reply_text: str
    quality: dict
    timings: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class Pipeline:
    def __init__(self, voice_path: str = DEFAULT_VOICE):
        self.stt = Transcriber()
        self.tts = Synthesizer(voice_path)

    def run_turn(self, audio_in: str, audio_out: str = "outputs/reponse.wav") -> TurnResult:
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

        # 3) Décision + réponse fixe
        if quality.status == "unusable" or not text:
            action, reply = "repeat", MSG_UNUSABLE
        elif quality.status == "degraded" or conf < CONF_MIN:
            action, reply = "confirm", MSG_CONFIRM.format(text=text)
        else:
            action, reply = "reply", MSG_OK.format(text=text)

        # 4) TTS
        out_path, t_tts = self.tts.synthesize(reply, audio_out)

        total = time.perf_counter() - t_start
        timings = {"quality_s": round(t_quality, 3), "stt_s": round(t_stt, 3),
                   "tts_s": round(t_tts, 3), "total_s": round(total, 3)}
        return TurnResult(audio_in, out_path, action, text, conf, reply, quality.to_dict(), timings)


def log_latency(result: TurnResult) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    new = not LOG_PATH.exists()
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["audio", "action", "snr_db", "confidence", "quality_s", "stt_s", "tts_s", "total_s"])
        t = result.timings
        w.writerow([result.audio_in, result.action, result.quality["snr_db"], result.confidence,
                    t["quality_s"], t["stt_s"], t["tts_s"], t["total_s"]])


def main() -> None:
    ap = argparse.ArgumentParser(description="Pipeline audio -> audio minimal")
    ap.add_argument("--audio", required=True, help="fichier audio patient (wav/mp3...)")
    ap.add_argument("--out", default="outputs/reponse.wav")
    ap.add_argument("--voice", default=DEFAULT_VOICE)
    ap.add_argument("--repeat", type=int, default=1, help="nb d'exécutions (la 1re inclut le warm-up)")
    args = ap.parse_args()

    pipe = Pipeline(args.voice)
    print(f"[chargement] STT {pipe.stt.load_time_s:.1f}s ({pipe.stt.device}) | TTS {pipe.tts.load_time_s:.1f}s")

    for i in range(args.repeat):
        r = pipe.run_turn(args.audio, args.out)
        log_latency(r)
        print(f"\n--- Tour {i + 1}/{args.repeat} ---")
        print(json.dumps(r.to_dict(), ensure_ascii=False, indent=2))
        flag = "OK" if r.timings["total_s"] < 5 else "TROP LENT"
        print(f"Latence audio->audio : {r.timings['total_s']:.2f}s (cible < 5s) -> {flag}")


if __name__ == "__main__":
    main()