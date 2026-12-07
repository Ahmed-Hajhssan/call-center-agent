"""STT : Whisper large-v3-turbo via faster-whisper, avec score de confiance."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, asdict

from src.audio.quality import load_audio

def _add_nvidia_dll_dirs() -> None:
    """Windows : rend visibles les DLL CUDA installées via pip."""
    import importlib.util
    import os
    import sys

    if sys.platform != "win32":
        return
    for pkg in ("nvidia.cublas", "nvidia.cudnn"):
        try:
            spec = importlib.util.find_spec(pkg)
        except ModuleNotFoundError:
            continue
        for base in (spec.submodule_search_locations or []) if spec else []:
            bin_dir = os.path.join(base, "bin")
            if os.path.isdir(bin_dir):
                os.add_dll_directory(bin_dir)
                os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")


_add_nvidia_dll_dirs()

MODEL_NAME = "large-v3-turbo"

# Vocabulaire du domaine donné à Whisper : il oriente le décodage vers « coccyx », « pacemaker », « IRM »...
# (SANS_PROMPT=1 dans l'environnement le désactive, pour comparer le WER avant/après dans le rapport)
PROMPT_DOMAINE = ("Centre d'imagerie médicale. Rendez-vous pour une IRM, un scanner, une échographie, "
                  "une radiographie ou une mammographie : genou, coccyx, sacrum, thorax, poignet, hanche, rachis. "
                  "J'ai un pacemaker, un stimulateur cardiaque, un implant. Je suis enceinte.")


@dataclass
class STTResult:
    text: str
    confidence: float      # 0..1 (moyenne pondérée des probabilités des segments)
    language: str
    audio_duration_s: float
    latency_s: float       # temps de transcription seul (hors chargement du modèle)

    def to_dict(self) -> dict:
        return asdict(self)


class Transcriber:
    def __init__(self, model_name: str = MODEL_NAME, language: str | None = "fr",
                 device: str = "auto", compute_type: str | None = None,
                 initial_prompt: str | None = PROMPT_DOMAINE):
        from faster_whisper import WhisperModel

        if device == "auto":
            try:
                import ctranslate2
                device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
            except Exception:
                device = "cpu"
        if compute_type is None:
            # int8_float16 : ~1,5 Go de VRAM, compatible avec 4 Go
            compute_type = "int8_float16" if device == "cuda" else "int8"

        import os
        self.initial_prompt = None if os.environ.get("SANS_PROMPT") == "1" else initial_prompt
        self.language = language
        self.device = device
        t0 = time.perf_counter()
        self.model = WhisperModel(model_name, device=device, compute_type=compute_type)
        self.load_time_s = time.perf_counter() - t0

    def transcribe(self, audio_path: str) -> STTResult:
        t0 = time.perf_counter()
        # Décodage par librosa (numpy 16 kHz mono) : évite toute dépendance à PyAV/ffmpeg
        audio = load_audio(audio_path)
        segments, info = self.model.transcribe(
            audio,
            language=self.language,
            beam_size=1,                 # plus rapide ; passer à 5 pour comparer la qualité (WER)
            vad_filter=True,             # ignore les silences
            condition_on_previous_text=False,
            initial_prompt=self.initial_prompt,   # vocabulaire du domaine (voir PROMPT_DOMAINE)
        )
        segments = list(segments)        # le générateur s'exécute ici
        latency = time.perf_counter() - t0

        text = " ".join(s.text.strip() for s in segments).strip()
        confidence = self._confidence(segments)
        return STTResult(text, confidence, info.language, round(info.duration, 2), round(latency, 3))

    @staticmethod
    def _confidence(segments) -> float:
        """exp(avg_logprob) pondéré par la durée, atténué par la probabilité de non-parole."""
        total = sum(max(s.end - s.start, 1e-3) for s in segments)
        if not segments or total <= 0:
            return 0.0
        conf = 0.0
        for s in segments:
            w = max(s.end - s.start, 1e-3) / total
            conf += w * math.exp(s.avg_logprob) * (1.0 - s.no_speech_prob)
        return round(min(max(conf, 0.0), 1.0), 3)