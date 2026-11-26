"""TTS : Piper (CPU). Réponse de l'agent -> fichier WAV."""
from __future__ import annotations

import time
import wave
from pathlib import Path

DEFAULT_VOICE = "models/piper/fr_FR-siwis-medium.onnx"


class Synthesizer:
    def __init__(self, voice_path: str = DEFAULT_VOICE):
        from piper import PiperVoice

        path = Path(voice_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Voix Piper introuvable : {path}\n"
                "Téléchargez-la : python -m piper.download_voices fr_FR-siwis-medium "
                "--data-dir models/piper  (voir README)"
            )
        t0 = time.perf_counter()
        self.voice = PiperVoice.load(str(path))
        self.load_time_s = time.perf_counter() - t0

    def synthesize(self, text: str, out_path: str) -> tuple[str, float]:
        """Écrit `text` dans `out_path` (WAV). Retourne (chemin, latence en secondes)."""
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        with wave.open(str(out_path), "wb") as wav_file:
            if hasattr(self.voice, "synthesize_wav"):   # piper-tts >= 1.3
                self.voice.synthesize_wav(text, wav_file)
            else:                                        # anciennes versions
                self.voice.synthesize(text, wav_file)
        return str(out_path), round(time.perf_counter() - t0, 3)