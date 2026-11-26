"""Qualité audio avant transcription (WP2) : estimation du SNR avec librosa.

Logique du cahier des charges : audio dégradé -> confirmer, redemander, puis transférer.
Sans signal de référence propre, le SNR est *estimé* : le bruit est approché par les
trames les plus faibles du fichier (percentile bas de l'énergie RMS) et le signal
par les trames les plus fortes (parole).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import librosa
import numpy as np

SR = 16_000  # fréquence attendue par Whisper

# Seuils indicatifs : à calibrer sur vos ~20 audios de test (WP1) puis à justifier dans le rapport.
SNR_OK_DB = 15.0        # >= : bonne qualité
SNR_UNUSABLE_DB = 5.0   # <  : inexploitable
MIN_DURATION_S = 0.5
MAX_CLIPPING_RATIO = 0.01


@dataclass
class AudioQuality:
    snr_db: float
    duration_s: float
    clipping_ratio: float
    speech_ratio: float
    status: str  # "ok" | "degraded" | "unusable"
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


def load_audio(path: str, sr: int = SR) -> np.ndarray:
    """Charge l'audio en mono, rééchantillonné à `sr`."""
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y


def estimate_snr_db(y: np.ndarray, sr: int = SR, frame_ms: int = 25, hop_ms: int = 10) -> tuple[float, float]:
    """Retourne (snr_db, speech_ratio) à partir de l'énergie RMS par trame."""
    frame = int(sr * frame_ms / 1000)
    hop = int(sr * hop_ms / 1000)
    if len(y) < frame:
        return 0.0, 0.0
    rms = librosa.feature.rms(y=y, frame_length=frame, hop_length=hop)[0]
    power = rms ** 2 + 1e-12

    noise_power = np.percentile(power, 10)          # trames les plus calmes = bruit de fond
    speech = power[power >= np.percentile(power, 50)]   # moitié la plus énergique = parole
    speech_power = speech.mean()
    snr = 10.0 * np.log10(speech_power / noise_power)
    # speech_ratio : part des trames nettement au-dessus du bruit (> 4x)
    speech_ratio = float(np.mean(power > noise_power * 4.0))
    return float(snr), speech_ratio


def assess_quality(path: str) -> AudioQuality:
    """Évalue un fichier audio et décide : ok / degraded / unusable."""
    y = load_audio(path)
    duration = len(y) / SR
    clipping = float(np.mean(np.abs(y) >= 0.999)) if len(y) else 0.0
    snr, speech_ratio = estimate_snr_db(y)

    if duration < MIN_DURATION_S:
        status, reason = "unusable", "audio trop court"
    elif np.max(np.abs(y)) < 1e-4:
        status, reason = "unusable", "audio silencieux"
    elif snr < SNR_UNUSABLE_DB:
        status, reason = "unusable", f"SNR trop faible ({snr:.1f} dB)"
    elif snr < SNR_OK_DB or clipping > MAX_CLIPPING_RATIO:
        status, reason = "degraded", f"SNR {snr:.1f} dB, saturation {clipping:.2%}"
    else:
        status, reason = "ok", f"SNR {snr:.1f} dB"

    return AudioQuality(round(snr, 2), round(duration, 2), round(clipping, 4),
                        round(speech_ratio, 3), status, reason)


if __name__ == "__main__":
    import json
    import sys

    print(json.dumps(assess_quality(sys.argv[1]).to_dict(), ensure_ascii=False, indent=2))