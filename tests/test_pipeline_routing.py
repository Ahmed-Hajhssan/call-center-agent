"""Tests du pipeline avec STT/TTS factices (aucun GPU ni voix Piper nécessaires)."""
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from src.pipeline import Pipeline


class FauxSTT:
    load_time_s, device = 0.0, "fake"

    def __init__(self, texte, conf):
        self.texte, self.conf = texte, conf

    def transcribe(self, path):
        return SimpleNamespace(text=self.texte, confidence=self.conf, latency_s=0.01)


class FauxTTS:
    load_time_s = 0.0

    def synthesize(self, text, out_path):
        self.dernier_texte = text
        return out_path, 0.01


def audio(tmp_path, bruit=0.002, nom="a.wav"):
    sr = 16000
    t = np.arange(sr * 3) / sr
    rng = np.random.default_rng(0)
    parole = np.where((t % 1) < 0.6, 0.3 * np.sin(2 * np.pi * 200 * t) * np.sin(2 * np.pi * 3 * t) ** 2, 0)
    p = tmp_path / nom
    sf.write(p, parole + bruit * rng.standard_normal(len(t)), sr)
    return str(p)


def tour(tmp_path, texte, conf=0.9, bruit=0.002):
    tts = FauxTTS()
    pipe = Pipeline(stt=FauxSTT(texte, conf), tts=tts)
    return pipe.run_turn(audio(tmp_path, bruit), str(tmp_path / "out.wav")), tts


def test_faq_repond_directement(tmp_path):
    r, tts = tour(tmp_path, "Vous êtes ouverts le samedi ?")
    assert r.action == "reponse_directe" and r.faq_id == "FAQ02" and "samedi" in tts.dernier_texte.lower()


def test_nouveau_rdv(tmp_path):
    r, _ = tour(tmp_path, "Je voudrais une IRM du genou gauche")
    assert (r.action, r.branche) == ("continuer_agent", "nouveau_rdv")


def test_confiance_moyenne_confirme(tmp_path):
    r, _ = tour(tmp_path, "Je voudrais une IRM du genou gauche", conf=0.5)
    assert r.action == "confirmer"


def test_confiance_basse_redemande(tmp_path):
    r, _ = tour(tmp_path, "Je voudrais une IRM du genou gauche", conf=0.2)
    assert r.action == "repeter"


def test_urgence_transfert_immediat_meme_audio_degrade(tmp_path):
    r, tts = tour(tmp_path, "Mon père a un malaise, c'est une urgence", conf=0.5, bruit=0.03)
    assert r.quality["status"] == "degraded"
    assert r.action == "transfert_humain" and r.motif == "urgence"   # pas de « avez-vous dit ? »


def test_audio_inexploitable_redemande(tmp_path):
    sf.write(tmp_path / "s.wav", np.zeros(32000), 16000)
    pipe = Pipeline(stt=FauxSTT("x", 0.9), tts=FauxTTS())
    r = pipe.run_turn(str(tmp_path / "s.wav"), str(tmp_path / "o.wav"))
    assert r.action == "repeter" and r.timings["stt_s"] == 0.0