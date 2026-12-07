"""Diagnostic STT : d'où vient l'erreur de transcription ? (n'importe aucun de tes réglages, ne modifie rien)

Usage :
    python diagnostic_stt.py data/audios/AU001_PH0196_propre.wav
    python diagnostic_stt.py data/audios/AU051_PH0102_propre.wav --modele large-v3

Il fait 3 choses :
  1. retrouve la phrase de référence (id PHxxxx dans le nom du fichier -> data/phrases_patient.csv) ;
  2. transcrit le MÊME audio avec 5 réglages de Whisper et calcule le WER de chacun ;
  3. liste les mots que Whisper trouve peu sûrs (probabilité basse) et teste ce que le gazetteer en fait.

Lecture des résultats : voir la fin de l'affichage.
"""
import argparse
import csv
import re
import time
import unicodedata
from pathlib import Path

import src.audio.stt  # noqa: F401  (rend visibles les DLL CUDA sous Windows, comme dans ton pipeline)
from src.audio.quality import load_audio

PROMPT = ("Centre d'imagerie médicale. Rendez-vous pour une IRM, un scanner, une échographie, "
          "une radiographie ou une mammographie : genou, coccyx, sacrum, thorax, poignet, hanche, rachis. "
          "J'ai un pacemaker, un stimulateur cardiaque, un implant. Je suis enceinte.")

# (nom, beam_size, vad_filter, initial_prompt)
CONFIGS = [
    ("A actuel : beam 1, VAD, sans prompt", 1, True, None),
    ("B beam 1, VAD, AVEC prompt", 1, True, PROMPT),
    ("C beam 5, VAD, sans prompt", 5, True, None),
    ("D beam 5, VAD, AVEC prompt", 5, True, PROMPT),
    ("E beam 5, SANS VAD, sans prompt", 5, False, None),
]


def normaliser(t: str) -> list[str]:
    t = unicodedata.normalize("NFD", t.lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    return re.findall(r"[a-z0-9]+", t)


def wer(ref: str, hyp: str) -> float:
    r, h = normaliser(ref), normaliser(hyp)
    if not r:
        return 0.0
    d = list(range(len(h) + 1))
    for i, mr in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, mh in enumerate(h, 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (mr != mh))
            prev, d[j] = d[j], cur
    return d[len(h)] / len(r)


def reference(audio: Path):
    m = re.search(r"(PH\d{4})", audio.name)
    if not m:
        return None
    for ligne in csv.DictReader(open("data/phrases_patient.csv", encoding="utf-8")):
        if ligne["id"] == m.group(1):
            return ligne
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--modele", default="large-v3-turbo", help="ex. large-v3 (plus précis, plus lourd) ou medium")
    ap.add_argument("--seuil-mot", type=float, default=0.60, help="un mot sous cette probabilité est jugé peu sûr")
    args = ap.parse_args()

    audio_path = Path(args.audio)
    ref = reference(audio_path)
    print(f"Audio      : {audio_path}")
    if ref:
        print(f"Référence  : {ref['phrase']}")
        print(f"             examen attendu = {ref['examen_id'] or '(aucun)'} | difficulté = {ref['difficulte']} | origine = {ref['origine']}")
    else:
        print("Référence  : introuvable (le nom de fichier ne contient pas PHxxxx) -> pas de WER")

    from faster_whisper import WhisperModel
    import ctranslate2
    device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    compute = "int8_float16" if device == "cuda" else "int8"
    t0 = time.perf_counter()
    model = WhisperModel(args.modele, device=device, compute_type=compute)
    print(f"Modèle     : {args.modele} ({device}, {compute}) chargé en {time.perf_counter() - t0:.1f}s\n")
    audio = load_audio(str(audio_path))

    try:
        from src.bot.bot_niveau1 import BotNiveau1
        bot = BotNiveau1()
    except Exception as e:                      # le diagnostic STT ne doit pas dépendre du bot
        bot, err = None, e
        print(f"(bot indisponible : {err})")

    resultats = []
    for nom, beam, vad, prompt in CONFIGS:
        t0 = time.perf_counter()
        segments, _ = model.transcribe(audio, language="fr", beam_size=beam, vad_filter=vad,
                                       condition_on_previous_text=False, initial_prompt=prompt,
                                       word_timestamps=True)
        segments = list(segments)
        dt = time.perf_counter() - t0
        texte = " ".join(s.text.strip() for s in segments).strip()
        mots = [w for s in segments for w in (s.words or [])]
        douteux = [f"{w.word.strip()}({w.probability:.2f})" for w in mots if w.probability < args.seuil_mot]
        w = wer(ref["phrase"], texte) if ref else None
        ex = None
        if bot is not None:
            r = bot.identifier(texte, None)
            ex = r.examen_id
        resultats.append((nom, w, ex))
        print(f"== {nom}  [{dt:.1f}s]")
        print(f"   texte   : {texte}")
        if w is not None:
            print(f"   WER     : {w:.2f}")
        print(f"   douteux : {', '.join(douteux) if douteux else '(aucun mot sous le seuil)'}")
        if bot is not None:
            ok = ""
            if ref and ref["examen_id"]:
                ok = "  -> BON" if ex == ref["examen_id"] else "  -> MAUVAIS (attendu " + ref["examen_id"] + ")"
            print(f"   gazetteer : examen_id={ex}{ok}")
        print()

    print("=" * 70)
    print("RÉSUMÉ")
    for nom, w, ex in resultats:
        print(f"  {nom:<40} WER={'-' if w is None else f'{w:.2f}'}  examen={ex}")
    print("""
COMMENT LIRE :
 - Si TOUTES les configurations écrivent le même mot faux (ex. « Conxix ») : Whisper n'entend pas ce mot.
   Cause probable : l'audio synthétique prononce mal le mot (défaut du jeu de données), pas ton code.
   Écoute le .wav : si TOI tu comprends « coccyx », le défaut vient du modèle ; sinon, de l'audio.
 - Si le prompt (B, D) corrige le mot : l'initial_prompt est utile -> on l'ajoute dans stt.py.
 - Si beam 5 (C, D) corrige : il vaut mieux passer à beam_size=5 (un peu plus lent).
 - Si E (sans VAD) change le texte : le filtre de silences coupe le début ou la fin de la phrase.
 - Un mot « douteux » (probabilité basse) confirme que Whisper hésite sur CE mot.
 - Si le texte est bon mais le gazetteer MAUVAIS : le problème est dans le bot, pas dans le STT.
""")


if __name__ == "__main__":
    main()