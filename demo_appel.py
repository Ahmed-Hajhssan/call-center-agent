"""Appel complet audio -> audio sur plusieurs tours (WP1 à WP4 + WP6), dans UNE seule session.

Le patient est simulé : chaque phrase du scénario est d'abord transformée en fichier audio (voix Piper),
puis envoyée au pipeline exactement comme un vrai appel : qualité -> Whisper -> routage -> agent -> Piper.
L'agent garde sa mémoire d'un tour à l'autre (comme au téléphone).

Usage (depuis la racine du projet) :
    python demo_appel.py                          # scénario « rdv » : rendez-vous complet en 7 tours
    python demo_appel.py --scenario securite      # patient avec pacemaker -> transfert humain
    python demo_appel.py --scenario annulation    # rendez-vous existant -> l'agent le retrouve et l'annule
    python demo_appel.py --dossier outputs/mes_audios   # tes propres enregistrements (tour_01.wav, tour_02.wav...)
    python demo_appel.py --sans-chauffe           # mesurer aussi le démarrage à froid

Sorties : outputs/appel/<scénario>/tour_01_patient.wav, tour_01_agent.wav, ... (à écouter pour la démo) + logs/turns.csv
(si un .wav est ouvert dans un lecteur, le script écrit un fichier voisin « _2 » au lieu de planter)
"""
from __future__ import annotations

import argparse
import re
import statistics
import unicodedata
from pathlib import Path

SCENARIOS = {
    # (phrase du patient) : un appel de rendez-vous complet, comme dans le test texte validé
    "rdv": {
        "tours": [
            "Bonjour, je voudrais prendre rendez-vous pour une IRM du genou.",
            "Le genou gauche.",
            "Non, je n'ai rien de tout ça.",
            "Mardi matin, s'il vous plaît.",
            "Le premier.",
            "Je m'appelle Amal Balti, mon numéro est le cinquante-cinq, quatorze, trente-six, vingt-sept.",
            "Oui, c'est bon.",
        ],
        "attendu": "rdv_confirme",
    },
    # le patient change d'avis sur le jour : lundi proposé, puis « plutôt jeudi »
    "changement": {
        "tours": [
            "Bonjour, je voudrais prendre rendez-vous pour une IRM du genou.",
            "Le genou gauche.",
            "Non, je n'ai rien de tout ça.",
            "Lundi matin, s'il vous plaît.",
            "Finalement lundi ne me convient pas, plutôt jeudi après-midi.",
            "Le premier.",
            "Je m'appelle Amal Balti, mon numéro est le cinquante-cinq, quatorze, trente-six, vingt-sept.",
            "Oui, c'est bon.",
        ],
        "attendu": "rdv_confirme",
    },
    # rendez-vous déjà pris (créé avant l'appel) : l'agent le retrouve par nom + téléphone, puis passe la main à un conseiller pour valider
    "annulation": {
        "tours": [
            "Bonjour, je voudrais annuler mon rendez-vous.",
            "Je m'appelle Amal Balti, mon numéro est le cinquante-cinq, quatorze, trente-six, vingt-sept.",
            "Oui, annulez-le s'il vous plaît.",
        ],
        "attendu": "transfert_humain",     # le bot identifie le rendez-vous, un conseiller valide l'annulation
        "rdv_existant": {"nom": "Balti", "prenom": "Amal", "telephone": "55 14 36 27", "exam": "IRM du genou gauche"},
    },
    # autres examens : sans latéralité (scanner), à jeun (échographie), main droite (radiographie)
    "scanner": {
        "tours": [
            "Bonjour, j'aimerais un rendez-vous pour un scanner thoracique.",
            "Non, je n'ai rien de tout ça.",
            "Jeudi après-midi.",
            "Le premier.",
            "Je m'appelle Sami Trabelsi, mon numéro est le vingt, trente-trois, quarante-quatre, cinquante-cinq.",
            "Oui, c'est correct.",
        ],
        "attendu": "rdv_confirme",
    },
    "echo": {
        "tours": [
            "Bonjour, je voudrais prendre rendez-vous pour une échographie abdominale.",
            "Lundi matin.",
            "Le deuxième.",
            "Je m'appelle Sonia Ben Ali, mon numéro est le quatre-vingt-dix, vingt-deux, onze, trente-trois.",
            "Oui, c'est bon.",
        ],
        "attendu": "rdv_confirme",
    },
    "radio": {
        "tours": [
            "Bonjour, je veux une radio du poignet.",
            "Le poignet droit.",
            "Vendredi matin.",
            "Le premier.",
            "Je m'appelle Karim Jlassi, mon numéro est le vingt-quatre, quarante et un, soixante-trois, quatre-vingt-sept.",
            "Oui, parfait.",
        ],
        "attendu": "rdv_confirme",
    },
    # patient frustré : le détecteur (WP5) fait transférer à un conseiller
    "frustration": {
        "tours": [
            "Bonjour, je voudrais prendre rendez-vous pour une IRM du genou.",
            "Le genou gauche.",
            "Vous ne comprenez rien à ce que je dis, je perds mon temps avec ce robot.",
        ],
        "attendu": "transfert_humain",
    },
    # sécurité : un stimulateur cardiaque exclut l'IRM -> conseiller humain
    "securite": {
        "tours": [
            "Bonjour, je voudrais prendre rendez-vous pour une IRM du genou droit.",
            "Oui, j'ai un stimulateur cardiaque.",
        ],
        "attendu": "transfert_humain",
    },
}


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


def semer_rdv(agenda, bot, patient: dict):
    """Crée le rendez-vous que le patient viendra annuler (le lendemain matin, premier créneau libre)."""
    ex = bot.identifier(patient["exam"], None)
    jour = agenda.aujourdhui
    debut = agenda.prochains_creneaux(jour, "matin", 30, 1)[0].debut
    agenda.reserver(debut, 30, {k: patient[k] for k in ("nom", "prenom", "telephone")}, ex.examen_id, ex.libelle, "G")
    return debut


def chemin_libre(chemin: Path) -> Path:
    """Windows refuse d'écraser un .wav ouvert dans un lecteur : on essaie de le supprimer, sinon on change de nom."""
    for i in range(1, 50):
        candidat = chemin if i == 1 else chemin.with_name(f"{chemin.stem}_{i}{chemin.suffix}")
        try:
            candidat.unlink(missing_ok=True)
            return candidat
        except PermissionError:
            continue
    return chemin


def preparer_audios(phrases: list[str], tts, dossier: Path) -> list[str]:
    """Voix du patient simulée : un fichier .wav par phrase."""
    dossier.mkdir(parents=True, exist_ok=True)
    chemins = []
    for i, phrase in enumerate(phrases, 1):
        chemin = chemin_libre(dossier / f"tour_{i:02d}_patient.wav")
        tts.synthesize(phrase, str(chemin))
        chemins.append(str(chemin))
    return chemins


def jouer(pipe, audios: list[str], phrases: list[str] | None, dossier: Path, log=None) -> list[dict]:
    """Rejoue les tours dans la même session et retourne une ligne de résultat par tour."""
    lignes, clarifications = [], 0
    for i, audio in enumerate(audios, 1):
        sortie = str(chemin_libre(dossier / f"tour_{i:02d}_agent.wav"))
        r = pipe.run_turn(audio, sortie, clarifications_deja_posees=clarifications)
        if r.action == "clarifier":
            clarifications += 1
        if log:
            log(r)
        etape = (r.agent or {}).get("etape") or "-"
        source = (r.agent or {}).get("source_reponse") or "-"
        lignes.append({
            "tour": i, "dit": phrases[i - 1] if phrases else "(enregistrement)",
            "transcrit": r.transcript, "conf": r.confidence, "wer": wer(phrases[i - 1], r.transcript) if phrases else None,
            "action": r.action, "etape": etape, "source": source,
            "reponse": r.reply_text, "total_s": r.timings["total_s"], "timings": r.timings,
            "appels_llm": (r.agent or {}).get("llm_appels"),
        })
    return lignes


def afficher(lignes: list[dict]) -> None:
    for l in lignes:
        print(f"\n--- Tour {l['tour']} ---")
        print(f"Patient (dit)     : {l['dit']}")
        print(f"Patient (compris) : {l['transcrit']}" + (f"   [WER {l['wer']:.2f}]" if l["wer"] is not None else "")
              + f"   [confiance STT {l['conf']:.2f}]")
        print(f"Agent             : {l['reponse']}")
        t = l["timings"]
        print(f"                    [{l['action']} | étape={l['etape']} | source={l['source']} | LLM={l['appels_llm']}]")
        print(f"                    STT {t['stt_s']:.2f}s | agent {t['route_s']:.2f}s | TTS {t['tts_s']:.2f}s "
              f"| total {l['total_s']:.2f}s " + ("OK" if l["total_s"] < 5 else "TROP LENT"))


def resume(lignes: list[dict], attendu: str | None, rdv: list[dict]) -> bool:
    totaux = [l["total_s"] for l in lignes]
    wers = [l["wer"] for l in lignes if l["wer"] is not None]
    derniere = lignes[-1]["action"]
    ok = attendu is None or derniere == attendu
    print("\n" + "=" * 70)
    print(f"RÉSUMÉ  ({len(lignes)} tours)")
    print(f"  issue de l'appel   : {derniere}" + (f"   (attendu : {attendu}) -> {'OK' if ok else 'ÉCHEC'}" if attendu else ""))
    print(f"  latence par tour   : médiane {statistics.median(totaux):.2f}s | max {max(totaux):.2f}s "
          f"| {sum(t < 5 for t in totaux)}/{len(totaux)} tours sous 5 s")
    if wers:
        print(f"  WER moyen du STT   : {statistics.mean(wers):.2f}")
    confirmer = [l["tour"] for l in lignes if l["action"] == "confirmer"]
    repeter = [l["tour"] for l in lignes if l["action"] == "repeter"]
    if confirmer or repeter:
        print(f"  ATTENTION          : tours où le pipeline redemande (confirmer {confirmer}, répéter {repeter}) : "
              "la confiance STT était basse ; l'agent n'a pas reçu ces phrases")
    appels = [l["appels_llm"] for l in lignes if l["appels_llm"] is not None]
    if appels:
        print(f"  appels LLM / tour  : {sum(appels) / len(appels):.2f} (sur {len(appels)} tours confiés à l'agent)")
    print("  agenda             : " + ("; ".join(
        f"{r['debut']} {r['examen']} {r['prenom'] or ''} {r['nom'] or ''}".strip() for r in rdv) if rdv else "aucun rendez-vous"))
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description="Appel audio -> audio sur plusieurs tours")
    ap.add_argument("--scenario", choices=list(SCENARIOS), default="rdv")
    ap.add_argument("--dossier", help="dossier de tes propres audios (tour_01.wav, tour_02.wav, ...) au lieu de la voix simulée")
    ap.add_argument("--sortie", default="outputs/appel", help="dossier des audios générés")
    ap.add_argument("--voice", default=None, help="voix Piper (par défaut celle du pipeline)")
    ap.add_argument("--sans-chauffe", action="store_true", help="ne pas préchauffer STT/TTS (mesure à froid)")
    ap.add_argument("--sans-frustration", action="store_true", help="n'utilise pas le détecteur de frustration (WP5)")
    args = ap.parse_args()

    from src.agent.agenda import Agenda
    from src.agent.dialogue import AgentVirtuel
    from src.agent.llm_agent import AgentLLM
    from src.bot.bot_niveau1 import BotNiveau1
    from src.pipeline import DEFAULT_VOICE, Pipeline, log_turn

    llm = AgentLLM()
    err = llm.chauffer()
    print("[agent] LLM prêt" if not err else f"[agent] LLM indisponible ({err}) : règles seules")
    Path("logs").mkdir(exist_ok=True)
    db = Path("logs/agenda_demo.db")
    if db.exists():
        db.unlink()                                  # agenda vide à chaque essai : le scénario est reproductible
    agenda = Agenda(str(db))
    bot = BotNiveau1()
    detecteur = None
    if not args.sans_frustration and Path("models/frustration.pt").exists():
        from src.nlu.frustration import DetecteurFrustration
        detecteur = DetecteurFrustration.charger(seuil_transfert=0.60, seuil_alerte=0.28)   # seuils choisis sur dev
    print("[agent] détecteur de frustration " + ("actif" if detecteur else "absent"))
    pipe = Pipeline(args.voice or DEFAULT_VOICE, agent=AgentVirtuel(llm, agenda, bot=bot, detecteur_frustration=detecteur))
    print(f"[chargement] STT {pipe.stt.load_time_s:.1f}s ({pipe.stt.device}) | TTS {pipe.tts.load_time_s:.1f}s")

    sortie = Path(args.sortie) / (args.scenario if not args.dossier else "perso")      # un dossier par scénario
    sortie.mkdir(parents=True, exist_ok=True)
    if args.dossier:
        audios = sorted(str(p) for p in Path(args.dossier).glob("*.wav"))
        if not audios:
            raise SystemExit(f"Aucun .wav dans {args.dossier}")
        phrases, attendu = None, None
    else:
        sc = SCENARIOS[args.scenario]
        phrases, attendu = sc["tours"], sc["attendu"]
        if sc.get("rdv_existant"):
            print(f"[agenda] rendez-vous existant créé : {semer_rdv(agenda, bot, sc['rdv_existant']):%Y-%m-%d %H:%M} (Amal Balti)")
        audios = preparer_audios(phrases, pipe.tts, sortie)
    print(f"[appel] {len(audios)} tours -> {sortie}/")

    if not args.sans_chauffe:                        # 1er appel Whisper/Piper = chargement des noyaux CUDA : on le sort de la mesure
        pipe.stt.transcribe(audios[0])
        pipe.tts.synthesize("Bonjour.", str(sortie / "chauffe.wav"))
        try:
            (sortie / "chauffe.wav").unlink(missing_ok=True)
        except PermissionError:
            pass

    lignes = jouer(pipe, audios, phrases, sortie, log=log_turn)
    afficher(lignes)
    ok = resume(lignes, attendu, agenda.liste_rdv())
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()