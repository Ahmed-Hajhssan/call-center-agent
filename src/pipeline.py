"""Pipeline de bout en bout : audio -> qualité -> STT -> routage (WP3) -> réponse -> TTS.

Usage (depuis la racine du dépôt) :
    python -m src.pipeline --audio data/audios/appel_01.wav
    python -m src.pipeline --audio data/audios/appel_01.wav --repeat 3   # latence à chaud
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path

from src.audio.quality import assess_quality
from src.nlu.qualification import STT_CONF_MOYEN
from src.nlu.router import (CLARIFIER, CONTINUER_AGENT, REPONSE_DIRECTE, TRANSFERT_HUMAIN,
                            Decision, Router)
from src.agent.dialogue import est_negation_claire

LOG_PATH = Path("logs/turns.csv")
DEFAULT_VOICE = "models/piper/fr_FR-siwis-medium.onnx"

# Motifs d'escalade qui passent AVANT toute demande de confirmation (sécurité) :
# même avec un audio dégradé, on ne fait pas répéter quelqu'un qui décrit une urgence.
MOTIFS_PRIORITAIRES = {"urgence", "demande_humain"}
# « Non, aucune grossesse », « Pas de pacemaker », « Je n'ai rien » : réponse négative, pas une question de santé
RE_REPONSE_NEGATIVE = re.compile(r"(non\b|pas\b|aucun|je n['’ ]|je ne\b|rien\b)")
ATTENTES_SENSIBLES = ("securite", "confirmation", "annulation")     # questions de l'agent où un « oui/non » mal entendu est dangereux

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
    examen_id: str | None = None        # WP4 : examen identifié (None si pas de bot / pas identifié)
    bot: dict | None = None             # WP4 : sortie complète du bot niveau 1
    agent: dict | None = None           # WP6 : sortie de l'agent virtuel (étape, source de la réponse, appels LLM)

    def to_dict(self) -> dict:
        return asdict(self)


class Pipeline:
    def __init__(self, voice_path: str = DEFAULT_VOICE, stt=None, tts=None, router: Router | None = None,
                 bot=None, agent=None, detecteur_frustration=None):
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
        self.contexte = None        # état du bot d'un tour à l'autre (question posée au tour précédent)
        self.agent = agent          # AgentVirtuel (WP6) ; prend le relais du bot WP4 sur la branche nouveau_rdv
        # WP5 : détecteur de frustration. Pendant un rendez-vous, c'est l'agent qui l'utilise (2 niveaux) ;
        # ici il ne sert qu'HORS dialogue (premier tour, après une réponse FAQ), en niveau « frustration nette » seulement.
        self.detecteur = detecteur_frustration or getattr(agent, "detecteur", None)
        if self.agent is not None and self.agent.faq is None:
            self.agent.faq = self._faq               # question pratique en cours de dialogue -> RAG FAQ (WP3)

    def _frustre(self, texte: str) -> bool:
        """Frustration nette (niveau 2) selon le détecteur WP5 ; accepte aussi un simple callable(texte) -> bool."""
        det = self.detecteur
        if det is None:
            return False
        return det.niveau(texte) >= 2 if hasattr(det, "niveau") else bool(det(texte))
    
    def _faq(self, texte: str) -> str | None:
        d = self.router.decider(texte)
        return d.reponse if d.action == REPONSE_DIRECTE else None

    def _tour_agent(self, text: str, intention: str | None = None):
        """Un tour de l'agent WP6 -> (action pipeline, texte à dire, trace JSON). Réinitialise en fin de dialogue."""
        r = self.agent.tour(text, intention)
        action = {"continuer": CONTINUER_AGENT, "transfert_humain": TRANSFERT_HUMAIN, "fin": "rdv_confirme",
                  "annule": "rdv_annule", "termine": "fin_appel"}[r.action]
        if r.action != "continuer":
            self.agent.reinitialiser()
        return action, r.texte, r.to_dict()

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
        agent_out: dict | None = None
        motif_force: str | None = None
        if quality.status == "unusable" or not text:
            action, reply = "repeter", MSG_REPETER
        else:
            decision = self.router.decider(text, conf, clarifications_deja_posees)
            agent_en_cours = self.agent is not None and self.agent.en_cours
            # Le routeur ne voit pas le contexte : un « oui » / « non » seul y est classé « audio inexploitable ».
            # Pendant un dialogue, c'est la réponse à la question de l'agent ; seule une vraie confiance STT basse fait répéter.
            mot_court = (agent_en_cours and decision.motif == "audio_inexploitable"
                         and "stt_conf_basse" not in decision.qualification.cues)
            # Réponse à la question de sécurité (« Non, aucune grossesse », « pas de pacemaker ») : le mot médical
            # est dans la réponse, pas une question de santé. Le routeur ne voit pas le contexte, l'agent décide.
            reponse_securite = (agent_en_cours and self.agent.fiche.attente == "securite"
                                and decision.motif == "hors_perimetre_medical"
                                and bool(RE_REPONSE_NEGATIVE.match(text.strip().lower())) and "?" not in text)
            # Négation claire à la question de sécurité (« Pas de grossesse », « Non, tout est bon ») : la confiance
            # Whisper est naturellement basse sur les phrases très courtes ; l'agent la lit, il n'y a rien à répéter.
            reponse_claire = (agent_en_cours and self.agent.fiche.attente == "securite"
                              and len(text.split()) >= 3 and est_negation_claire(text))
            if decision.motif == "audio_inexploitable" and not mot_court:
                action, reply = "repeter", MSG_REPETER
            elif (not agent_en_cours and decision.action != TRANSFERT_HUMAIN and conf >= STT_CONF_MOYEN
                  and self._frustre(text)):
                action, reply, motif_force = TRANSFERT_HUMAIN, MSG_TRANSFERT, "frustration"   # WP5 hors dialogue
            elif ((quality.status == "degraded" or decision.a_confirmer or (mot_court and conf < STT_CONF_MOYEN))
                  and not reponse_claire and decision.motif not in MOTIFS_PRIORITAIRES
                  and (not agent_en_cours or self.agent.fiche.attente in ATTENTES_SENSIBLES)):
                # Audio douteux. Pendant un rendez-vous, « Avez-vous dit : … ? » casserait le dialogue (la réponse
                # suivante ne serait plus reliée à la question) : on ne redemande que sur les questions où une
                # erreur d'écoute est dangereuse (sécurité, confirmation), et on fait répéter. Ailleurs,
                # l'agent valide lui-même (créneaux proposés par le code, récapitulatif avant confirmation).
                if agent_en_cours:
                    action, reply = "repeter", MSG_REPETER
                else:
                    action, reply = "confirmer", MSG_CONFIRMER.format(text=text)
            elif agent_en_cours and (decision.action != TRANSFERT_HUMAIN or mot_court or reponse_securite or reponse_claire):
                action, reply, agent_out = self._tour_agent(text)           # conversation de RDV en cours (WP6)
            else:
                action, reply = self._reponse(decision)
                if action == CONTINUER_AGENT and self.agent is not None and decision.branche in ("nouveau_rdv", "rdv_existant"):
                    action, reply, agent_out = self._tour_agent(text, decision.branche)   # WP6 : prise ou annulation de RDV
                elif action == CONTINUER_AGENT and decision.branche == "nouveau_rdv":
                    if self.bot is not None:
                        bot_res = self.bot.identifier(text, self.contexte)
                        self.contexte = bot_res.contexte() if bot_res.statut == "clarifier" else None
                        bot_out = bot_res.to_dict()
                        if bot_res.statut == "clarifier":
                            action, reply = CLARIFIER, bot_res.question
                        else:
                            reply = f"Très bien, {bot_res.libelle}. À quelle date souhaitez-vous le rendez-vous ?"
                elif self.agent is not None and action == TRANSFERT_HUMAIN:
                    self.agent.reinitialiser()                              # transfert décidé par le routeur
        t_route = time.perf_counter() - t0

        # 4) TTS
        out_path, t_tts = self.tts.synthesize(reply, audio_out)

        total = time.perf_counter() - t_start
        timings = {"quality_s": round(t_quality, 3), "stt_s": round(t_stt, 3),
                   "route_s": round(t_route, 3), "tts_s": round(t_tts, 3), "total_s": round(total, 3)}
        return TurnResult(audio_in, out_path, action,
                          decision.branche if decision else None, motif_force or (decision.motif if decision else None),
                          decision.faq_id if decision else None,
                          text, conf, reply, quality.to_dict(), timings,
                          (bot_out or {}).get("examen_id") or ((agent_out or {}).get("fiche") or {}).get("examen_id"),
                          bot_out, agent_out)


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
    ap.add_argument("--agent", action="store_true", help="WP6 : agent virtuel complet à la place du bot WP4 seul")
    ap.add_argument("--frustration", action="store_true", help="WP5 : détecteur de frustration (models/frustration.pt)")
    args = ap.parse_args()

    from src.bot.bot_niveau1 import BotNiveau1
    bot = agent = None
    if args.agent:                                  # WP6 : agent complet (le bot WP4 en fait partie, sans son propre LLM)
        from src.agent.agenda import Agenda
        from src.agent.dialogue import AgentVirtuel
        from src.agent.llm_agent import AgentLLM
        llm = AgentLLM()
        err = llm.chauffer()
        print("[agent] LLM prêt" if not err else f"[agent] LLM indisponible ({err}) : règles seules")
        Path("logs").mkdir(exist_ok=True)
        detecteur = None
        if args.frustration:
            from src.nlu.frustration import DetecteurFrustration
            detecteur = DetecteurFrustration.charger(seuil_transfert=0.60, seuil_alerte=0.28)   # seuils choisis sur dev
        agent = AgentVirtuel(llm, Agenda("logs/agenda.db"), bot=BotNiveau1(), detecteur_frustration=detecteur)
    else:                                           # WP4 seul, comme avant : bot + LLM de secours local
        from src.bot.llm_fallback import OllamaFallback
        llm = OllamaFallback()                      # modèle par défaut : qwen2.5:3b-instruct
        bot = BotNiveau1(llm=llm)
    pipe = Pipeline(args.voice, bot=bot, agent=agent)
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