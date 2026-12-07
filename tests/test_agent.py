"""Tests WP6 : agenda, dates, schéma JSON, machine à états. Hors ligne (faux LLM à règles ou faux client Ollama)."""
import json
from datetime import date, datetime

import pytest

from src.agent.agenda import Agenda
from src.agent.dates import resoudre_jour, trouver_heure
from src.agent.dialogue import AgentVirtuel
from src.agent.llm_agent import AgentLLM, LLMRegles
from src.agent.schema import valider

LUNDI = date(2026, 12, 7)


def nouvel_agent(**kw):
    return AgentVirtuel(LLMRegles(), Agenda(aujourdhui=LUNDI), **kw)


def dialogue(agent, phrases):
    return [agent.tour(p) for p in phrases]


NORMAL = ["Bonjour, je voudrais une IRM du genou.", "Le gauche.", "Non, rien de tout ça.", "Plutôt jeudi matin.",
          "Non, plutôt vendredi.", "10 heures.", "Ben Salah Sami, 20 11 22 33.", "Oui, c'est bon."]


# ---------------------------------------------------------------- agenda et dates
def test_agenda_pas_de_double_reservation():
    a = Agenda(aujourdhui=LUNDI)
    t = datetime(2026, 12, 10, 9, 0)
    assert a.reserver(t, 45, {"nom": "A"}, "EX001", "IRM", None) == 1       # 45 min = 2 créneaux
    assert not a.est_libre(datetime(2026, 12, 10, 9, 30), 30)
    assert a.reserver(datetime(2026, 12, 10, 9, 30), 30, {}, "EX001", "IRM", None) is None
    assert a.annuler(1) and a.est_libre(datetime(2026, 12, 10, 9, 30), 30)


def test_agenda_ferme_le_week_end():
    a = Agenda(aujourdhui=LUNDI)
    assert a.creneaux_libres(date(2026, 12, 12)) == []


@pytest.mark.parametrize("texte,attendu", [("jeudi", date(2026, 12, 10)), ("plutôt vendredi", date(2026, 12, 11)),
                                           ("demain", date(2026, 12, 8)), ("le 12 décembre", date(2026, 12, 12)),
                                           ("lundi", date(2026, 12, 14)), ("2026-12-10", date(2026, 12, 10))])
def test_resoudre_jour(texte, attendu):
    assert resoudre_jour(texte, LUNDI) == attendu


@pytest.mark.parametrize("texte,attendu", [("10 heures", (10, 0)), ("à 10h30", (10, 30)), ("14 h", (14, 0)), ("bonjour", None)])
def test_trouver_heure(texte, attendu):
    assert trouver_heure(texte) == attendu


# ---------------------------------------------------------------- contrat JSON
def test_schema_valeurs_hors_contrat_ramenees_a_none():
    s = valider({"lateralite": "X", "oui_non": "peut-être", "choix": 9, "sentiment": "colère", "intention": "?",
                 "reponse": "ok", "nom": "  "})
    assert s.lateralite is None and s.oui_non is None and s.choix is None and s.nom is None
    assert s.sentiment == "neutre" and s.intention == "rdv"


def test_schema_non_json():
    assert not valider("n'importe quoi").valide


# ---------------------------------------------------------------- dialogue
def test_dialogue_complet_cree_le_rdv():
    ag = nouvel_agent()
    rep = dialogue(ag, NORMAL)
    assert rep[-1].action == "fin" and rep[-1].etape == "fin"
    rdv = ag.agenda.liste_rdv()
    assert len(rdv) == 1 and rdv[0]["debut"] == "2026-12-11T10:00" and rdv[0]["lateralite"] == "G"
    assert rdv[0]["telephone"] == "20 11 22 33"


def test_un_seul_appel_llm_par_tour():
    ag = nouvel_agent()
    rep = dialogue(ag, NORMAL)
    assert all(r.llm_appels == 1 for r in rep) and ag.llm.compteurs.appels == len(NORMAL)


def test_questions_sensibles_viennent_du_code():
    rep = dialogue(nouvel_agent(), NORMAL)
    assert rep[0].source_reponse == "code_wp4" and rep[1].source_reponse == "code_wp6"
    assert all(r.source_reponse != "llm" for r in rep)


def test_securite_positive_transfere():
    rep = dialogue(nouvel_agent(), NORMAL[:2] + ["Oui, j'ai un stimulateur."])
    assert rep[-1].action == "transfert_humain" and rep[-1].motif == "securite_positive"


def test_securite_jamais_sautee():
    ag = nouvel_agent()
    dialogue(ag, ["Je voudrais une IRM du genou gauche jeudi matin."])        # tout dit d'un coup
    assert ag.fiche.etape == "securite" and ag.fiche.creneau is None


def test_securite_ambigue_transfere_apres_deux_tours():
    rep = dialogue(nouvel_agent(), NORMAL[:2] + ["Je ne sais pas trop.", "Peut-être bien."])
    assert rep[-1].action == "transfert_humain" and rep[-1].motif == "ambiguite"


@pytest.mark.parametrize("phrase,motif", [("Je veux parler à un humain.", "demande_humain"),
                                          ("Vous ne comprenez rien, c'est nul !", "frustration"),
                                          ("J'ai de la fièvre, c'est grave ?", "hors_perimetre_medical")])
def test_escalades(phrase, motif):
    r = nouvel_agent().tour(phrase)
    assert r.action == "transfert_humain" and r.motif == motif


def test_detecteur_frustration_branche():
    ag = nouvel_agent(detecteur_frustration=lambda t: "lent" in t)
    assert ag.tour("C'est vraiment trop lent").motif == "frustration"


def test_creneau_indisponible_est_signale():
    ag = nouvel_agent()
    ag.agenda.reserver(datetime(2026, 12, 11, 10, 0), 30, {}, "EX", "x", None)
    rep = dialogue(ag, NORMAL[:4] + ["Non, plutôt vendredi.", "10 heures."])
    assert "pas disponible" in rep[-1].texte and ag.fiche.creneau is None


def test_jour_complet_propose_les_prochains():
    ag = nouvel_agent()
    for h in range(8, 17):
        for m in (0, 30):
            ag.agenda.reserver(datetime(2026, 12, 10, h, m), 30, {}, "EX", "x", None)
    rep = dialogue(ag, NORMAL[:3] + ["Jeudi."])
    assert "plus de place" in rep[-1].texte


def test_week_end_refuse():
    rep = dialogue(nouvel_agent(), NORMAL[:3] + ["Samedi."])
    assert "fermé le week-end" in rep[-1].texte


def test_changement_d_avis_a_la_confirmation():
    ag = nouvel_agent()
    rep = dialogue(ag, NORMAL[:7] + ["Non, finalement mardi."])
    assert ag.fiche.jour == date(2026, 12, 8) and rep[-1].etape == "creneau" and ag.agenda.liste_rdv() == []


def test_examen_inconnu_pose_la_question_wp4():
    r = nouvel_agent().tour("Bonjour je voudrais un rendez-vous")
    assert r.etape == "examen" and r.source_reponse == "code_wp4" and r.action == "continuer"


def test_llm_en_panne_degrade_sur_les_regles():
    class Panne:
        def chat(self, **kw):
            raise ConnectionError("ollama éteint")
    ag = AgentVirtuel(AgentLLM(client=Panne()), Agenda(aujourdhui=LUNDI))
    r = ag.tour("Je voudrais une IRM du genou gauche")
    assert not r.llm_valide and r.etape == "securite"                          # continue grâce aux règles


def test_ollama_faux_client_json_valide_et_compteurs():
    class Faux:
        def chat(self, **kw):
            return {"message": {"content": json.dumps({"examen": "IRM du genou", "lateralite": "G", "sentiment": "neutre",
                                                       "intention": "rdv", "reponse": "Très bien."})},
                    "prompt_eval_count": 200, "eval_count": 40}
    llm = AgentLLM(client=Faux())
    ag = AgentVirtuel(llm, Agenda(aujourdhui=LUNDI))
    r = ag.tour("une irm du genou gauche")
    assert r.etape == "securite" and llm.compteurs.jetons_entree == 200 and llm.compteurs.appels == 1


def test_examen_invente_par_le_llm_est_rejete_par_le_gazetteer():
    class Faux:
        def chat(self, **kw):
            return {"message": {"content": json.dumps({"examen": "massage thaïlandais relaxant", "sentiment": "neutre",
                                                       "intention": "rdv", "reponse": ""})}}
    ag = AgentVirtuel(AgentLLM(client=Faux()), Agenda(aujourdhui=LUNDI))
    r = ag.tour("euh bonjour je voudrais un examen")
    assert ag.fiche.examen_id is None and r.etape == "examen"


def test_donnees_personnelles_masquees_dans_le_resume():
    rep = dialogue(nouvel_agent(), NORMAL)
    assert rep[-1].fiche["nom"] == "***" and rep[-1].fiche["telephone"] == "***"


# ---------------------------------------------------------------- pipeline (STT/TTS factices)
class _STT:
    load_time_s, device = 0.0, "fake"

    def __init__(self):
        self.texte, self.conf = "", 0.9

    def transcribe(self, path):
        from types import SimpleNamespace
        return SimpleNamespace(text=self.texte, confidence=self.conf, latency_s=0.01)


class _TTS:
    load_time_s = 0.0

    def synthesize(self, text, out_path):
        return out_path, 0.01


def _audio(tmp_path):
    import numpy as np
    import soundfile as sf
    sr, t = 16000, np.arange(48000) / 16000
    parole = np.where((t % 1) < 0.6, 0.3 * np.sin(2 * np.pi * 200 * t) * np.sin(2 * np.pi * 3 * t) ** 2, 0)
    p = tmp_path / "a.wav"
    sf.write(p, parole + 0.002 * np.random.default_rng(0).standard_normal(len(t)), sr)
    return str(p)


def test_pipeline_conversation_complete_avec_agent(tmp_path):
    from src.pipeline import Pipeline
    stt = _STT()
    pipe = Pipeline(stt=stt, tts=_TTS(), agent=nouvel_agent())
    wav, res = _audio(tmp_path), []
    for phrase in NORMAL:
        stt.texte = phrase
        res.append(pipe.run_turn(wav, str(tmp_path / "o.wav")))
    assert res[0].action == "continuer_agent" and res[-1].action == "rdv_confirme"
    assert res[-1].agent["etape"] == "fin" and res[-1].examen_id
    assert not pipe.agent.en_cours                                          # session réinitialisée après la fin


def test_pipeline_transfert_du_routeur_pendant_la_conversation(tmp_path):
    from src.pipeline import Pipeline
    stt = _STT()
    pipe = Pipeline(stt=stt, tts=_TTS(), agent=nouvel_agent())
    wav = _audio(tmp_path)
    for phrase in (NORMAL[0], "Je veux parler à un conseiller"):
        stt.texte = phrase
        r = pipe.run_turn(wav, str(tmp_path / "o.wav"))
    assert r.action == "transfert_humain" and not pipe.agent.en_cours


# --- non-régression : un label LLM abusif ne doit pas déclencher un transfert ---
def test_label_llm_medical_abusif_ne_transfere_pas():
    from src.agent.agenda import Agenda
    from src.agent.dialogue import AgentVirtuel
    from src.agent.llm_agent import LLMRegles

    class LLMAbusif(LLMRegles):
        def analyser(self, texte, contexte=""):
            s = super().analyser(texte, contexte)
            s.intention = "medical"                       # le 3B met « medical » partout
            return s

    ag = AgentVirtuel(LLMAbusif(), Agenda(":memory:"))
    r = ag.tour("Bonjour, je voudrais un IRM du genou")
    assert r.action != "transfert_humain"
    r = ag.tour("gauche")
    assert r.action != "transfert_humain"


def test_le_premier_nest_pas_un_examen():
    from src.agent.agenda import Agenda
    from src.agent.dialogue import AgentVirtuel
    from src.agent.llm_agent import LLMRegles

    ag = AgentVirtuel(LLMRegles(), Agenda(":memory:"))
    ag.tour("le premier")
    assert ag.fiche.examen_id is None


# --- non-régression issues de l'évaluation avec le vrai LLM (qwen2.5:3b) ---
def _agent(llm):
    from src.agent.agenda import Agenda
    from src.agent.dialogue import AgentVirtuel
    return AgentVirtuel(llm, Agenda(":memory:"))


def test_plage_inventee_par_le_llm_est_ignoree():
    from src.agent.llm_agent import LLMRegles

    class LLMPlageFausse(LLMRegles):
        def analyser(self, texte, contexte=""):
            s = super().analyser(texte, contexte)
            if "10 heures" in texte:
                s.plage = "apres_midi"                      # le 3B invente l'après-midi
            return s

    ag = _agent(LLMPlageFausse())
    for m in ["IRM du genou gauche", "non", "vendredi matin", "10 heures"]:
        ag.tour(m)
    assert ag.fiche.creneau is not None and ag.fiche.creneau.hour == 10


def test_securite_floue_transfere_apres_deux_reponses_floues():
    from src.agent.llm_agent import LLMRegles
    from src.agent.schema import SortieLLM

    class LLMFlou(LLMRegles):
        def analyser(self, texte, contexte=""):
            s = super().analyser(texte, contexte)
            if "sais pas" in texte or "peut-etre" in texte.lower() or "peut-être" in texte.lower():
                s.oui_non, s.intention, s.reponse = None, "autre", "D'accord, je vais vous aider."
            return s

    ag = _agent(LLMFlou())
    ag.tour("IRM du genou droit")
    r1 = ag.tour("Je ne sais pas trop")
    assert r1.action == "continuer" and r1.source_reponse != "llm"        # pas de texte LLM sur la sécurité
    r2 = ag.tour("Peut-être")
    assert r2.action == "transfert_humain" and r2.motif == "ambiguite"


def test_frustration_prime_sur_label_llm_medical():
    from src.agent.llm_agent import LLMRegles

    class LLMFrustre(LLMRegles):
        def analyser(self, texte, contexte=""):
            s = super().analyser(texte, contexte)
            s.intention, s.sentiment = "medical", "frustre"
            return s

    ag = _agent(LLMFrustre())
    ag.tour("IRM du genou")
    r = ag.tour("Vous ne comprenez rien, c'est nul !")
    assert r.action == "transfert_humain" and r.motif == "frustration"


# --- prénom / nom séparés dans l'agenda, pas d'espace en début de phrase ---
def _jusqu_a_identite(ag):
    for m in ["IRM du genou gauche", "non", "jeudi matin", "le premier"]:
        ag.tour(m)


def test_prenom_nom_separes_par_le_llm():
    from src.agent.llm_agent import LLMRegles

    class LLMNoms(LLMRegles):
        def analyser(self, texte, contexte=""):
            s = super().analyser(texte, contexte)
            if "Trabelsi" in texte:
                s.nom, s.prenom = "Trabelsi", "Leila"
            return s

    ag = _agent(LLMNoms())
    _jusqu_a_identite(ag)
    ag.tour("Trabelsi Leila 55 44 33 22")
    assert (ag.fiche.prenom, ag.fiche.nom) == ("Leila", "Trabelsi")
    r = ag.tour("Oui")
    assert r.action == "fin"
    rdv = ag.agenda.liste_rdv()[0]
    assert rdv["prenom"] == "Leila" and rdv["nom"] == "Trabelsi"


def test_prenom_nom_sans_separation_du_llm():
    from src.agent.llm_agent import LLMRegles

    ag = _agent(LLMRegles())
    _jusqu_a_identite(ag)
    ag.tour("Amal Balti 20 12 33 21")
    assert (ag.fiche.prenom, ag.fiche.nom) == ("Amal", "Balti")


def test_pas_d_espace_en_debut_de_reponse():
    from src.agent.llm_agent import LLMRegles
    from src.agent.schema import SortieLLM

    class LLMFlou(LLMRegles):
        def analyser(self, texte, contexte=""):
            s = super().analyser(texte, contexte)
            if "sais pas" in texte:
                s.oui_non, s.intention = None, "autre"
            return s

    ag = _agent(LLMFlou())
    ag.tour("IRM du genou droit")
    r = ag.tour("Je ne sais pas trop")
    assert r.texte == r.texte.strip()


# --- audio douteux pendant un rendez-vous (constaté sur un vrai appel : « Le premier. » à confiance basse) ---
def test_pipeline_confiance_basse_sur_un_choix_de_creneau_ne_casse_pas_le_dialogue(tmp_path):
    from src.pipeline import Pipeline
    stt = _STT()
    pipe = Pipeline(stt=stt, tts=_TTS(), agent=nouvel_agent())
    wav, res = _audio(tmp_path), []
    for i, phrase in enumerate(NORMAL):
        stt.texte, stt.conf = phrase, (0.5 if phrase == "10 heures." else 0.9)
        res.append(pipe.run_turn(wav, str(tmp_path / "o.wav")))
    assert all(r.action != "confirmer" for r in res)
    assert res[-1].action == "rdv_confirme"


def test_pipeline_confiance_basse_sur_la_question_de_securite_fait_repeter(tmp_path):
    from src.pipeline import Pipeline
    stt = _STT()
    pipe = Pipeline(stt=stt, tts=_TTS(), agent=nouvel_agent())
    wav = _audio(tmp_path)
    for phrase in NORMAL[:2]:                                   # jusqu'à la question de sécurité
        stt.texte = phrase
        pipe.run_turn(wav, str(tmp_path / "o.wav"))
    assert pipe.agent.fiche.attente == "securite"
    stt.texte, stt.conf = "Non", 0.5                              # « non » mal entendu : jamais pris pour acquis
    r = pipe.run_turn(wav, str(tmp_path / "o.wav"))
    assert r.action == "repeter" and pipe.agent.fiche.attente == "securite"


# --- numéro de téléphone dicté en lettres (constaté : Whisper perd ou écrit les nombres en lettres) ---
def test_chiffres_dictes_en_lettres_et_en_chiffres():
    from src.agent.dates import chiffres_dictes as c
    assert c("mon numéro est le vingt douze trente-trois vingt et un") == "20123321"
    assert c("deux zéro un deux trois trois deux un") == "20123321"
    assert c("quatre-vingt-dix-sept cinquante-cinq vingt et un soixante-dix-sept") == "97552177"
    assert c("j'ai un problème, mon numéro 20 12 trente trois vingt et un") == "20123321"   # l'article « un » ignoré
    assert len(c("c'est le 22 33 21")) == 6                                                 # chiffres perdus -> pas 8


def test_telephone_dicte_en_lettres_est_enregistre():
    ag = nouvel_agent()
    for m in ["Bonjour, je voudrais une IRM du genou gauche jeudi matin", "Non", "Le premier"]:
        ag.tour(m)
    ag.tour("Je m'appelle Amal Balti, mon numéro est le vingt douze trente-trois vingt et un")
    assert ag.fiche.telephone == "20 12 33 21" and (ag.fiche.prenom, ag.fiche.nom) == ("Amal", "Balti")


def test_telephone_incomplet_est_redemande_pas_invente():
    ag = nouvel_agent()
    for m in ["Bonjour, je voudrais une IRM du genou gauche jeudi matin", "Non", "Le premier"]:
        ag.tour(m)
    r = ag.tour("Amal Balti, mon numéro est le 22 33 21")
    assert ag.fiche.telephone is None and "redire" in r.texte                 # on dit au patient que le numéro est incomplet


def test_oui_sans_question_en_attente_ne_dit_pas_je_ne_peux_pas_vous_renseigner():
    ag = nouvel_agent()
    for m in ["Bonjour, je voudrais une IRM du genou gauche jeudi matin", "Non", "Le premier"]:
        ag.tour(m)
    r = ag.tour("Oui, c'est bon")
    assert "renseigner" not in r.texte


def test_recapitulatif_relit_le_numero():
    ag = nouvel_agent()
    for m in ["Bonjour, je voudrais une IRM du genou gauche jeudi matin", "Non", "Le premier"]:
        ag.tour(m)
    r = ag.tour("Je m'appelle Amal Balti, mon numéro est le 55 14 36 27")
    assert "55 14 36 27" in r.texte and r.etape == "confirmation"


# ---------------------------------------------------------------- rendez-vous existant : annulation
def _agent_avec_rdv(**kw):
    kw.setdefault("annulation_par_humain", False)          # annulation directe : testée ici ; le mode humain a ses tests plus bas
    ag = nouvel_agent(**kw)
    ex = ag.bot.identifier("IRM du genou gauche", None)
    rid = ag.agenda.reserver(datetime(2026, 12, 10, 10, 0), 30,
                             {"nom": "Balti", "prenom": "Amal", "telephone": "55 14 36 27"}, ex.examen_id, ex.libelle, "G")
    return ag, rid


def test_annulation_complete():
    ag, rid = _agent_avec_rdv()
    r1 = ag.tour("Bonjour, je voudrais annuler mon rendez-vous", "rdv_existant")
    assert r1.action == "continuer" and "nom" in r1.texte.lower()
    r2 = ag.tour("Amal Balti, 55 14 36 27")
    assert r2.etape == "confirmation" and "jeudi 10 à 10 h 00" in r2.texte and "annuler" in r2.texte
    r3 = ag.tour("Oui")
    assert r3.action == "annule" and "annulé" in r3.texte
    assert ag.agenda.liste_rdv() == []
    assert ag.agenda.est_libre(datetime(2026, 12, 10, 10, 0), 30)          # le créneau est de nouveau libre


def test_annulation_tout_en_une_phrase():
    ag, _ = _agent_avec_rdv()
    r = ag.tour("Je veux annuler mon rendez-vous, je m'appelle Amal Balti, mon numéro est le 55 14 36 27", "rdv_existant")
    assert r.etape == "confirmation" and r.action == "continuer"


def test_premier_tour_d_annulation_ne_prend_pas_la_phrase_pour_un_nom():
    ag, _ = _agent_avec_rdv()
    ag.tour("Je veux annuler mon rendez-vous", "rdv_existant")
    assert ag.fiche.nom is None and ag.fiche.telephone is None


def test_annulation_refusee_garde_le_rendez_vous():
    ag, _ = _agent_avec_rdv()
    ag.tour("Annuler mon rendez-vous", "rdv_existant")
    ag.tour("Amal Balti 55 14 36 27")
    r = ag.tour("Non finalement")
    assert r.action == "termine" and len(ag.agenda.liste_rdv()) == 1


def test_annulation_exige_nom_et_telephone_qui_correspondent():
    ag, _ = _agent_avec_rdv()
    ag.tour("Annuler mon rendez-vous", "rdv_existant")
    r = ag.tour("Amal Balti 20 11 22 33")                                   # bon nom, mauvais téléphone
    assert "ne trouve pas" in r.texte and len(ag.agenda.liste_rdv()) == 1
    r = ag.tour("Sami Trabelsi 55 14 36 27")                                # bon téléphone, mauvais nom
    assert r.action == "transfert_humain" and r.motif == "rdv_introuvable"
    assert len(ag.agenda.liste_rdv()) == 1                                  # rien n'a été annulé


def test_deplacement_est_confie_a_un_conseiller():
    ag, _ = _agent_avec_rdv()
    r = ag.tour("Je dois déplacer mon rendez-vous de jeudi", "rdv_existant")
    assert r.action == "transfert_humain" and r.motif == "modification_rdv"
    assert len(ag.agenda.liste_rdv()) == 1


def test_ne_pas_annuler_n_annule_pas():
    ag, _ = _agent_avec_rdv()
    r = ag.tour("Mon rendez-vous, je ne veux pas l'annuler", "rdv_existant")
    assert r.action == "continuer" and "annuler votre rendez-vous ou le déplacer" in r.texte


def test_oui_mal_compris_a_l_annulation_ne_supprime_pas():
    ag, _ = _agent_avec_rdv()
    ag.tour("Annuler mon rendez-vous", "rdv_existant")
    ag.tour("Amal Balti 55 14 36 27")
    r = ag.tour("euh je ne sais pas")
    assert r.action == "continuer" and len(ag.agenda.liste_rdv()) == 1
    r = ag.tour("hmm peut-être")
    assert r.action == "transfert_humain" and len(ag.agenda.liste_rdv()) == 1


def test_deux_rendez_vous_on_propose_le_suivant_si_non():
    ag, _ = _agent_avec_rdv()
    ag.agenda.reserver(datetime(2026, 12, 15, 9, 0), 30,
                       {"nom": "Balti", "prenom": "Amal", "telephone": "55 14 36 27"}, "EX001", "Radiographie du poignet", "D")
    ag.tour("Annuler mon rendez-vous", "rdv_existant")
    r = ag.tour("Amal Balti 55 14 36 27")
    assert "jeudi 10" in r.texte
    r = ag.tour("Non")
    assert "aussi" in r.texte and "mardi 15" in r.texte
    r = ag.tour("Oui")
    assert r.action == "annule" and [x["debut"] for x in ag.agenda.liste_rdv()] == ["2026-12-10T10:00"]


def test_pipeline_rdv_existant_annulation_audio(tmp_path):
    from src.pipeline import Pipeline
    ag, _ = _agent_avec_rdv()
    stt = _STT()
    pipe = Pipeline(stt=stt, tts=_TTS(), agent=ag)
    wav, res = _audio(tmp_path), []
    for phrase in ["Bonjour, je voudrais annuler mon rendez-vous", "Amal Balti, 55 14 36 27", "Oui"]:
        stt.texte = phrase
        res.append(pipe.run_turn(wav, str(tmp_path / "o.wav")))
    assert res[0].branche == "rdv_existant" and res[0].action == "continuer_agent"
    assert res[-1].action == "rdv_annule" and ag.agenda.liste_rdv() == []
    assert not pipe.agent.en_cours


def test_pipeline_oui_a_l_annulation_mal_entendu_fait_repeter(tmp_path):
    from src.pipeline import Pipeline
    ag, _ = _agent_avec_rdv()
    stt = _STT()
    pipe = Pipeline(stt=stt, tts=_TTS(), agent=ag)
    wav = _audio(tmp_path)
    for phrase in ["Bonjour, je voudrais annuler mon rendez-vous", "Amal Balti, 55 14 36 27"]:
        stt.texte = phrase
        pipe.run_turn(wav, str(tmp_path / "o.wav"))
    stt.texte, stt.conf = "Oui", 0.5
    r = pipe.run_turn(wav, str(tmp_path / "o.wav"))
    assert r.action == "repeter" and len(ag.agenda.liste_rdv()) == 1        # jamais d'annulation sur un « oui » douteux


def test_pipeline_non_seul_a_la_question_de_securite_est_transmis_a_l_agent(tmp_path):
    """Le routeur classe « non » seul en « audio inexploitable » : pendant un dialogue, c'est une vraie réponse."""
    from src.pipeline import Pipeline
    stt = _STT()
    pipe = Pipeline(stt=stt, tts=_TTS(), agent=nouvel_agent())
    wav = _audio(tmp_path)
    for phrase in NORMAL[:2]:
        stt.texte = phrase
        pipe.run_turn(wav, str(tmp_path / "o.wav"))
    stt.texte = "Non"
    r = pipe.run_turn(wav, str(tmp_path / "o.wav"))
    assert r.action == "continuer_agent" and r.agent["etape"] == "jour"


def test_pipeline_vraie_confiance_basse_fait_toujours_repeter(tmp_path):
    from src.pipeline import Pipeline
    stt = _STT()
    pipe = Pipeline(stt=stt, tts=_TTS(), agent=nouvel_agent())
    wav = _audio(tmp_path)
    for phrase in NORMAL[:2]:
        stt.texte = phrase
        pipe.run_turn(wav, str(tmp_path / "o.wav"))
    stt.texte, stt.conf = "Non", 0.2
    assert pipe.run_turn(wav, str(tmp_path / "o.wav")).action == "repeter"


# --- non-régression : la réponse à la question de sécurité contient un mot « médical » ---
def test_pipeline_reponse_non_avec_mot_medical_ne_transfere_pas(tmp_path):
    from src.pipeline import Pipeline
    for reponse in ("Non, aucune grossesse.", "Non, je n'ai pas de pacemaker."):
        stt = _STT()
        pipe = Pipeline(stt=stt, tts=_TTS(), agent=nouvel_agent())
        wav = _audio(tmp_path)
        for phrase in NORMAL[:2]:
            stt.texte = phrase
            pipe.run_turn(wav, str(tmp_path / "o.wav"))
        assert pipe.agent.fiche.attente == "securite"
        stt.texte = reponse
        r = pipe.run_turn(wav, str(tmp_path / "o.wav"))
        assert r.action == "continuer_agent", (reponse, r.action)


def test_pipeline_oui_pacemaker_transfere_et_vraie_question_medicale_aussi(tmp_path):
    from src.pipeline import Pipeline
    for reponse in ("Oui, j'ai un pacemaker.", "Est-ce que l'examen est dangereux pour mon cas ?"):
        stt = _STT()
        pipe = Pipeline(stt=stt, tts=_TTS(), agent=nouvel_agent())
        wav = _audio(tmp_path)
        for phrase in NORMAL[:2]:
            stt.texte = phrase
            pipe.run_turn(wav, str(tmp_path / "o.wav"))
        stt.texte = reponse
        r = pipe.run_turn(wav, str(tmp_path / "o.wav"))
        assert r.action == "transfert_humain" and not pipe.agent.en_cours, (reponse, r.action)


# --- annulation validée par un humain (sécurité) : le bot identifie, le conseiller décide ---
def test_annulation_par_humain_ne_supprime_rien_et_transfere():
    ag, rid = _agent_avec_rdv(annulation_par_humain=True)
    ag.tour("Bonjour, je voudrais annuler mon rendez-vous", "rdv_existant")
    ag.tour("Amal Balti, 55 14 36 27")
    r = ag.tour("Oui")
    assert r.action == "transfert_humain" and r.motif == "annulation_a_valider"
    assert "demande d'annulation" in r.texte and "jeudi 10 à 10 h 00" in r.texte
    assert len(ag.agenda.liste_rdv()) == 1                                    # rien n'est annulé par le bot
    assert ag.demande_annulation["id"] == rid and not ag.en_cours


def test_annulation_par_humain_refus_garde_le_rendez_vous_sans_transfert():
    ag, _ = _agent_avec_rdv(annulation_par_humain=True)
    ag.tour("Annuler mon rendez-vous", "rdv_existant")
    ag.tour("Amal Balti, 55 14 36 27")
    r = ag.tour("Non")
    assert r.action == "termine" and ag.demande_annulation is None and len(ag.agenda.liste_rdv()) == 1


def test_pipeline_annulation_par_humain_audio(tmp_path):
    from src.pipeline import Pipeline
    ag, _ = _agent_avec_rdv(annulation_par_humain=True)
    stt = _STT()
    pipe = Pipeline(stt=stt, tts=_TTS(), agent=ag)
    wav, res = _audio(tmp_path), []
    for phrase in ["Bonjour, je voudrais annuler mon rendez-vous", "Amal Balti, 55 14 36 27", "Oui"]:
        stt.texte = phrase
        res.append(pipe.run_turn(wav, str(tmp_path / "o.wav")))
    assert res[-1].action == "transfert_humain" and len(ag.agenda.liste_rdv()) == 1

# --- WP5 : deux niveaux (signal faible compté, frustration nette immédiate) et veto des demandes de répétition ---
def _detecteur_deux_niveaux():
    import numpy as np
    from src.nlu.frustration import DetecteurFrustration

    class Enc:                                                     # « machine » -> 1.0 (fort) ; « lent » -> 0.5 (faible)
        def encode(self, textes, **kw):
            return np.array([[1.0 if "machine" in t.lower() else 0.5 if "lent" in t.lower() else 0.0, 0.0]
                             for t in textes], dtype=np.float32)

    etat = {"net.0.weight": [[4.0, 0.0]], "net.0.bias": [0.0], "net.3.weight": [[1.0]], "net.3.bias": [-2.0]}
    return DetecteurFrustration(Enc(), [etat], seuil=0.3, seuil_transfert=0.8, seuil_alerte=0.3)


def test_detecteur_niveaux():
    det = _detecteur_deux_niveaux()
    assert det.niveau("quelle machine") == 2 and det.niveau("c'est lent") == 1 and det.niveau("bonjour") == 0


def test_signal_faible_transfere_au_deuxieme_seulement():
    ag = nouvel_agent(detecteur_frustration=_detecteur_deux_niveaux())
    r = ag.tour("Bonjour, je voudrais une IRM du genou, c'est un peu lent")
    assert r.action == "continuer"
    r = ag.tour("C'est vraiment lent")
    assert r.action == "transfert_humain" and r.motif == "frustration"


def test_frustration_nette_transfere_tout_de_suite():
    ag = nouvel_agent(detecteur_frustration=_detecteur_deux_niveaux())
    assert ag.tour("Cette machine ne comprend rien").motif == "frustration"


def test_demande_polie_de_repetition_n_est_pas_une_frustration():
    import numpy as np
    from src.nlu.frustration import DetecteurFrustration

    class Enc:                                                     # le modèle se trompe : tout lui semble frustré
        def encode(self, textes, **kw):
            return np.ones((len(textes), 2), dtype=np.float32)

    etat = {"net.0.weight": [[4.0, 0.0]], "net.0.bias": [0.0], "net.3.weight": [[1.0]], "net.3.bias": [-2.0]}
    det = DetecteurFrustration(Enc(), [etat], seuil=0.3)
    assert det("Vous ne comprenez rien, c'est nul")                                             # sans veto : déclenché
    assert not det("Pouvez-vous répéter, je n'ai pas bien entendu ?")                           # veto
    assert not det("Je n'ai pas compris la question, pouvez-vous la reformuler ?")
    assert det("Je n'ai pas compris, vous êtes nul !")  
    
# --- WP5 dans le pipeline : frustration nette hors dialogue -> transfert ; un appel calme n'est pas touché ---
def test_pipeline_frustration_hors_dialogue_transfere(tmp_path):
    from src.pipeline import Pipeline
    stt = _STT()
    pipe = Pipeline(stt=stt, tts=_TTS(), agent=nouvel_agent(), detecteur_frustration=_detecteur_deux_niveaux())
    stt.texte = "Cette machine ne comprend rien à ce que je dis"
    r = pipe.run_turn(_audio(tmp_path), str(tmp_path / "o.wav"))
    assert r.action == "transfert_humain" and r.motif == "frustration"


def test_pipeline_avec_detecteur_ne_touche_pas_un_appel_calme(tmp_path):
    from src.pipeline import Pipeline
    stt = _STT()
    pipe = Pipeline(stt=stt, tts=_TTS(), agent=nouvel_agent(), detecteur_frustration=_detecteur_deux_niveaux())
    wav, res = _audio(tmp_path), []
    for phrase in NORMAL:
        stt.texte = phrase
        res.append(pipe.run_turn(wav, str(tmp_path / "o.wav")))
    assert res[-1].action == "rdv_confirme"                                        # mot de colère : pas de veto

# --- WP5 : le détecteur ne doit pas casser un appel normal (défaut constaté : « Non, je n'ai rien de tout ça » transféré) ---
def _detecteur_toujours_frustre():
    import numpy as np
    from src.nlu.frustration import DetecteurFrustration

    class Enc:                                                     # pire cas : tout est jugé frustré
        def encode(self, textes, **kw):
            return np.ones((len(textes), 2), dtype=np.float32)

    etat = {"net.0.weight": [[4.0, 0.0]], "net.0.bias": [0.0], "net.3.weight": [[1.0]], "net.3.bias": [-2.0]}
    return DetecteurFrustration(Enc(), [etat], seuil=0.3, seuil_transfert=0.6, seuil_alerte=0.3)


def test_reponses_courtes_aux_questions_ne_sont_pas_jugees_frustrees():
    ag = nouvel_agent(detecteur_frustration=_detecteur_toujours_frustre())
    rep = dialogue(ag, NORMAL)
    assert rep[-1].action == "fin" and all(r.action != "transfert_humain" for r in rep)


def test_je_n_ai_rien_de_tout_ca_n_est_pas_de_la_colere():
    ag = nouvel_agent(detecteur_frustration=_detecteur_toujours_frustre())
    dialogue(ag, NORMAL[:2])
    r = ag.tour("Non, je n'ai rien de tout ça.")
    assert r.action == "continuer" and r.etape == "jour"


def test_longue_plainte_avec_un_examen_reste_jugee():
    ag = nouvel_agent(detecteur_frustration=_detecteur_toujours_frustre())
    r = ag.tour("Je vous ai déjà dit plusieurs fois que c'est pour une IRM du genou et vous me reposez toujours la même chose")
    assert r.action == "transfert_humain" and r.motif == "frustration"


def test_mot_de_colere_dans_une_reponse_courte_transfere():
    ag = nouvel_agent(detecteur_frustration=_detecteur_toujours_frustre())
    dialogue(ag, NORMAL[:2])
    assert ag.tour("Non, vous ne comprenez rien !").motif == "frustration"