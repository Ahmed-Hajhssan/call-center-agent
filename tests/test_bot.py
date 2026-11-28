"""Tests WP4 (bot niveau 1) : hors ligne, sans GPU, sans Ollama (client factice)."""
import json

import pytest

from src.bot.bot_niveau1 import BotNiveau1, avec_article
from src.bot.confiance import Confusions, Seuils
from src.bot.gazetteer import Gazetteer
from src.bot.llm_fallback import OllamaFallback


@pytest.fixture(scope="module")
def gaz():
    return Gazetteer()


@pytest.fixture(scope="module")
def conf():
    return Confusions()


def bot_sans_llm(gaz, conf):
    return BotNiveau1(gaz, conf, None, Seuils())


# ---------------------------------------------------------------- gazetteer / décision
@pytest.mark.parametrize("phrase,attendu", [
    ("je voudrais une irm du genou droit", "lateralite_ok"),
    ("bonjour une radio du poignet gauche", "lateralite_ok"),
])
def test_examen_identifie_avec_lateralite(gaz, conf, phrase, attendu):
    r = bot_sans_llm(gaz, conf).identifier(phrase)
    assert r.statut == "identifie" and r.examen_id and r.lateralite in ("D", "G")


def test_lateralite_manquante_pose_une_question(gaz, conf):
    r = bot_sans_llm(gaz, conf).identifier("une irm du genou")
    assert r.statut == "clarifier" and r.precision == "lateralite"
    assert "côté" in r.question


def test_texte_incomprehensible_ne_devine_pas(gaz, conf):
    r = bot_sans_llm(gaz, conf).identifier("bonjour je voudrais un rendez vous")
    assert r.statut == "clarifier" and r.examen_id is None


def test_typo_corrigee_dans_le_vocabulaire_du_catalogue(gaz, conf):
    r = bot_sans_llm(gaz, conf).identifier("une irm du genoux droit")
    assert r.statut == "identifie"


def test_mot_valide_non_corrige(gaz):
    # « matin » est un mot français valide : il ne doit pas devenir « main »
    assert "main" not in gaz.analyser("demain matin").propre.split()


def test_contexte_repond_a_la_question_de_lateralite(gaz, conf):
    bot = bot_sans_llm(gaz, conf)
    r1 = bot.identifier("une irm du genou")
    r2 = bot.identifier("le gauche", r1.contexte())
    assert r2.statut == "identifie" and r2.lateralite == "G"


def test_question_fermee_avec_articles():
    assert avec_article("Radiographie du poignet") == "une radiographie du poignet"
    assert avec_article("Scanner thoracique") == "un scanner thoracique"
    assert avec_article("IRM du genou") == "une IRM du genou"


# ---------------------------------------------------------------- LLM de secours (client factice)
class FauxClient:
    def __init__(self, reponse=None, exc=None):
        self.reponse, self.exc, self.appels = reponse, exc, 0

    def chat(self, **kw):
        self.appels += 1
        if self.exc:
            raise self.exc
        return {"message": {"content": json.dumps(self.reponse)}, "prompt_eval_count": 120, "eval_count": 8}


CANDS = [("EX001", "IRM du genou"), ("EX002", "Scanner du genou")]


def test_llm_choix_valide_compteurs_et_cache(tmp_path):
    cli = FauxClient({"examen_id": "EX001"})
    llm = OllamaFallback(client=cli, cache_path=str(tmp_path / "c.json"))
    assert llm.choisir("irm genou", CANDS).examen_id == "EX001"
    c = llm.choisir("irm genou", CANDS)
    assert c.examen_id == "EX001" and c.depuis_cache and cli.appels == 1
    assert llm.compteurs.appels == 1 and llm.compteurs.cache == 1
    assert llm.compteurs.jetons_entree == 120 and llm.compteurs.jetons_sortie == 8
    # le cache survit au redémarrage
    assert OllamaFallback(client=FauxClient({"examen_id": None}),
                          cache_path=str(tmp_path / "c.json")).choisir("irm genou", CANDS).examen_id == "EX001"


def test_llm_id_hors_liste_rejete(tmp_path):
    llm = OllamaFallback(client=FauxClient({"examen_id": "EX999"}), cache_path=None)
    assert llm.choisir("x", CANDS).examen_id is None


def test_llm_panne_ne_plante_pas(tmp_path):
    llm = OllamaFallback(client=FauxClient(exc=ConnectionError("ollama éteint")), cache_path=None)
    r = llm.choisir("x", CANDS)
    assert r.examen_id is None and r.erreur and llm.compteurs.erreurs == 1


def test_bot_zone_llm_utilise_le_choix_puis_secours_en_cas_de_panne(gaz, conf):
    # phrase bruitée qui tombe en zone LLM avec les seuils par défaut
    phrase = "je voudrais une irn du genu"
    sans = bot_sans_llm(gaz, conf).identifier(phrase)
    if sans.zone != "llm":
        pytest.skip("la phrase ne tombe pas en zone LLM avec ces données")
    ids = [c["id"] for c in sans.candidats]
    ok = BotNiveau1(gaz, conf, OllamaFallback(client=FauxClient({"examen_id": ids[0]}), cache_path=None), Seuils())
    assert ok.identifier(phrase).llm_appele
    panne = BotNiveau1(gaz, conf, OllamaFallback(client=FauxClient(exc=TimeoutError()), cache_path=None), Seuils())
    assert panne.identifier(phrase).statut == "clarifier"


def test_faisabilite_issue_du_catalogue(gaz, conf):
    r = bot_sans_llm(gaz, conf).identifier("une irm du genou droit")
    f = r.to_dict()["faisabilite"]
    assert f["examen_complet"] and "irm" in f["questions_securite"] and f["prescription_requise"]
    assert f["duree_min"] > 0 and "ordonnance" in f["a_verifier"]