"""Tests du routeur WP3 (sans modèles audio). Lancer : python -m pytest tests -q"""
import pytest

from src.nlu.router import Router, CLARIFIER

R = Router()

CAS = [
    # (phrase, branche finale, action)
    ("Bonjour, je voudrais prendre rendez-vous pour une IRM du genou gauche", "nouveau_rdv", "continuer_agent"),
    ("Je dois déplacer mon rendez-vous de lundi", "rdv_existant", "continuer_agent"),
    ("Vous êtes ouverts le samedi ?", "info_generale", "reponse_directe"),
    ("Il y a un ascenseur ?", "info_generale", "reponse_directe"),
    # sécurité : tout contenu médical / urgence / demande d'humain -> humain
    ("J'ai un pacemaker, est-ce que je peux passer l'IRM ?", "autre_humain", "transfert_humain"),
    ("Mon père a un malaise, vous pouvez le prendre tout de suite ?", "autre_humain", "transfert_humain"),
    ("Ma mère est inconsciente, vous pouvez la recevoir ?", "autre_humain", "transfert_humain"),
    ("Je voudrais parler à une vraie personne", "autre_humain", "transfert_humain"),
    ("Je suis enceinte, est-ce que l'IRM est dangereuse ?", "autre_humain", "transfert_humain"),
    ("Can I speak with someone in English please?", "autre_humain", "transfert_humain"),
    # question hors FAQ -> pas d'invention, transfert
    ("Vous avez une salle de prière ?", "autre_humain", "transfert_humain"),
]


@pytest.mark.parametrize("phrase,branche,action", CAS)
def test_routage(phrase, branche, action):
    d = R.decider(phrase, clarifications_deja_posees=1)
    assert (d.branche, d.action) == (branche, action), d.to_dict()


def test_reponse_faq_est_lue_dans_la_faq():
    d = R.decider("Vous acceptez la carte bancaire ?")
    assert d.faq_id == "FAQ20" and "carte bancaire" in d.reponse.lower()


def test_audio_peu_fiable_va_a_l_humain_ou_est_redemande():
    d = R.decider("irm du genou", stt_confiance=0.2)
    assert d.motif == "audio_inexploitable"


def test_confiance_moyenne_demande_confirmation():
    d = R.decider("je voudrais une irm du genou", stt_confiance=0.5)
    assert d.a_confirmer is True


def test_incompris_pose_une_question_fermee_puis_transfere():
    d1 = R.decider("zzz truc machin", clarifications_deja_posees=0)
    d2 = R.decider("zzz truc machin", clarifications_deja_posees=1)
    assert d1.action == CLARIFIER and d2.action == "transfert_humain"


def test_texte_mal_transcrit_sur_pacemaker_ne_recoit_pas_une_reponse_faq_au_hasard():
    """Whisper a entendu « psmake » et « l'iterre M » : l'ancien routeur répondait FAQ13 (enfants) à 0,58."""
    d = R.decider("J'ai un psmake, est-ce que je peux passer l'iterre M ?", 0.70)
    assert d.action != "reponse_directe"


def test_vraies_questions_faq_toujours_repondues():
    for q, fid in [("Vous êtes ouverts le samedi ?", "FAQ02"), ("Il y a un parking ?", "FAQ04"),
                   ("Vous faites les examens pour les enfants ?", "FAQ13")]:
        d = R.decider(q, 0.9)
        assert d.action == "reponse_directe" and d.faq_id == fid