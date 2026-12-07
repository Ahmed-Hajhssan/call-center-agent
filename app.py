"""Démo Gradio du centre d'appel (WP7) : appel vocal, agenda (tableau de bord) et validation par le conseiller.

    python app.py            puis ouvrir http://127.0.0.1:7860

Toutes les données sont simulées (aucun patient réel).
"""
from __future__ import annotations

import gradio as gr

from src.service.session import (ANNULATION_DEMANDEE, ANNULE, CONFIRME, DOSSIER_AUDIO, SEUIL_LATENCE_S, Appel, Moteur,
                                 ResultatTour)

ETATS = {"transfert_humain": "🔴 Transfert vers un conseiller", "rdv_confirme": "🟢 Rendez-vous confirmé",
         "rdv_annule": "🟢 Rendez-vous annulé", "fin_appel": "⚪ Appel terminé",
         "repeter": "🟡 Audio douteux : merci de répéter", "confirmer": "🟡 Audio douteux : à confirmer"}
COL_SUIVI = ["N°", "Patient", "Téléphone", "Examen", "Côté", "Date et heure", "Statut", "Mis à jour"]
COL_DEMANDES = ["N°", "Patient", "Téléphone", "Examen", "Côté", "Date et heure", "Demandé à"]
COL_COMPLET = ["N°", "Patient", "Téléphone", "Examen", "Côté", "Date et heure", "Statut", "Mis à jour"]
EXEMPLES = ["Bonjour, je voudrais prendre rendez-vous pour une IRM du genou.",
            "Bonjour, je veux une radio du poignet.",
            "Bonjour, je voudrais annuler mon rendez-vous.",
            "Quels sont vos horaires d'ouverture ?",
            "Je veux parler à un conseiller."]


def statut(res: ResultatTour | None) -> str:
    if res is None:
        return "En attente du premier message."
    t = res.timings
    etat = ETATS.get(res.action, f"🟡 Appel en cours (étape : {res.etape})")
    if res.action == "transfert_humain":
        etat += f", motif : {res.motif}"
    verdict = "OK" if not res.trop_lent else "TROP LENT"
    return (f"**{etat}**  \nLatence : **{t['total_s']:.1f} s** ({verdict}, cible < {SEUIL_LATENCE_S:.0f} s) · "
            f"STT {t['stt_s']:.1f} s · agent {t['route_s']:.1f} s · TTS {t['tts_s']:.1f} s · confiance STT {res.confiance:.2f}")


def kpis(s: dict) -> str:
    cartes = [("Rendez-vous confirmés", s[CONFIRME], "#16a34a"), ("Annulations à valider", s[ANNULATION_DEMANDEE], "#ea580c"),
              ("Rendez-vous annulés", s[ANNULE], "#6b7280"), ("Créneaux libres", s["libres"], "#2563eb")]
    corps = "".join(f"<div style='flex:1;min-width:150px;padding:14px 16px;border-radius:12px;border:1px solid {c}66;"
                    f"background:{c}1f'><div style='font-size:30px;font-weight:700;color:{c}'>{n}</div>"
                    f"<div style='opacity:.85'>{nom}</div></div>" for nom, n, c in cartes)
    return f"<div style='display:flex;gap:12px;flex-wrap:wrap'>{corps}</div>"


def construire(moteur: Moteur) -> gr.Blocks:
    def vues():
        """Tout ce qui dépend de l'agenda : cartes, tableau des rendez-vous, créneaux libres, annulations à valider."""
        return kpis(moteur.stats()), moteur.lignes_suivi(), moteur.creneaux_libres(), moteur.lignes_demandes()

    def traiter(audio, texte, appel):
        texte = (texte or "").strip()
        if audio is None and not texte:
            gr.Warning("Enregistrez un message ou tapez une phrase.")
            return [gr.skip()] * 13
        appel = appel or Appel(moteur)
        try:
            res = appel.tour(audio) if audio is not None else appel.tour_texte(texte)
        except Exception as e:
            raise gr.Error(f"Erreur pendant le tour : {type(e).__name__}: {e}")
        t = res.timings
        print(f"[tour {res.numero}] total {t['total_s']:.2f}s | qualité {t['quality_s']:.2f} | STT {t['stt_s']:.2f} | "
              f"agent {t['route_s']:.2f} | TTS {t['tts_s']:.2f} | action={res.action} étape={res.etape}")
        if res.action == "rdv_confirme" and res.rdv_id:                  # ordonnance remise au patient à la confirmation
            ordo = gr.update(value=moteur.ordonnance_html(res.rdv_id), visible=True)
            fichier = gr.update(value=moteur.ordonnance_fichier(res.rdv_id), visible=True)
        else:
            ordo, fichier = gr.update(value="", visible=False), gr.update(value=None, visible=False)
        return (appel, res.transcrit or "(rien compris)", res.reponse, res.audio, statut(res), None, "", ordo, fichier,
                *vues())

    def nouvel_appel():
        return (None, "", "", None, statut(None), None, "", gr.update(value="", visible=False),
                gr.update(value=None, visible=False), *vues())

    def vues_conseiller():
        return (*vues(), moteur.lignes_complet())

    def decider(n, valider):
        gr.Info(moteur.decider_annulation(int(n or 0), valider))
        return (*vues_conseiller(), "")                                   # la fiche affichée est vidée

    def choisir(evt: gr.SelectData):
        """Clic sur une ligne de la liste : remplit le numéro et affiche la fiche complète du patient."""
        lignes = moteur.lignes_demandes()
        if evt.index[0] >= len(lignes):
            return None, ""
        rdv_id = lignes[evt.index[0]][0]
        return rdv_id, moteur.fiche_patient(rdv_id)

    def afficher_fiche(n):
        return moteur.fiche_patient(int(n)) if n else ""

    def semer():
        gr.Info(f"Rendez-vous de test créé pour Amal Balti le {moteur.creer_rdv_test()}.")
        return vues()

    def vider():
        moteur.reinitialiser_agenda()
        gr.Info("Agenda vidé : tous les créneaux sont libres.")
        return vues()

    with gr.Blocks(title="Centre d'imagerie : agent d'appel") as demo:
        gr.Markdown("# Centre d'imagerie : agent d'appel\n"
                    "Données entièrement **simulées**. L'agent ne juge jamais un contenu médical : il transfère à un conseiller.")
        appel_state = gr.State(None)

        # ------------------------------------------------------------------ page 1 : appel
        with gr.Tab("Appel"):
            etat_md = gr.Markdown(statut(None))
            audio_in = gr.Audio(sources=["microphone", "upload"], type="filepath", format="wav", label="Votre message")
            texte = gr.Textbox(label="Ou tapez la phrase du patient (voix simulée)",
                               placeholder="Bonjour, je voudrais prendre rendez-vous pour une IRM du genou.")
            gr.Examples(EXEMPLES, inputs=texte, label="Exemples de phrases")
            with gr.Row():
                envoyer = gr.Button("Envoyer", variant="primary")
                nouveau = gr.Button("Nouvel appel")
            compris = gr.Textbox(label="Ce que le système a compris", interactive=False)
            reponse = gr.Textbox(label="Réponse de l'agent", interactive=False)
            audio_out = gr.Audio(label="Réponse vocale", autoplay=True, type="filepath", interactive=False)
            ordo_html = gr.HTML(visible=False)
            ordo_file = gr.File(label="Télécharger l'ordonnance (à imprimer en PDF depuis le navigateur)", visible=False)

        # ------------------------------------------------------------------ page 2 : agenda (tableau de bord)
        with gr.Tab("Agenda") as tab_agenda:
            kpi_html = gr.HTML(kpis(moteur.stats()))
            suivi_df = gr.Dataframe(headers=COL_SUIVI, value=moteur.lignes_suivi(), interactive=False, wrap=True,
                                    label="Rendez-vous (confirmés, en attente d'annulation, annulés)")
            with gr.Accordion("Créneaux libres et outils de démo", open=False):
                libres_df = gr.Dataframe(headers=["Jour", "Créneaux libres"], value=moteur.creneaux_libres(),
                                         interactive=False, label="Créneaux libres par jour")
                with gr.Row():
                    b_semer = gr.Button("Créer un rendez-vous de test (pour l'annulation)")
                    b_vider = gr.Button("Vider l'agenda", variant="stop")

        # ------------------------------------------------------------------ page 3 : conseiller (humain)
        with gr.Tab("Conseiller") as tab_conseiller:
            gr.Markdown("Le bot identifie le patient et le rendez-vous, mais **l'annulation est décidée ici par un humain**. "
                        "Cette page est la seule à afficher les informations complètes des patients. "
                        "Cliquez sur une ligne pour ouvrir la fiche du patient.")
            demandes_df = gr.Dataframe(headers=COL_DEMANDES, value=moteur.lignes_demandes(), interactive=False, wrap=True,
                                       label="Annulations à valider")
            fiche_html = gr.HTML()
            with gr.Row():
                num = gr.Number(label="N° du rendez-vous", precision=0)
                b_valider = gr.Button("Valider l'annulation", variant="primary")
                b_refuser = gr.Button("Refuser (conserver le rendez-vous)")
            with gr.Accordion("Tous les rendez-vous (informations complètes)", open=False):
                complet_df = gr.Dataframe(headers=COL_COMPLET, value=moteur.lignes_complet(), interactive=False, wrap=True)

        vues_out = [kpi_html, suivi_df, libres_df, demandes_df]
        sorties = [appel_state, compris, reponse, audio_out, etat_md, audio_in, texte, ordo_html, ordo_file, *vues_out]
        envoyer.click(traiter, [audio_in, texte, appel_state], sorties)
        texte.submit(traiter, [audio_in, texte, appel_state], sorties)
        nouveau.click(nouvel_appel, None, sorties)
        tab_agenda.select(vues, None, vues_out)                           # la page se met à jour quand on l'ouvre
        conseiller_out = [*vues_out, complet_df]
        tab_conseiller.select(vues_conseiller, None, conseiller_out)
        demandes_df.select(choisir, None, [num, fiche_html])
        num.submit(afficher_fiche, num, fiche_html)
        b_semer.click(semer, None, vues_out)
        b_vider.click(vider, None, vues_out)
        b_valider.click(lambda n: decider(n, True), num, [*conseiller_out, fiche_html])
        b_refuser.click(lambda n: decider(n, False), num, [*conseiller_out, fiche_html])
    return demo


if __name__ == "__main__":
    print("[démarrage] chargement des modèles (STT, TTS, LLM, bot, agenda)...")
    moteur = Moteur.obtenir()
    print(f"[prêt] STT : {moteur.stt.device} (chargé en {moteur.stt.load_time_s:.1f}s) | "
          f"LLM : {'prêt' if not moteur.erreur_llm else 'indisponible (' + str(moteur.erreur_llm) + ')'} | "
          f"frustration : {moteur.info_frustration}")
    DOSSIER_AUDIO.mkdir(parents=True, exist_ok=True)
    construire(moteur).queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1", allowed_paths=[str(DOSSIER_AUDIO.resolve())])