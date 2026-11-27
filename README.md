# Call Center Agent — Imagerie médicale

Mini Projet Data Science (projet 3) : agent conversationnel **audio → audio** pour la prise de rendez-vous
dans un centre d'imagerie médicale. **Toutes les données sont simulées** (aucune donnée patient réelle).

## Avancement

| Étape | Contenu | État |
|---|---|---|
| Environnement | Python + `.venv`, GPU local (CUDA 12), dépôt Git | fait |
| Pipeline minimal | audio → qualité (SNR) → STT → réponse fixe → TTS, latence mesurée | fait |
| **WP3** | Qualification 4 branches, filtrage par règles, RAG sur la FAQ, transfert humain | **fait** |
| WP4 | Bot niveau 1 : reconnaissance de l'examen (catalogue, fautes du STT) | à faire |
| WP5 | Détecteur de frustration | à faire |
| WP6 | Agent LLM (1 appel par tour) + agenda SQLite | à faire |
| WP7 | Escalade, journaux anonymisés, démo Gradio | à faire |

## Principe

```
audio patient → qualité (SNR) → STT (Whisper large-v3-turbo) → ROUTAGE WP3 → réponse → TTS (Piper) → audio
                                                                   │
              règles + RapidFuzz (sans LLM) ──► nouveau_rdv     → suite : WP4
                                                rdv_existant    → suite : WP6
                                                info_generale   → RAG FAQ (TF-IDF) → réponse lue dans la FAQ
                                                autre_humain    → transfert humain (motif journalisé)
```

Règles de sécurité :
- Le système ne juge **jamais** un contenu médical : urgence, question médicale, demande d'un humain,
  sujet administratif, examen hors catalogue ou service hors périmètre → transfert humain.
- Le RAG ne génère rien : il lit la réponse dans `data/faq.csv`. Sans entrée assez proche, il transfère.
- Une entrée marquée `transfert_si_doute` (préparation à l'examen) exige un score élevé, sinon transfert.
- Preuve positive : un nom d'examen seul ne suffit pas à conclure à un nouveau rendez-vous ;
  en cas de doute le bot pose **une seule** question fermée, puis transfère.

## Structure du projet

```
data/    faq.csv, faq_mots_cles.csv, faq_paraphrases.csv, faq_hors_perimetre.csv,
         phrases_patient.csv, catalogue.csv, modalites.csv, confusions.csv, frustration.csv
src/
  pipeline.py            orchestration d'un tour + journal logs/turns.csv
  audio/                 quality.py (SNR), stt.py (Whisper), tts.py (Piper)
  nlu/                   qualification.py (règles), faq_rag.py (RAG), router.py (décision)
eval/    eval_qualification.py, eval_faq.py, eval_route.py, phrases_test.csv
tests/   test_router.py, test_pipeline_routing.py
models/  voix Piper (hors Git)      logs/  outputs/  (générés, hors Git)
```

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate           # Windows  (Linux/macOS : source .venv/bin/activate)
pip install -r requirements.txt
```

GPU NVIDIA avec CUDA 12 + cuDNN 9 recommandé (sinon le STT passe sur CPU, plus lent).

Voix Piper française :

```bash
python -m piper.download_voices fr_FR-siwis-medium --data-dir models/piper
```

## Utilisation

```bash
python -m src.pipeline --audio data/audios/appel_01.wav            # un tour audio -> audio
python -m src.pipeline --audio data/audios/appel_01.wav --repeat 5 # latence à chaud
python -m src.audio.quality data/audios/appel_01.wav               # SNR seul
python -m src.nlu.faq_rag                                          # démo du RAG
python -m src.nlu.router                                           # démo du routage (texte)
```

La réponse vocale est écrite dans `outputs/reponse.wav`. Cible : **< 5 s par tour**.
Mesure sur un enregistrement propre de 6,2 s : qualité 0,67 s, STT 2,09 s, routage 0,00 s, TTS 0,39 s,
**total 3,15 s**.

## Évaluation WP3

```bash
python -m pytest -q tests                                        # 21 tests, sans GPU
python eval/eval_faq.py                                          # RAG : bonne entrée FAQ par split
python eval/eval_route.py                                        # routage final et escalades manquées
python eval/eval_route.py --fichier eval/phrases_test.csv --details   # décision phrase par phrase
```

