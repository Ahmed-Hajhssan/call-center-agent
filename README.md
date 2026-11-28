# Call Center Agent — Imagerie médicale

Mini Projet Data Science (projet 3) : agent conversationnel **audio → audio** pour la prise de rendez-vous
dans un centre d'imagerie médicale. **Toutes les données sont simulées** (aucune donnée patient réelle).

## Avancement

| Étape | Contenu | État |
|---|---|---|
| Environnement | Python + `.venv`, GPU local (CUDA 12), dépôt Git | fait |
| Pipeline minimal | audio → qualité (SNR) → STT → réponse fixe → TTS, latence mesurée | fait |
| **WP3** | Qualification 4 branches, filtrage par règles, RAG sur la FAQ, transfert humain | **fait** |
| **WP4** | Bot niveau 1 : identification de l'examen (gazetteer + recherche floue, LLM local de secours, faisabilité) | **fait** |
| WP5 | Détecteur de frustration | à faire |
| WP6 | Agent LLM (1 appel par tour) + agenda SQLite | à faire |
| WP7 | Escalade, journaux anonymisés, démo Gradio | à faire |

## Principe

```
audio patient → qualité (SNR) → STT (Whisper large-v3-turbo) → ROUTAGE WP3 → réponse → TTS (Piper) → audio
                                                                   │
              règles + RapidFuzz (sans LLM) ──► nouveau_rdv     → BOT NIVEAU 1 (WP4) → suite : WP6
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

## Bot niveau 1 (WP4)

Quand le routeur décide `nouveau_rdv`, le bot identifie l'examen parmi les 175 du catalogue :

```
phrase → normalisation → correction des fautes (RapidFuzz, vocabulaire du catalogue uniquement)
       → filtre A (modalité) → filtre B (examen) : gazetteer, score IDF pondéré
       → score de confiance, déclassé si la paire d'examens est confondable (confusions.csv)
       → 4 zones : ACCEPTE | AMBIGU (question fermée) | FAIBLE (on redemande) | LLM (secours)
       → faisabilité (catalogue seul) : latéralité, questions de sécurité, préparation, ordonnance
```

- **Gazetteer et recherche floue** : tout le travail courant, sans LLM (0,2 ms par phrase).
  Un lexique de mots français valides (`data/lexique_fr.txt`) empêche de « corriger » un mot juste
  (« matin » n'est jamais transformé en « main »).
- **LLM de secours** : uniquement dans la zone intermédiaire, avec les candidats du gazetteer
  (jamais tout le catalogue), via un modèle **local Ollama** (`qwen2.5:3b-instruct`). Sortie JSON contrainte
  à la liste des candidats (ou `null`), température 0, cache disque, compteurs d'appels et de jetons.
  Si Ollama est éteint ou trop lent (délai 6 s), le bot retombe sur une question de clarification.
- **Jamais de jugement médical** : le bot ne décide que de *quel examen* ; les réponses de sécurité positives
  vont à un humain (WP6/WP7).
- **Sortie** (`BotResult.to_dict()`) : `statut` (identifie | clarifier), `examen_id`, `lateralite`, `question`,
  `confiance`, `source` (gazetteer | llm), `zone`, `llm_appele`, `flags` (injection / variante non précisée)
  et `faisabilite` (questions de sécurité, préparation, durée, ordonnance).

### Résultats WP4 (gazetteer seul, 0 appel LLM)

Seuils réglés sur `train` uniquement, validés sur `dev`, `test` lu une seule fois.
Cible du cahier des charges : top-1 ≥ 85 %.

| Split | Phrases | Examen correct | Mauvais accepts | Demandes en trop | Mauvaise question |
|---|---|---|---|---|---|
| train | 195 | 95,9 % | 0 | 8 | 0 |
| dev | 48 | 95,8 % | 0 | 1 | 1 |
| test | 58 | 91,4 % | 3 | 2 | 0 |

(les phrases de frustration sont exclues : WP5.)

### Gazetteer seul contre gazetteer + LLM (bruit STT simulé à 30 %, 301 phrases, 3 graines)

| Graine | Seul : bons | + LLM : bons | Mauvais accepts | Demandes en trop | Appels LLM |
|---|---|---|---|---|---|
| 0 | 229 (76,1 %) | 231 (76,7 %) | 4 → 5 | 61 → 58 | 6 |
| 1 | 220 (73,1 %) | 221 (73,4 %) | 3 → 4 | 72 → 70 | 7 |
| 2 | 219 (72,8 %) | 223 (74,1 %) | 7 → 8 | 65 → 60 | 9 |
| **Moyenne** | **222,7 (74,0 %)** | **225,0 (74,8 %)** | **4,7 → 5,7** | **66,0 → 62,7** | **7,3 (2,4 %)** |

Le LLM n'est sollicité que sur 2 à 3 % des phrases (~0,6 s et ~330 jetons par appel) pour un gain modeste
(+0,8 point) et un mauvais accept de plus par graine : c'est un filet de sécurité, pas le moteur.
Latence audio → audio mesurée avec le bot : ~2 s à chaud (le 1er tour paie les chargements).

## Structure du projet

```
data/    faq.csv, faq_mots_cles.csv, faq_paraphrases.csv, faq_hors_perimetre.csv,
         phrases_patient.csv, catalogue.csv, modalites.csv, confusions.csv, frustration.csv,
         lexique_fr.txt (généré)
src/
  pipeline.py            orchestration d'un tour + journal logs/turns.csv
  audio/                 quality.py (SNR), stt.py (Whisper), tts.py (Piper)
  nlu/                   qualification.py (règles), faq_rag.py (RAG), router.py (décision)
  bot/                   gazetteer.py (recherche floue + score), confiance.py (zones, confusions),
                         llm_fallback.py (Ollama), bot_niveau1.py (bot + faisabilité),
                         build_lexique.py (lexique de mots français)
eval/    eval_qualification.py, eval_faq.py, eval_route.py, eval_bot.py, phrases_test.csv
tests/   test_router.py, test_pipeline_routing.py, test_bot.py
diagnostic_ollama.py     vérifie qu'Ollama répond (modèles installés, erreur exacte, durée)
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

LLM de secours local (WP4) :

```bash
ollama pull qwen2.5:3b-instruct
python -m src.bot.build_lexique     # génère data/lexique_fr.txt
python diagnostic_ollama.py         # vérifie que le modèle répond
```

Sur une carte de 4 Go, Whisper et le LLM se partagent la VRAM : le premier appel au LLM charge le modèle
(plusieurs secondes). En cas de dépassement, lancer Ollama sur CPU ou prendre un modèle plus petit.

## Utilisation

```bash
python -m src.pipeline --audio data/audios/appel_01.wav            # un tour audio -> audio
python -m src.pipeline --audio data/audios/appel_01.wav --repeat 5 # latence à chaud
python -m src.audio.quality data/audios/appel_01.wav               # SNR seul
python -m src.nlu.faq_rag                                          # démo du RAG
python -m src.nlu.router                                           # démo du routage (texte)
python -m src.bot.bot_niveau1                                      # démo du bot (texte)
```

La réponse vocale est écrite dans `outputs/reponse.wav`. Cible : **< 5 s par tour**.
Mesure sur un enregistrement propre de 6,2 s : qualité 0,67 s, STT 2,09 s, routage 0,00 s, TTS 0,39 s,
**total 3,15 s**.

## Évaluation WP3

```bash
python -m pytest -q tests                                        # tests, sans GPU ni Ollama
python eval/eval_faq.py                                          # RAG : bonne entrée FAQ par split
python eval/eval_route.py                                        # routage final et escalades manquées
python eval/eval_route.py --fichier eval/phrases_test.csv --details   # décision phrase par phrase
```

## Évaluation WP4

```bash
python -m src.bot.build_lexique                                  # lexique de mots français (train + dev)
python eval/eval_bot.py --split dev                              # gazetteer seul (train | dev | test | all)
python eval/eval_bot.py --split dev --details                    # chaque erreur : phrase, attendu, obtenu
python eval/eval_bot.py --split all --bruit 0.30 --graine 0      # avec du bruit STT simulé
python eval/eval_bot.py --split all --bruit 0.30 --graine 0 --llm ollama   # + LLM de secours
```

- `--bruit p` abîme chaque mot de 4 lettres ou plus avec la probabilité `p` ; `--graine` fixe le tirage
  (même graine = mêmes phrases abîmées, ce qui rend les comparaisons valides).
- Supprimer `logs/llm_cache.json` entre deux comparaisons de modèles, sinon les latences mesurées sont celles du cache.
- Ne lancer `--split test` qu'une fois, avec les seuils figés.
