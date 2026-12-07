# Call Center Agent — Imagerie médicale

Mini Projet Data Science (projet 3) : agent conversationnel **audio → audio** pour la prise de rendez-vous
dans un centre d'imagerie médicale. **Toutes les données sont simulées** (aucune donnée patient réelle).

## Avancement

| Étape | Contenu | État |
|---|---|---|
| Environnement | Python + `.venv`, GPU local (CUDA 12), dépôt Git | fait |
| **WP1** | Données simulées : catalogue de 175 examens, 526 phrases de patients annotées, 60 audios synthétiques | **fait** |
| **WP2** | Parole : STT Whisper avec score de confiance et WER, qualité audio (SNR), TTS Piper, latence mesurée | **fait** |
| **WP3** | Qualification 4 branches, filtrage par règles, RAG sur la FAQ, transfert humain | **fait** |
| **WP4** | Bot niveau 1 : identification de l'examen (gazetteer + recherche floue, LLM local de secours, faisabilité) | **fait** |
| **WP5** | Détecteur de frustration : embeddings MiniLM figés + MLP, deux seuils, intégré à l'agent et au pipeline | **fait** |
| **WP6** | Agent virtuel niveau 2 : prise de rendez-vous (1 appel LLM par tour), agenda SQLite, annulation préparée par le bot et validée par un humain | **fait** |
| WP7 | Escalade, journaux anonymisés, démo Gradio | **fait** |

## Principe

```
audio patient → qualité (SNR) → STT (Whisper large-v3-turbo) → ROUTAGE WP3 → réponse → TTS (Piper) → audio
                                                                   │
              règles + RapidFuzz (sans LLM) ──► nouveau_rdv     → AGENT VIRTUEL (WP6, utilise le bot WP4)
                                                rdv_existant    → AGENT VIRTUEL (WP6) : annulation préparée, validée par un humain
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
- Une réponse de sécurité positive (pacemaker, implant, grossesse possible…) → transfert humain, sans proposer de créneau.
- **L'annulation d'un rendez-vous est décidée par un humain** : le bot identifie le patient et le rendez-vous,
  mais n'écrit jamais dans l'agenda pour supprimer.

## Données simulées (WP1)

Toutes les données sont fictives (aucune donnée réelle de patient).

| Jeu de données | Fichier | Volume |
|---|---|---|
| Catalogue d'examens | `data/catalogue.csv` | **175 examens** (radiographie, scanner, IRM, échographie, mammographie, ostéodensitométrie) |
| Confusions fréquentes | `data/confusions.csv` | **386 paires** d'examens faciles à confondre |
| Phrases de patients annotées | `data/phrases_patient.csv` | **526 phrases** : 341 train, 80 dev, 105 test |
| FAQ | `data/faq*.csv` | questions, réponses, synonymes, questions sans réponse |
| Phrases de frustration | `data/frustration.csv` | voir WP5 |
| Audios de test | `data/audios/` + `data/audios.csv` | **60 audios** (voix Piper synthétique), 26 phrases |

Les phrases couvrent les 4 branches : 325 nouveau rendez-vous, 79 transfert humain, 72 information générale, 50 rendez-vous existant.

**Audios de test :** chaque phrase est lue, puis dégradée par un bruit contrôlé pour tester la qualité audio (3 à 7 s, 5 min au total).

| Variante | Audios | Qualité attendue | Décision attendue |
|---|---|---|---|
| propre (16 kHz) | 26 | bonne | transcrire |
| téléphone (8 kHz) | 12 | bonne | transcrire |
| bruit rose, SNR 15 dB | 12 | bonne | transcrire |
| brouhaha, SNR 5 dB | 6 | moyenne | transcrire puis confirmer |
| brouhaha, SNR 0 dB | 4 | mauvaise | redemander puis transférer |

Le fichier `audios.csv` donne pour chaque audio le texte de référence (pour calculer le WER), la branche, l'examen attendu,la variante, le SNR cible et la décision attendue.

## Parole : STT et TTS (WP2)

```
audio patient → qualité (SNR) → STT Whisper (+ score de confiance) → … → TTS Piper → audio
```
### Qualité audio (`src/audio/quality.py`)

Le SNR (rapport voix/bruit) est estimé sans référence propre : les trames les plus calmes donnent le bruit, les plus fortes la parole.

| SNR estimé | Statut | Décision |
|---|---|---|
| ≥ 15 dB | ok | transcrire |
| 5 à 15 dB (ou saturation > 1 %) | dégradé | transcrire puis confirmer (« Avez-vous dit… ? ») |
| < 5 dB, audio trop court ou silencieux | inexploitable | redemander, puis transférer |

### STT (`src/audio/stt.py`)

Whisper `large-v3-turbo` via `faster-whisper`, quantifié `int8_float16`. Le **score de confiance** (0 à 1) est la probabilité moyenne des segments, pondérée par la durée et réduite par la probabilité de non-parole. Seuils : < 0,40 inexploitable, 0,40 à 0,65 à confirmer, ≥ 0,65 bon.

**Choix du modèle** (notebook `stt-call-center.ipynb`, WER, `beam_size=5`, 10 audios par moteur) :

| Moteur | WER global | propre | téléphone | bruit 15 dB | brouhaha 5 dB | brouhaha 0 dB | Latence moyenne |
|---|---|---|---|---|---|---|---|
| whisper-small | 0,485 | 0,00 | 0,03 | 0,00 | 0,47 | 1,72 | 0,2 à 0,9 s |
| whisper-medium | 0,418 | 0,00 | 0,36 | 0,09 | 0,47 | 1,00 | 0,4 à 0,6 s |
| **whisper-large-v3-turbo** | **0,216** | 0,00 | 0,07 | 0,09 | **0,27** | **0,59** | 0,4 s |

`large-v3-turbo` est retenu : c'est le plus robuste au bruit (WER 0,27 à 5 dB), il garde la meilleure lecture des termes médicaux et sa latence reste sous 0,5 s sur GPU.

### TTS (`src/audio/tts.py`)

Trois moteurs comparés sur 10 phrases de l'agent (notebook `tts-call-center.ipynb`). la voix générée est retranscrite par Whisper, puis comparée au texte d'origine (WER).

| Moteur | Type | Latence | RTF | WER aller-retour | MOS (≥ 5 auditeurs) |
|---|---|---|---|---|---|
| **Piper `fr_FR-siwis-medium`** | local, hors ligne, CPU | 0,25 s | 0,062 | 0,058 | à compléter |
| Coqui TTS (`css10/vits`) | local, réseau de neurones | 0,11 s | 0,023 | 0,102 | à compléter |
| gTTS | service Google, Internet requis | 0,37 s | 0,076 | 0,028 | à compléter |

`Piper` est retenu : il tourne **hors ligne et sur CPU**, avec une intelligibilité correcte (WER 0,058). Le RTF (temps de synthèse divisé par la durée de l'audio) reste très inférieur à 1.

### Latence mesurée

Sur un enregistrement propre de 6,2 s : qualité 0,67 s, STT 2,09 s, TTS 0,39 s, total 3,15 s (premier tour, avec les chargements).
À chaud, un appel complet reste autour de 2 s par tour. Cible : < 5 s.

## Qualification et FAQ (WP3)

Sans LLM : des règles et une recherche de texte, pour décider vite (quelques millisecondes) et de façon prévisible.

```
texte → normalisation → garde-fous (urgence, langue, humain, médical, administratif, hors périmètre, examen hors catalogue)
      → 4 branches : nouveau_rdv | rdv_existant | info_generale | autre_humain
      → info_generale : recherche dans la FAQ (TF-IDF) → réponse lue, ou transfert humain
      → doute : une seule question fermée, puis transfert
```

| Fichier | Méthode | Rôle |
|---|---|---|
| `src/nlu/qualification.py` | Expressions régulières, ordre de priorité de sécurité | Classe la phrase dans une des 4 branches |
| `src/nlu/faq_rag.py` | TF-IDF sur n-grammes de 3 à 5 lettres, similarité cosinus | Retrouve la réponse dans `data/faq.csv`, sans rien générer |
| `src/nlu/router.py` | Assemble les deux | Décide : réponse directe, agent, clarification ou transfert humain |

**Seuils** (choisis sur train et dev, le test n'est pas utilisé pour les régler)

| Seuil | Valeur | Effet |
|---|---|---|
| Confiance STT basse | 0,40 | Audio inexploitable : on fait répéter |
| Confiance STT moyenne | 0,65 | On demande confirmation |
| Score FAQ minimal | 0,20 | En dessous : pas de réponse, transfert |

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
  vont à un humain.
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

## Détecteur de frustration (WP5)

Objectif : repérer un patient qui s'énerve contre le système et le passer à un conseiller. 

```
phrase → embedding MiniLM (384 nombres) → MLP × 5 graines → score moyen → veto (demande de répétition)
       → score ≥ 0,60 : transfert immédiat | score ≥ 0,28 : signal faible (le 2e déclenche le transfert)
```

### Données (`data/frustration.csv`)

| Élément | Valeur |
|---|---|
| Phrases | **397** : 263 train, 67 dev, 67 test |
| Frustrées (label 1) | 88 train, 19 dev, **19 test** |
| Phrases difficiles | calmes mais piégeuses : « je répète pour être sûr », « c'est la première fois que j'appelle », « je prefère parler à une personne », colère hors système (« mon employeur m'a refusé un congé ») |

### Modèle (notebook `frustration-call-center.ipynb`)

| Élément | Choix |
|---|---|
| Encodeur | `paraphrase-multilingual-MiniLM-L12-v2`, **figé** (pas de fine-tuning) |
| Classifieur | MLP : 384 → 64 → ReLU → Dropout 0,3 → 1 (PyTorch) |
| Entraînement | AdamW (lr 1e-3, weight decay 1e-3), perte pondérée contre le déséquilibre, 200 époques |
| Sélection | époque choisie sur dev (perte minimale), seuil choisi sur dev (meilleur F1) |

### Décision : deux niveaux et un veto

| Niveau | Condition | Action |
|---|---|---|
| 2 | score ≥ **0,60** (premier seuil sans faux positif sur dev) | transfert humain immédiat |
| 1 | score ≥ **0,28** (meilleur F1 sur dev) | signal faible compté ; le 2e transfère |
| veto | « pouvez-vous répéter ? », « je n'ai pas compris » sans mot de colère | score ramené à 0 |
| garde | réponse courte qui donne une information (« le genou gauche ») sans mot de colère | non jugée |

## Agent virtuel niveau 2 (WP6)

Quand le routeur décide `nouveau_rdv` ou `rdv_existant`, l'agent (`src/agent/`) conduit toute la conversation,
tour après tour, jusqu'à la confirmation ou au transfert. Principe : **le LLM comprend, le code décide**.

```
patient → (1 appel LLM par tour → JSON : examen, côté, oui/non, jour, plage, heure, nom, téléphone, intention)
        → le code vérifie chaque champ (le jour, la plage et l'heure doivent figurer dans la phrase du patient ;
          l'examen est revalidé par le gazetteer) → machine à états → réponse
étapes : examen → côté → sécurité → jour → créneau → identité → confirmation → fin   (transfert possible partout)
```

- **Un seul appel LLM par tour** (modèle local `qwen2.5:3b` via Ollama). Sans Ollama, un LLM à règles prend le relais.
- **Textes fixes** pour les questions sensibles (sécurité, récapitulatif, confirmation, annulation) : le LLM n'écrit
  jamais ces phrases. Il ne produit du texte que pour une remarque hors sujet, jamais à ces étapes.
- **Agenda SQLite** (`src/agent/agenda.py`) : créneaux de 30 min, lundi–vendredi, 8 h–17 h, 4 semaines à partir de
  demain ; réservation atomique (un créneau pris ne peut pas l'être deux fois).
- **Sécurité** : réponse positive → transfert humain. Une réponse négative qui contient un mot médical
  (« Non, aucune grossesse ») est bien traitée comme une réponse, pas comme une question de santé.
- **Escalade** (motifs journalisés) : `demande_humain`, `hors_perimetre_medical`, `frustration`, `securite_positive`,
  `ambiguite`, `hors_perimetre`, `modification_rdv`, `rdv_introuvable`, `annulation_a_valider`.
  Seuil d'échecs : 2 sur la sécurité et la confirmation, 3 ailleurs.
- **Numéro de téléphone** : seuls 8 chiffres exacts sont acceptés (Whisper perd parfois des chiffres) ; le numéro est
  relu dans le récapitulatif. Les nombres dictés en mots (« cinquante-cinq, quatorze… ») sont convertis.
- **Pendant un dialogue**, le pipeline ne demande plus « Avez-vous dit… ? » (cela désynchroniserait la conversation) :
  il fait répéter uniquement si la confiance du STT est basse sur une question sensible (sécurité, confirmation, annulation).
- **STT** : Whisper reçoit un `initial_prompt` de vocabulaire médical (désactivable avec `SANS_PROMPT=1`).
- **Routeur** : seuil de preuve faible de la FAQ relevé à 0,60 (un texte mal reconnu est transféré, pas répondu).

### Annulation d'un rendez-vous existant

```
« je veux annuler mon rendez-vous » → nom + téléphone (les deux doivent correspondre, rendez-vous futurs seulement)
→ le bot lit le rendez-vous → « Souhaitez-vous l'annuler ? »
   • non → le rendez-vous est conservé (plusieurs rendez-vous : proposés un par un)
   • oui → demande d'annulation notée, TRANSFERT à un conseiller (motif annulation_a_valider) ;
           le rendez-vous identifié est transmis (agent.demande_annulation), l'agenda n'est pas modifié
```

La décision finale appartient à un humain, par sécurité. Le paramètre `AgentVirtuel(..., annulation_par_humain=False)`
rétablit l'annulation automatique (créneau libéré) ; ce mode est conservé et testé. Le déplacement d'un rendez-vous
n'est pas automatisé : il est transféré à un humain (`modification_rdv`).

### Résultats WP6

| Test | Résultat |
|---|---|
| Dialogues scriptés, LLM réel (`eval/eval_agent.py --llm ollama`) | 10/10 |
| Appel audio → audio, IRM du genou (7 tours) | rdv_confirme, médiane 1,95 s, max 2,38 s |
| Appel audio → audio, radiographie du poignet avec changement de jour (lundi → jeudi, 8 tours) | rdv_confirme, médiane 2,08 s, max 2,39 s |
| Appel audio → audio, sécurité (« j'ai un stimulateur cardiaque ») | transfert_humain, 2 tours, 0 rendez-vous créé |
| Appel audio → audio, annulation en mode automatique | rdv_annule, créneau libéré, 1,3–1,7 s par tour |
| Appels LLM par tour | 1,00 |
| Tests unitaires | 103 passés, 1 ignoré |

Le mode « annulation validée par un humain » est couvert par 3 tests unitaires (dont un test pipeline audio simulé).
Cible du cahier des charges : < 5 s par tour (tenue sur tous les tours mesurés ; le premier tour à froid peut atteindre ~4,7 s).

**Défauts trouvés et corrigés pendant la validation**
- Le LLM réel étiquetait presque chaque phrase « médical » → étiquettes du LLM seul ignorées sauf si le tour n'a rien extrait.
- « le premier » pris pour un examen ; jour, plage et heure inventés par le LLM → vérification dans la phrase du patient.
- Whisper perdait des chiffres du téléphone ; mots médicaux mal transcrits → refus des numéros incomplets, relecture, `initial_prompt`.
- Un « oui » ou « non » seul était classé « audio inexploitable » par le routeur → traité comme réponse pendant un dialogue.
- Le routeur transférait « Non, aucune grossesse » (mot médical dans une réponse négative à la question de sécurité) :
  corrigé dans `pipeline.py`, avec des tests de non-régression ; « Oui, j'ai un pacemaker » et les vraies
  questions médicales sont toujours transférées. Défaut trouvé en testant un autre examen que celui des scénarios d'origine.

## Journaux anonymisés (WP7)

Chaque tour d'appel est enregistré dans `logs/journal_anonymise.csv` (une ligne par tour) pour évaluer l'agent
sans conserver de donnée personnelle. Aucune donnée réelle : tous les appels sont simulés.

### Ce qui est enregistré
- **Dialogue** : action, étape, motif, issue de l'appel, source de la réponse, texte du patient et réponse de l'agent (masqués).
- **Qualité** : confiance STT, qualité audio, SNR, sentiment LLM, score et niveau de frustration (WP5), appels LLM.
- **Latence** : qualité, STT, routage, TTS, total, indicateur `sous_5s` (cible < 5 s).

### Ce qui n'est jamais enregistré
L'audio, le nom, le prénom et le numéro de téléphone.

### Anonymisation (`src/service/anonymisation.py`)
| Donnée | Remplacée par | Exemple |
|---|---|---|
| Téléphone en chiffres ou dicté en mots | `<TEL>` | « 55 14 36 27 » |
| Nom / prénom (connus de la fiche, ou après « je m'appelle », « au nom de ») | `<NOM>` | « Balti Amal » |
| Date de naissance | `<DATE>` | « 12/03/1990 » |
| Identifiant de type dossier | `<ID>` | « H102197 » |
| E-mail | `<EMAIL>` | |

### Fichiers
| Fichier | Rôle |
|---|---|
| `src/service/anonymisation.py` | règles de masquage |
| `src/service/journal.py` | écriture du CSV, thread-safe, tolère un fichier ouvert dans Excel |
| `eval/eval_journal.py` | statistiques (escalade, clarification, latence, frustration) et vérification |


## Structure du projet

```
data/    faq.csv, faq_mots_cles.csv, faq_paraphrases.csv, faq_hors_perimetre.csv,
         phrases_patient.csv, catalogue.csv, modalites.csv, confusions.csv, frustration.csv,
         lexique_fr.txt (généré)
src/
  pipeline.py            orchestration d'un tour + journal logs/turns.csv
  audio/                 quality.py (SNR), stt.py (Whisper + prompt de domaine), tts.py (Piper)
  nlu/                   qualification.py (règles), faq_rag.py (RAG), router.py (décision)
  bot/                   gazetteer.py (recherche floue + score), confiance.py (zones, confusions),
                         llm_fallback.py (Ollama), bot_niveau1.py (bot + faisabilité),
                         build_lexique.py (lexique de mots français)
  agent/                 dialogue.py (agent virtuel, machine à états, annulation), llm_agent.py (LLM Ollama + règles),
                         agenda.py (SQLite), dates.py (jours, heures, plages, nombres dictés), chat.py (démo texte)
eval/    eval_qualification.py, eval_faq.py, eval_route.py, eval_bot.py, eval_agent.py, phrases_test.csv
tests/   test_router.py, test_pipeline_routing.py, test_bot.py, test_agent.py
demo_appel.py            appel complet audio → audio, plusieurs tours, scénarios (rdv, changement de jour, annulation, sécurité…)
diagnostic_ollama.py     vérifie qu'Ollama répond (modèles installés, erreur exacte, durée)
diagnostic_stt.py        compare 5 configurations Whisper sur un audio (WER, mots douteux)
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

LLM local (WP4 et WP6) :

```bash
ollama pull qwen2.5:3b-instruct
python -m src.bot.build_lexique     # génère data/lexique_fr.txt
python diagnostic_ollama.py         # vérifie que le modèle répond
```

Sur une carte de 4 Go, Whisper et le LLM se partagent la VRAM : le premier appel au LLM charge le modèle
(plusieurs secondes). En cas de dépassement, lancer Ollama sur CPU ou prendre un modèle plus petit.

## Utilisation

```bash
python -m src.pipeline --audio data/audios/appel_01.wav --agent    # avec l'agent virtuel (WP6)
python -m src.audio.quality data/audios/appel_01.wav               # SNR seul
python -m src.nlu.faq_rag                                          # démo du RAG
python -m src.nlu.router                                           # démo du routage (texte)
python -m src.bot.bot_niveau1                                      # démo du bot (texte)
python -m src.agent.chat                                           # dialogue de rendez-vous au clavier (WP6)
python demo_appel.py                                               # appel complet audio -> audio (scénario par défaut)
```

La réponse vocale est écrite dans `outputs/reponse.wav` (pipeline) ou `outputs/appel/<scénario>/` (démo d'appel).


## Évaluation WP2

```bash
python -m src.pipeline --audio data/audios/AU001_PH0196_propre.wav           # un tour audio -> audio avec les temps
python -m src.pipeline --audio data/audios/AU001_PH0196_propre.wav --repeat 5  # latence à chaud
```
Les comparaisons des moteurs sont dans les notebooks `stt-call-center.ipynb` (WER des modèles Whisper) et `tts-call-center.ipynb` (latence, RTF, WER aller-retour des voix).

## Évaluation WP3

```bash
python eval/eval_faq.py                                          # RAG : bonne entrée FAQ par split
python eval/eval_route.py                                        # routage final et escalades manquées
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

## Évaluation WP5

```bash
python -m src.nlu.frustration --evaluer                                    # F1, précision, rappel par split et par seuil
python -m src.nlu.frustration --evaluer --details                          # liste des erreurs
python -m src.nlu.frustration "Vous ne comprenez rien à ce que je dis !"   # score et niveau d'une phrase
python demo_appel.py --scenario frustration                                # patient énervé -> transfert humain
```

L'entraînement du classifieur est dans le notebook `frustration-call-center.ipynb`.

## Évaluation WP6

```bash
python -m pytest -q tests                                        # tests unitaires et pipeline (103), sans GPU ni Ollama
python eval/eval_agent.py                                        # 10 dialogues scriptés avec le LLM à règles (sans Ollama)
python eval/eval_agent.py --llm ollama --details                 # mêmes dialogues avec le vrai LLM local, issue de chaque dialogue
python demo_appel.py                                             # appel audio -> audio complet de prise de rendez-vous, tour par tour
python demo_appel.py --scenario changement                      # le patient change de jour en cours d'appel (lundi puis jeudi) et le rendez-vous suit
python demo_appel.py --scenario securite                         # pacemaker déclaré -> transfert humain, aucun rendez-vous créé
python demo_appel.py --scenario annulation                       # rendez-vous existant retrouvé par nom + téléphone, puis transfert à un conseiller
python demo_appel.py --scenario scanner                          # examen sans latéralité (scanner thoracique)
python demo_appel.py --scenario echo                             # autre examen avec ses propres questions (échographie abdominale)
python demo_appel.py --dossier mes_audios                        # tes propres enregistrements tour_01.wav, tour_02.wav…
python diagnostic_stt.py data/audios/AU001_PH0196_propre.wav     # compare 5 configurations Whisper (WER, mots douteux) sur un audio
python diagnostic_ollama.py                                      # vérifie qu'Ollama et le modèle répondent
```

`demo_appel.py` écrit un dossier par scénario (`outputs/appel/<scénario>/`) et affiche, pour chaque tour, ce que le patient a dit,
ce que le STT a compris (WER, confiance), la réponse, l'étape, le nombre d'appels LLM et les temps.

## Évaluation WP7

```bash
python app.py                           # lancer l'application et faire quelques appels (remplit le journal)
python eval/eval_journal.py             # escalade, clarification, latence, frustration
python eval/eval_journal.py --verifier  # aucune donnée personnelle ne doit rester dans le journal
```