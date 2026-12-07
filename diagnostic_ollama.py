"""Diagnostic Ollama : le serveur répond-il, le modèle est-il là, le JSON est-il valide ?

Usage :
    python diagnostic_ollama.py
    python diagnostic_ollama.py --modele qwen2.5:3b
"""
import argparse
import json
import time


def _noms_modeles(resp):
    """Compatible avec les anciennes et nouvelles versions du paquet ollama."""
    modeles = resp["models"] if isinstance(resp, dict) else resp.models
    noms = []
    for m in modeles:
        if isinstance(m, dict):
            noms.append(m.get("model") or m.get("name"))
        else:
            noms.append(getattr(m, "model", None) or getattr(m, "name", None))
    return noms


def _contenu(resp):
    msg = resp["message"] if isinstance(resp, dict) else resp.message
    return msg["content"] if isinstance(msg, dict) else msg.content


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modele", default="qwen2.5:3b-instruct")
    args = ap.parse_args()

    try:
        import ollama
    except ImportError:
        print("Le paquet python 'ollama' manque : pip install ollama")
        return

    print(f"Modèle testé : {args.modele}")

    # 1) Serveur + modèles installés
    try:
        noms = _noms_modeles(ollama.list())
        print(f"Serveur Ollama OK. Modèles installés : {noms}")
        if args.modele not in noms:
            print(f"ATTENTION : {args.modele} absent -> ollama cp qwen2.5:3b {args.modele}")
    except Exception as e:
        print(f"Serveur Ollama injoignable : {e}")
        print("Lance l'application Ollama, ou 'ollama serve' dans un autre terminal.")
        return

    # 2) Appels : le 1er charge le modèle en VRAM (lent), le 2e doit être rapide
    consigne = (
        'Réponds uniquement en JSON : {"examen": <string ou null>, "oui_non": <"oui"|"non"|null>}. '
        "Phrase du patient : « Je voudrais un IRM du genou »"
    )
    for i in (1, 2):
        t0 = time.time()
        erreur, contenu, valide = None, "", False
        try:
            r = ollama.chat(
                model=args.modele,
                messages=[{"role": "user", "content": consigne}],
                format="json",
                options={"temperature": 0, "num_ctx": 2048},
            )
            contenu = _contenu(r)
            try:
                json.loads(contenu)
                valide = True
            except Exception:
                valide = False
        except Exception as e:
            erreur = str(e)
        dt = time.time() - t0
        print(f"appel {i} : {dt:5.1f} s | erreur={erreur} | json_valide={valide}")
        print(f"   réponse : {contenu[:200]}")


if __name__ == "__main__":
    main()