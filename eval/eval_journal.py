"""Statistiques et contrôle d'anonymisation du journal (WP7).

    python eval/eval_journal.py                                  # résumé : issues, escalades par motif, latence, frustration
    python eval/eval_journal.py --verifier                       # cherche une donnée personnelle restée dans le journal
    python eval/eval_journal.py --exporter data/journaux_exemple.csv --appels 5     # échantillon à joindre au rapport
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.service.anonymisation import RE_EMAIL, RE_TEL_CHIFFRES, RE_TEL_DICTE

FICHIER = "logs/journal_anonymise.csv"


def resume(df: pd.DataFrame) -> None:
    appels = df.groupby("appel")
    issues = appels["issue"].agg(lambda s: next((x for x in reversed(list(s)) if isinstance(x, str) and x), "non terminé"))
    n = len(issues)
    print(f"{n} appels, {len(df)} tours")
    print("\nIssue des appels :")
    for k, v in issues.value_counts().items():
        print(f"  {k:<18} {v:>3}  ({v / n:.0%})")
    transferts = df[df["action"] == "transfert_humain"]
    print(f"\nTaux d'escalade : {(issues == 'transfert_humain').mean():.0%} des appels. Motifs :")
    for k, v in transferts["motif"].fillna("").replace("", "(non précisé)").value_counts().items():
        print(f"  {k:<26} {v:>3}")
    redemandes = df["action"].isin(["repeter", "confirmer", "clarifier"])
    print(f"\nTaux de clarification : {redemandes.mean():.0%} des tours (répéter / confirmer / clarifier : "
          f"{(df['action'] == 'repeter').sum()} / {(df['action'] == 'confirmer').sum()} / {(df['action'] == 'clarifier').sum()})")
    t = df["total_s"]
    print(f"\nLatence audio -> audio : médiane {t.median():.2f} s | p95 {t.quantile(.95):.2f} s | max {t.max():.2f} s | "
          f"{df['sous_5s'].mean():.0%} des tours sous 5 s (cible < 5 s)")
    sc = pd.to_numeric(df["frustration_score"], errors="coerce")
    if sc.notna().any():
        niv = pd.to_numeric(df["frustration_niveau"], errors="coerce")
        transferes = (df["motif"] == "frustration")
        print(f"\nFrustration (WP5) : score moyen {sc.mean():.2f}, max {sc.max():.2f}")
        print(f"  tours niveau 2 (frustration nette) : {(niv == 2).sum()} | niveau 1 (signal faible) : {(niv == 1).sum()}")
        print(f"  transferts pour frustration : {transferes.sum()}")
        print(f"  niveau 2 SANS transfert (écarté par l'agent, réponse courte informative) : {((niv == 2) & ~transferes).sum()}")
    print(f"\nAppels LLM par tour confié à l'agent : {pd.to_numeric(df['appels_llm'], errors='coerce').mean():.2f}")


def verifier(df: pd.DataFrame) -> int:
    """Cherche dans le journal ce qui ressemble encore à une donnée personnelle."""
    suspects = 0
    for i, ligne in df.iterrows():
        for col in ("texte_patient", "reponse_agent"):
            t = str(ligne[col]) if pd.notna(ligne[col]) else ""
            motifs = [m for m, r in (("téléphone en chiffres", RE_TEL_CHIFFRES), ("téléphone dicté", RE_TEL_DICTE),
                                     ("e-mail", RE_EMAIL),
                                     ("nom après « je m'appelle »", re.compile(r"m['’ ]?appelle\s+(?!<)\w", re.I)))
                      if r.search(t)]
            if motifs:
                suspects += 1
                print(f"  ligne {i + 2} [{col}] {', '.join(motifs)} : {t[:100]}")
    print("Aucune donnée personnelle détectée." if not suspects else f"\n{suspects} champ(s) suspect(s) à vérifier.")
    return suspects


def main() -> None:
    ap = argparse.ArgumentParser(description="Journal anonymisé : statistiques et contrôle")
    ap.add_argument("--fichier", default=FICHIER)
    ap.add_argument("--verifier", action="store_true", help="cherche une donnée personnelle restée dans le journal")
    ap.add_argument("--exporter", help="écrit un échantillon (ex. data/journaux_exemple.csv)")
    ap.add_argument("--appels", type=int, default=5, help="nombre d'appels de l'échantillon (les plus récents)")
    a = ap.parse_args()
    if not Path(a.fichier).exists():
        sys.exit(f"Journal introuvable : {a.fichier} (lance python app.py et fais quelques appels)")
    df = pd.read_csv(a.fichier, encoding="utf-8-sig")
    if a.verifier:
        sys.exit(1 if verifier(df) else 0)
    if a.exporter:
        derniers = list(dict.fromkeys(df["appel"]))[-a.appels:]
        Path(a.exporter).parent.mkdir(parents=True, exist_ok=True)
        df[df["appel"].isin(derniers)].to_csv(a.exporter, index=False, encoding="utf-8-sig")
        print(f"{len(derniers)} appels exportés dans {a.exporter}")
        return
    resume(df)


if __name__ == "__main__":
    main()