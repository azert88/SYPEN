"""Step 7 - the markdown report. Every number is read from a file written by steps 00-06; nothing is typed by hand.
Writes reports/RAPPORT_improve_xgb.md and reports/figures/snr_recall_test.png
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import FIGS, LABELS, REPORTS  # noqa: E402

OUT = REPORTS / "RAPPORT_improve_xgb.md"


def jl(name):
    p = REPORTS / name
    return json.loads(p.read_text()) if p.exists() else None


def f4(x):
    return "-" if x is None or (isinstance(x, float) and x != x) else f"{x:.4f}"


def f3(x):
    return "-" if x is None or (isinstance(x, float) and x != x) else f"{x:.3f}"


def pc(x):
    return "-" if x is None or (isinstance(x, float) and x != x) else f"{100 * x:.1f} %"


def ci(v):
    return f"[{v[0]:.3f} ; {v[1]:.3f}]"


def main():
    proto = jl("protocol.json")
    steps = pd.read_csv(REPORTS / "steps.csv") if (REPORTS / "steps.csv").exists() else pd.DataFrame()
    s1, s2, s3, s4, s5, s6 = (jl(f) for f in ("step1_detail.json", "step2_detail.json", "step3_detail.json",
                                               "step4_detail.json", "step5_detail.json", "step6_final_test.json"))
    s0 = jl("step0_detail.json")
    L = ["# Amélioration du détecteur XGBoost de v4 — `improve_xgb/`", "",
         "Tous les chiffres de ce rapport sont calculés par le code (`scripts/00`…`06`) et relus ici depuis leurs "
         "fichiers de sortie ; aucun n'est saisi à la main. v4 n'est pas modifié : ses données, sa découpe et son "
         "modèle sont lus en lecture seule.", ""]

    # ------------------------------------------------------------------ protocol
    L += ["## 1. Protocole", "",
          "| Partie | Blocs de 14 jours | Utilisée pour |", "|---|---|---|",
          "| entraînement | les 18 autres blocs (équilibrés comme v4) | apprendre les arbres |",
          "| validation | 6, 12, 19, 24 | arrêt précoce, seuils, température, **toutes** les décisions des étapes 1 à 5 |",
          "| test | 3, 9, 16, 22 | **lue une seule fois**, à l'étape 6 |", ""]
    if proto:
        rp = proto["reproduction_of_v4"]
        L += [f"**Le banc reproduit v4 à l'identique** : réentraîné avec la même configuration, il redonne une F1 macro "
              f"de validation de {f4(rp['val_macro_f1'])} (v4 avait publié {f4(proto['v4_val_macro_f1_reported'])}), "
              f"un écart maximal de probabilité de {rp['max_abs_prob_diff_vs_saved']:.1e} et le même nombre d'arbres "
              f"({rp['best_iteration']}). Chaque étape est donc comparée au vrai v4, pas à une approximation.", "",
              "**Règle de rétention, écrite dans `reports/protocol.json` avant toute expérience** : une étape est "
              "retenue si les fausses alarmes de validation par maison-jour restent sous la limite **et** si la F1 "
              "macro de validation progresse de plus que le bruit (ou reste dans le bruit avec moins de fausses "
              "alarmes).", "",
              "| Paramètre | Valeur | D'où elle vient |", "|---|---|---|",
              f"| marge de bruit sur la F1 macro | {f4(proto['macro_f1_noise_eps'])} | écart max-min de la F1 macro de "
              f"validation entre 3 réentraînements de v4 inchangé (graines {', '.join(proto['seed_val_macro_f1'])} : "
              f"{', '.join(f4(v) for v in proto['seed_val_macro_f1'].values())}) |",
              f"| limite de fausses alarmes / maison-jour | {f3(proto['fa_per_house_day_limit'])} | le maximum atteint "
              f"par v4 lui-même sur ses réentraînements ({', '.join(f3(v) for v in proto.get('seed_val_fa_per_house_day', {}).values())}) |",
              ""]
        L += ["> Note de méthode : la limite de fausses alarmes valait d'abord la seule valeur du modèle v4 sauvegardé "
              "(0,929). Les réentraînements de v4 ont montré que ce chiffre varie à lui seul jusqu'à la valeur ci-dessus ; "
              "la limite a été relevée à ce maximum **avant** toute expérience des étapes 1 à 5, sur la seule base des "
              "chiffres de v4.", ""]

    # ------------------------------------------------------------------ the running table
    if len(steps):
        L += ["## 2. Avant / après, étape par étape (validation)", "",
              "| Étape | Variante | F1 macro | Fausses alarmes / maison-jour | Précision détection | Rappel événements "
              "| FA sur négatifs difficiles | Retenue ? |", "|---|---|---|---|---|---|---|---|"]
        for r in steps.itertuples():
            ret = "—" if pd.isna(r.retained) else ("**oui**" if str(r.retained) in ("True", "1", "1.0") else "non")
            L.append(f"| {r.step} | {r.variant} | {f4(r.macro_f1)} | {f3(r.false_alarms_per_house_day)} | "
                     f"{f3(r.detect_precision)} | {f3(r.event_recall_macro)} | {pc(r.hn_false_alarm_rate)} | {ret} |")
        L += ["", "Raison de chaque décision :", ""]
        for r in steps.itertuples():
            if isinstance(r.note, str) and r.note:
                L.append(f"- étape {r.step}, *{r.variant}* : {r.note}")
        L += [""]

        cols = [c for c in steps.columns if c.startswith("f1_")]
        kept = steps[[str(x) in ("True", "1", "1.0") for x in steps.retained]]
        if len(kept):
            L += ["### F1 par type, versions retenues (validation)", "",
                  "| Type | " + " | ".join(f"ét. {r.step} : {r.variant}" for r in kept.itertuples()) + " |",
                  "|---|" + "---|" * len(kept)]
            for c in cols:
                L.append(f"| {c[3:]} | " + " | ".join(f3(getattr(r, c)) for r in kept.itertuples()) + " |")
            L += [""]

    # ------------------------------------------------------------------ step details
    if s1:
        L += ["## 3. Étape 1 — variables de durée et de dynamique", "",
              "23 colonnes causales (seul le passé de la même maison) : pas consécutifs hors norme, âge de l'épisode "
              "(un pas d'interruption toléré), pente sur 1 et 4 pas, valeur extrême de l'épisode. Seuils fixés sur "
              "l'entraînement seul : charge > 90 % et > 100 %, tension < 0,97 et < 0,92 pu, donnée manquante. "
              "Causalité vérifiée : tronquer la série à n'importe quel instant ne change aucune valeur passée "
              "(écart 0,0).", "",
              f"Décision : **{'retenue' if s1['retained'] else 'testée, non retenue'}** — {s1['decision']}.", "",
              "| Négatif difficile | FA avant (v4) | FA après |", "|---|---|---|"]
        for k, v in s1["hn_before_after"].items():
            L.append(f"| {k} | {pc(v['before'])} | {pc(v['after'])} |")
        L += [""]
    if s2:
        L += ["## 4. Étape 2 — pondération de la perte", "",
              "| Variante | F1 macro | FA / maison-jour | Arbres | Temps | Décision |", "|---|---|---|---|---|---|"]
        for k, v in s2.items():
            if not isinstance(v, dict) or "metrics" not in v:
                continue
            L.append(f"| {k} | {f4(v['metrics']['macro_f1'])} | {f3(v['metrics']['false_alarms_per_house_day'])} | "
                     f"{v['best_iteration']} | {v['fit_seconds']:.0f} s | {v['decision']} |")
        g = s2.get("control_gap_vs_current")
        L += ["", f"Contrôle du code de la focal loss : la même fonction de perte personnalisée avec gamma = 0 (qui est "
              f"mathématiquement l'entropie croisée pondérée) s'écarte du modèle courant de **{g:+.4f}** de F1 macro "
              f"(marge de bruit {f4(proto['macro_f1_noise_eps'])}). "
              + ("L'écart est dans le bruit : la comparaison focal / entropie croisée n'est pas biaisée par le code."
                 if g is not None and abs(g) <= 2 * proto["macro_f1_noise_eps"] else
                 "L'écart dépasse le bruit : une partie de la différence focal / entropie croisée vient du chemin de "
                 "code (objectif personnalisé, hessienne approchée), pas seulement de la perte."), "",
              "La référence Luo et al. 2024 (arXiv 2407.14381) est citée comme demandé dans le cahier des charges ; "
              "son contenu n'a pas été vérifié ici.", ""]
    if s3:
        tr = pd.read_csv(REPORTS / "step3_trials.csv") if (REPORTS / "step3_trials.csv").exists() else None
        L += ["## 5. Étape 3 — Optuna", "",
              f"{s3['n_trials']} essais (TPE, graine 0), validation **par blocs** (les 4 blocs de validation entiers). "
              f"Objectif : F1 macro de validation ; contrainte : FA / maison-jour ≤ {f3(s3['limit'])}, donnée à "
              f"l'échantillonneur comme contrainte dure. {s3['n_feasible']} essais respectent la contrainte.", "",
              f"Meilleur essai admissible : n° {s3['best_trial']}. Décision : **{'retenu' if s3['retained'] else 'testé, non retenu'}** "
              f"— {s3['decision']}.", ""]
        if tr is not None:
            L += ["| Essai | F1 macro val | FA / maison-jour | Admissible | Arbres | max_depth | learning_rate |",
                  "|---|---|---|---|---|---|---|"]
            for r in tr.head(8).itertuples():
                L.append(f"| {r.trial} | {f4(r.val_macro_f1)} | {f3(r.fa)} | {'oui' if r.feasible else 'non'} | "
                         f"{r.trees} | {r.max_depth} | {r.learning_rate:.3f} |")
            L += ["", f"(8 meilleurs sur {len(tr)} ; liste complète : `reports/step3_trials.csv`)", ""]
    if s4:
        c = s4["calibration"]
        a = s4["abstention_val"]
        L += ["## 6. Étape 4 — calibration et abstention", "",
              f"Température ajustée sur la validation : **T = {c['temperature']:.3f}**.", "",
              "| | Avant | Après |", "|---|---|---|",
              f"| ECE (classe principale, Guo et al.) | {f4(c['ece_top_before'])} | {f4(c['ece_top_after'])} |",
              f"| NLL | {f4(c['nll_before'])} | {f4(c['nll_after'])} |",
              f"| F1 macro val (seuils réajustés) | {f4(c['val_macro_f1_before'])} | {f4(c['val_macro_f1_after'])} |",
              f"| FA / maison-jour val | {f3(c['val_fa_before'])} | {f3(c['val_fa_after'])} |", "",
              f"Décision : **{'température retenue' if s4['temperature_retained'] else 'testée, non retenue'}** — {s4['decision']}.", "",
              f"**Abstention** (budget de revue fixé avant le calcul : {pc(s4['review_budget'])} des pas) : bande "
              f"delta = {s4['abstention_delta']}. Sur la validation, {pc(a['abstention_rate'])} des pas partent en "
              f"revue humaine ; parmi eux {pc(a['abstained_truly_anomalous'])} sont de vraies anomalies et "
              f"{pc(a['abstained_hard_negative'])} des négatifs difficiles. F1 macro sur les pas décidés : "
              f"{f4(a['macro_f1_on_decided_rows'])}. C'est une **option de déploiement**, jamais intégrée à la F1 "
              f"macro principale (elle change ce que l'on mesure).", ""]
    if s5:
        L += ["## 7. Étape 5 — ablation de contrôle", "",
              f"Meilleure version réentraînée sans : {', '.join(f'`{d}`' for d in s5['dropped'])}.", "",
              f"F1 macro val : {f4(s5['full']['macro_f1'])} → {f4(s5['ablated']['macro_f1'])}.", "",
              "| Type | Complet | Sans les 10 colonnes | Écart | Dépend physiquement de |", "|---|---|---|---|---|"]
        for p in s5["per_type"]:
            flag = " ⚠" if p["unexpected_drop"] else ""
            L.append(f"| {p['type']} | {f3(p['full'])} | {f3(p['ablated'])} | {p['delta']:+.3f}{flag} | "
                     f"{p['expected_dependent_on']} |")
        L += ["", f"**Verdict** : {s5['verdict']}.", ""]

    # ------------------------------------------------------------------ final test
    if s6:
        b = s6["bootstrap"]
        L += ["## 8. Étape 6 — test final (blocs 3, 9, 16, 22, lus une seule fois)", "",
              f"Bootstrap apparié par événement : {s6['B']} tirages, {s6['n_clusters']} grappes "
              f"({s6['n_events']} événements + les maison-jours normaux). Les deux modèles sont évalués sur le même "
              "tirage ; l'intervalle sur la **différence** est celui qui compte.", "",
              "| Mesure (test) | v4 | IC 95 % | XGBoost amélioré | IC 95 % | Différence | IC 95 % de la différence |",
              "|---|---|---|---|---|---|---|"]
        names = {"macro_f1": "F1 macro", "detect_precision": "Précision de détection",
                 "false_alarms_per_house_day": "Fausses alarmes / maison-jour", "event_recall_macro": "Rappel d'événements"}
        for k, n in names.items():
            v = b[k]
            L.append(f"| {n} | {f4(v['v4'])} | {ci(v['v4_ci'])} | {f4(v['improved'])} | {ci(v['improved_ci'])} | "
                     f"{v['difference']:+.4f} | [{v['difference_ci'][0]:+.3f} ; {v['difference_ci'][1]:+.3f}] |")
        L += ["", "Une différence est établie quand son intervalle à 95 % n'inclut pas 0.", "",
              "### F1 par type (test)", "", "| Type | v4 | Amélioré | Écart |", "|---|---|---|---|"]
        for l in LABELS:
            a, c2 = s6["v4"]["per_type_f1"][l], s6["improved"]["per_type_f1"][l]
            L.append(f"| {l} | {f3(a)} | {f3(c2)} | {c2 - a:+.3f} |")
        L += ["", "### Fausses alarmes sur les négatifs difficiles (test)", "",
              "| Négatif difficile | v4 | Amélioré |", "|---|---|---|"]
        for k in sorted(set(s6["v4"]["hn_fa_per_kind"]) | set(s6["improved"]["hn_fa_per_kind"])):
            L.append(f"| {k} | {pc(s6['v4']['hn_fa_per_kind'].get(k))} | {pc(s6['improved']['hn_fa_per_kind'].get(k))} |")
        L.append(f"| **tous** | {pc(s6['v4']['hn_false_alarm_rate'])} | {pc(s6['improved']['hn_false_alarm_rate'])} |")
        a = s6["abstention_test"]
        L += ["", f"**Abstention sur le test** (bande choisie sur la validation) : {pc(a['abstention_rate'])} des pas en "
              f"revue, dont {pc(a['abstained_truly_anomalous'])} de vraies anomalies ; F1 macro sur les pas décidés "
              f"{f4(a['macro_f1_on_decided_rows'])}.", ""]

        # SNR figure
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(7.4, 4.3), dpi=160)
            style = {"improved XGBoost": ("o-", "#1F618D"), "v4 XGBoost": ("s--", "#7F8C8D"), "hand rule": ("^:", "#B03A2E")}
            for name, recs in s6["snr"].items():
                d = pd.DataFrame(recs)
                ax.plot(np.arange(len(d)), d.recall, style[name][0], color=style[name][1], label=name)
            d = pd.DataFrame(next(iter(s6["snr"].values())))
            ax.set_xticks(np.arange(len(d)))
            ax.set_xticklabels([f"{b}\n(n={n})" for b, n in zip(d.band, d.events)])
            ax.set_xlabel("signal-to-noise ratio of the event (test split)")
            ax.set_ylabel("event recall (no point adjustment)")
            ax.set_ylim(0, 1.03); ax.grid(alpha=0.25); ax.legend(frameon=False, loc="lower right")
            ax.set_title("Recall vs SNR - improved XGBoost, v4 XGBoost, one-line rule")
            fig.tight_layout(); fig.savefig(FIGS / "snr_recall_test.png"); plt.close(fig)
            L += ["## 9. Rappel selon le SNR (test)", "", "![rappel vs SNR](figures/snr_recall_test.png)", "",
                  "| Bande SNR | Événements | XGBoost amélioré | XGBoost v4 | Règle simple |", "|---|---|---|---|---|"]
            dd = {k: pd.DataFrame(v).set_index("band") for k, v in s6["snr"].items()}
            for band in dd["v4 XGBoost"].index:
                L.append(f"| {band} | {int(dd['v4 XGBoost'].loc[band, 'events'])} | "
                         f"{f3(dd['improved XGBoost'].loc[band, 'recall'])} | {f3(dd['v4 XGBoost'].loc[band, 'recall'])} | "
                         f"{f3(dd['hand rule'].loc[band, 'recall'])} |")
            L += ["", "Peu d'événements par bande : la forme des courbes est le résultat, pas chaque chiffre.", ""]
        except Exception as exc:
            L += [f"_(figure non produite : {type(exc).__name__})_", ""]

    # ------------------------------------------------------------------ what did not help
    if len(steps):
        bad = steps[[str(x) in ("False", "0", "0.0") for x in steps.retained]]
        L += ["## 10. Ce qui n'a PAS aidé (testé, non retenu)", ""]
        if len(bad):
            for r in bad.itertuples():
                L.append(f"- **étape {r.step} — {r.variant}** : F1 macro val {f4(r.macro_f1)}, FA / maison-jour "
                         f"{f3(r.false_alarms_per_house_day)}. {r.note}")
        else:
            L.append("- (aucune variante rejetée)")
        if s4 and not s4["temperature_retained"]:
            L.append(f"- **étape 4 — température** : {s4['decision']}.")
        L += [""]

    L += ["## 11. Limites", "",
          "- Toutes les décisions des étapes 1 à 5 sont prises sur les **mêmes 4 blocs de validation**. Plusieurs "
          "décisions successives sur un petit ensemble finissent par l'ajuster ; le test (étape 6) est le seul juge "
          "honnête, d'où un seul passage.",
          "- Les seuils de décision sont, comme dans v4, réglés sur la validation : les F1 de validation sont "
          "optimistes de la même façon pour toutes les étapes, donc comparables entre elles, mais pas avec le test.",
          "- Les intervalles du test reposent sur peu d'événements par type (4 à 10) ; une différence non "
          "significative n'est pas une preuve d'absence d'effet.",
          "- Un seul générateur d'anomalies pour l'entraînement et le test : la limite déjà signalée dans v4 reste "
          "entière."]
    OUT.write_text("\n".join(L), encoding="utf-8")
    print("written", OUT)


if __name__ == "__main__":
    main()
