# Prototype SYPEN : compteur de référence XGBoost sur ESP32

Banc de test 5 V : buck LM2596 → **INA219 (0x40) = COMPTEUR1** → moteur DC 130.
L'ESP32 lit l'INA219 toutes les 100 ms. Trois petits modèles XGBoost, embarqués dans la carte,
calculent la **consommation de référence** attendue et la plage plausible d'un client honnête.
Le bouton D15 falsifie le compteur : il affiche **3 fois plus** que la vraie consommation
(surfacturation). Le détecteur voit l'écart et déclenche l'alerte (LED rouge D5 + buzzer D4).

## Principe

Un fraudeur peut modifier ce que le compteur **déclare** (le courant, l'énergie facturée). Il ne
peut pas modifier la **physique** : un moteur alimenté sous 5 V consomme un courant donné, et la
chute de tension sur la ligne trahit le courant qui circule vraiment.

Le modèle ne reçoit donc **jamais** la valeur du compteur en entrée. Il ne regarde que la tension
de bus mesurée par l'INA219 et la calibration faite au démarrage. Une valeur falsifiée ne peut pas
« tirer » la référence vers elle.

| Modèle | Objectif XGBoost | Rôle |
|---|---|---|
| `ref` | médiane (`reg:absoluteerror`) | la **consommation de référence** affichée à côté du compteur |
| `floor` | quantile 5 % (`reg:quantileerror`) | le **minimum plausible** d'un client honnête |
| `ceiling` | quantile 95 % (`reg:quantileerror`) | le **maximum plausible** d'un client honnête |

Deux alertes, chacune confirmée par 5 mesures suspectes de suite (0,5 s) et éteinte après 1 s
normale. Les 0,5 s qui suivent chaque mise sous tension (courant d'appel) sont ignorées.

| Alerte | Condition | Signification |
|---|---|---|
| **SURFACTURATION** (démo) | compteur > 2,0 × maximum plausible | le compteur gonfle la consommation |
| **SOUS-COMPTAGE** | compteur < 0,85 × minimum plausible | vol d'énergie |

Les deux sens ne sont pas symétriques, à cause de la physique. Un moteur alimenté ne consomme
jamais moins que son courant à vide : le minimum est une limite fiable. En revanche, un client
honnête peut réellement consommer beaucoup plus (axe freiné : ×2,5 ; axe bloqué : jusqu'à ×5).
Le maximum doit donc laisser de la marge, et seule une surfacturation forte est détectable.

## Données d'entraînement : publiques, réelles et variées

Règle de base : **notre banc ne sert jamais à l'entraînement**. Il sert uniquement de test final
(voir `ml/eval_bench.py`).

| Source | Ce que c'est | Utilisation |
|---|---|---|
| **Moteur DC réel**, F.A.I.R. open dataset of brushed DC motor faults, [Zenodo 4314249](https://zenodo.org/records/4314249), CC BY 4.0 | un moteur DC neuf en essai de stress, 3 V puis 5 V, échauffement de 26 à 71 °C, courant et tension mesurés à 51,2 kHz | session A : entraînement (80 % premiers) et validation (20 % derniers). Session B : **test**, jamais vue |
| **Moteurs simulés** (`ml/sim.py`) | 300 moteurs différents (80 à 300 mA à vide, courant d'appel, résistance de ligne, freinage de l'axe, bruit des balais, dérive du buck, débranchements) | apporter la variété qu'un seul moteur réel ne donne pas |
| **SGCC**, State Grid Corporation of China ([Zheng et al., IEEE TII 2018](https://ieeexplore.ieee.org/document/8233155/)) | consommation journalière de 42 372 vrais clients sur 1 035 jours, dont 3 615 fraudeurs réels identifiés | valider la détection de fraude sur un vrai réseau (`ml/sgcc.py`) |

Les mesures Zenodo sont ramenées à ce que voit l'ESP32 : une valeur toutes les 100 ms,
moyennée sur 68 ms comme l'INA219.

## Résultats du modèle ESP32

Commandes : `python ml/train.py` (et `--ablation` pour la comparaison). Détails dans
`results/metrics.json` et `results/ablation.json`.

### Quelle source d'entraînement ? (test sur le moteur réel B, jamais vu)

Comparaison faite sur l'alerte de sous-comptage, avant l'ajout du modèle `ceiling`
(`results/ablation.json`).

| Entraîné sur | Fausses alertes, 45 sessions simulées de test (4,8 h) | Fausses alertes, moteur réel B (122 extraits) | Compteur à 40 % détecté sur le moteur réel |
|---|---|---|---|
| Simulation seule | 0 | 0 | 30 % |
| Moteur réel seul | **540** (il n'a appris qu'un moteur) | 0 | 100 % |
| **Les deux (retenu)** | **0** | **0** | **100 %** |

Aucune source seule ne suffit. Le poids des données réelles (5, 20 ou 60) est choisi
automatiquement **sur la validation**. Le choix retenu est 60.

Transparence : le résultat du test B a été consulté avec les poids 20 et 60 avant
d'automatiser ce choix. La validation retient le même poids, mais le test B n'est donc pas
parfaitement « aveugle ». Le vrai test aveugle est notre banc physique.

### Modèle retenu

Compteur qui affiche **plus** que la réalité (surfacturation, la démo) :

| Le compteur affiche | 110 % | 130 % | 150 % | 200 % | 250 % | **300 % (démo)** |
|---|---|---|---|---|---|---|
| Détecté, simulation (135 fraudes de 10 s) | 1 % | 2 % | 4 % | 15 % | 78 % | **90 %** |
| Détecté, moteur réel B (122 extraits) | 0 % | 0 % | 1 % | 70 % | 70 % | **100 %** |

Compteur qui affiche **moins** que la réalité (vol) :

| Le compteur affiche | 90 % | 80 % | 70 % | 60 % | 40 % | 0 % |
|---|---|---|---|---|---|---|
| Détecté, simulation | 0 % | 21 % | 99 % | 100 % | 100 % | 100 % |
| Détecté, moteur réel B | 0 % | 1 % | 30 % | 98 % | 100 % | 100 % |

- **Moteur réel B : 0 fausse alerte.**
- **Simulation : 2 fausses alertes en 4,8 h**, toutes de type surfacturation. Elles sont dues aux
  blocages simulés de l'axe (courant ×3 à ×5). **Pendant la démo, ne bloque pas l'axe du moteur.**
- Sur le moteur réel B, la référence se trompe de 25,9 % en moyenne. Un courant de calibration
  constant se tromperait de 42,6 %.
- Un extrait réel montre une **panne du moteur** : le courant chute de 92 % alors que la tension
  est encore là. Il est compté à part, car signaler ce cas serait légitime : ce n'est pas une
  fausse alerte.

Limites honnêtes, avec un seul capteur :
- une sous-déclaration de moins de 30 % reste dans les fluctuations normales d'un moteur réel
  (échauffement, usure, charge) ;
- une surfacturation de moins de ×2 ressemble à un client qui freine son moteur.

La démo utilise ×3, détecté à chaque fois sur le moteur réel. Un second compteur de référence
(un 2ᵉ INA219 placé en amont) lèverait ces limites, parce qu'il mesurerait le vrai
courant indépendamment du compteur.

## Résultats sur le réseau réel (SGCC)

Commande : `python ml/sgcc.py`. Détails dans `results/sgcc/metrics.json`. Découpage 70 / 15 / 15
par client ; tous les chiffres viennent des clients de test, jamais vus.

| Méthode | Fraudeurs réels (AUC) |
|---|---|
| **XGBoost supervisé, entraîné sur les vraies étiquettes** | **0,78** (6 356 clients de test) |
| Notre détecteur « référence + plancher », appris sur l'historique du compteur, sans étiquettes | 0,49 (hasard) |

Ce second résultat est un échec, et il est instructif. Sur SGCC, la seule entrée disponible est
**l'historique du compteur lui-même**. Quand la fraude dure, l'historique devient frauduleux et la
référence baisse avec lui. Le modèle ne repère alors que les fraudes irrégulières :

| Fraude injectée | AUC |
|---|---|
| compteur à 0 certains jours | 0,98 |
| réduction aléatoire chaque jour | 0,91 |
| compteur à 40 % en continu | 0,69 |
| compteur à 70 % en continu | 0,52 |

C'est exactement pourquoi le modèle de l'ESP32 ne regarde **jamais** la valeur du compteur, mais
la **tension**, une grandeur physique que le fraudeur ne peut pas réécrire. Pour la détection à
l'échelle d'un réseau, sans grandeur physique indépendante, le bon outil est le classifieur
supervisé.

## Mode d'emploi

### 1. Installation (une fois)

```powershell
cd prototype\esp32_meter
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

### 2. Entraîner, exporter, vérifier

Télécharger d'abord les données publiques dans `data/public/` (exclu de Git) :
- `zenodo_dc/` : `open_DC_motor.zip` de [Zenodo 4314249](https://zenodo.org/records/4314249), décompressé dans `zenodo_dc/x/` ;
- `sgcc/` : les trois morceaux de [henryRDlab/ElectricityTheftDetection](https://github.com/henryRDlab/ElectricityTheftDetection), réunis et décompressés dans `sgcc/x/data.csv`.

```powershell
.venv\Scripts\python ml\train.py
.venv\Scripts\python ml\verify_c.py
.venv\Scripts\python ml\sgcc.py
```

- `train.py` réécrit `firmware/sypen_meter/sypen_model.h` (modèles et seuil d'alerte).
- `verify_c.py` compile le code C++ de l'ESP32 sur le PC et rejoue des sessions de test.
  Il vérifie que la calibration, les prédictions et les alertes sont **identiques** à celles de
  Python. État actuel : 13 947 échantillons, écart 0, alertes identiques.

### 3. Test final sur le banc physique (jamais utilisé pour l'entraînement)

1. Flasher `firmware/logger/logger.ino`.
2. Fermer le moniteur série de l'IDE Arduino.
3. Lancer la capture :

   ```powershell
   .venv\Scripts\python ml\capture_serial.py COM5 data\real\run01.csv
   ```

Pour chaque enregistrement de 5 à 10 min :

1. Démarrer **fil +5 V → VIN+ débranché**.
2. Le brancher, puis laisser le moteur tourner librement **5 s** : c'est la calibration.
3. Reproduire ensuite le scénario de la démonstration : débrancher et rebrancher, freiner légèrement
   l'axe, laisser tourner.

Ne falsifie rien pendant ces captures : les fraudes sont injectées par le script.

```powershell
.venv\Scripts\python ml\eval_bench.py data\real
```

Le script donne les fausses alertes et les fraudes détectées **sur le vrai moteur du banc**, et les
enregistre dans `results/bench_test.json`.

### 4. Flasher la démo

Ouvrir `firmware/sypen_meter/sypen_meter.ino` dans l'IDE Arduino. Les trois fichiers du dossier
doivent rester ensemble.

- Carte : **ESP32 Dev Module**.
- Bibliothèques à installer : *Adafruit INA219*, *Adafruit GFX*, *LiquidCrystal_PCF8574*, et
  *Adafruit SSD1306* (OLED 0,96″) ou *Adafruit SH110X* (OLED 1,3″).
- Écran OLED : `#define OLED_SSD1306 1` pour un 0,96″ (SSD1306), `0` pour un 1,3″ (SH1106).

Les trois modèles occupent environ 400 Ko de flash, ce qui tient dans la partition par défaut.

### Pendant la démo

1. Au démarrage, brancher le moteur et ne pas toucher l'axe pendant 3 s : l'écran affiche
   « Calibration 30/30 ».
2. L'OLED et le LCD affichent le compteur, la référence IA et la plage plausible (min-max).
3. **Appui court** sur D15 : le compteur affiche 3 fois le vrai courant, puis l'alerte
   « SURFACTURATION » se déclenche en environ 0,5 s (LED et buzzer).
4. **Appui court** à nouveau : retour à la normale.
5. **Appui long (2 s)** : recalibration.

Le port série (115200 bauds) envoie une ligne CSV par mesure (`real_mA`, `meter_mA`, `ref_mA`,
`floor_mA`, `alarm`). Elle peut être tracée avec le traceur série de l'IDE Arduino.

## Fichiers

| Fichier | Rôle |
|---|---|
| `ml/zenodo_dc.py` | chargement du moteur DC réel (Zenodo), ramené à 10 Hz comme l'INA219 |
| `ml/sim.py` | simulateur physique de moteurs variés |
| `ml/sgcc.py` | validation sur 42 372 clients réels (SGCC) |
| `ml/eval_bench.py` | test final sur les enregistrements du banc |
| `ml/features.py` | les 6 features (tension relative à la calibration, temps depuis la mise sous tension) et la calibration |
| `ml/train.py` | entraînement des 2 modèles, choix du seuil sur la validation, évaluation sur le test, export |
| `ml/export_c.py` | conversion des arbres XGBoost en tableaux C (stockés en flash) |
| `ml/verify_c.py`, `firmware/host_test/` | test d'équivalence Python ↔ C++ |
| `firmware/sypen_meter/` | sketch de démo, détecteur (`sypen_detector.h`), modèle généré (`sypen_model.h`) |
| `firmware/logger/` | sketch d'enregistrement des vraies données |
