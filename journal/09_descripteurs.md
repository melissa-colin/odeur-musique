# Étape 9 : branche « descripteurs musicaux » (registre, densité, volume, brillance)

*21 décembre 2026. Code : `code/descripteurs/` (`audio_desc.py`, `tete.py`, `lance.sh`, `tete.sh`). Résultats :
`resultats/descripteurs/` (json, csv, figures, logs). Fichiers créés : `demo/musiques_desc.npy`,
`modele_final/tete_desc.npz`. Données Mesz par improvisation (`data/mesz/desc.csv`) et pubs
(`data/pubs_parfums/desc.csv`) : sur deepeirb seulement. Rien n'a été poussé sur HF.*

**En bref** : les descripteurs audio suivent bien le MIDI (hauteur piptrack / hauteur MIDI ρ = 0,85 ; onsets /
notes par seconde ρ = 0,65) et leurs moyennes par arôme suivent l'axe frais/chaud du panel (hauteur ρ = −0,58,
centroïde −0,54, comme l'article). Mais **prédire ces descripteurs depuis le texte de l'odeur ne marche presque
pas** sur 20 arômes en leave-one-aroma-out (LOAO) : meilleure variante valide (`chaud_texte`), rang moyen 10,02 /20
(étape 8 : 10,28 ; hasard 10,5 ; p = 0,06), top-1 0,043, top-3 0,154 : non significatif, et un gain qui se perd
dès qu'on combine avec le cosinus. Le **score combiné** fait **moins bien** que l'existant sur Mesz (11,3) et sur
les pubs (rang médian 48,0 contre 42,5 ; hasard 47,5). **Décision : rien n'est intégré dans la démo**
(`requete.py` inchangé, pas de régénération des wav). Les fichiers produits restent disponibles pour la suite.

## Pourquoi

L'étape 8 a montré que le lien odeur → musique de Mesz et al. passe par des traits simples (registre, densité),
que CLAP écrase. Idée : une petite branche à côté de z, qui prédit depuis l'odeur quelques descripteurs audio, et
reclasse les musiques voisines par la distance à ces descripteurs prédits.

## 1. Descripteurs audio (`audio_desc.py`, env conda `desc`)

- **Env** : `odeur` n'a ni librosa ni numba (et numba risquait de toucher à numpy 2.4) : nouvel env
  `desc` (conda-forge : python 3.11, librosa 0.11, scikit-learn, pandas, ffmpeg, matplotlib). `odeur` intact.
- **Extraits** : comme CLAP. 48 kHz mono décodé par ffmpeg, extraits de 10 s. Mesz et pubs : jusqu'à 6 extraits
  répartis sur le morceau (`prepare_eval`) ; démo : 1 extrait (comme le train : milieu, ou 1re légende pour JMC).
  Moyenne sur les extraits.
- **6 nombres** (STFT 2048 / hop 512 ; trames à moins de −60 dB du max ignorées pour les moyennes spectrales) :
  `log_centroide`, `onsets_par_s` (`onset_detect`), `rms_db` (RMS moyen en dB), `log_rolloff` (85 %),
  `log_largeur` (bande passante spectrale), `hauteur_midi` (à chaque trame, le pic `piptrack` le plus fort entre
  50 Hz et 2 kHz ; moyenne en MIDI pondérée par la magnitude ; pas de pyin).
- **Calcul** (16 processus, `nice -n 19`, 1 fil chacun) : Mesz 280/280 (~1 min), pubs 99/99, **démo
  49 404 / 49 409 en 21 min** (sous la limite de 45 min : tout est fait ; 5 fichiers illisibles → NaN).

**Vérification sur Mesz** (Spearman, 280 improvisations, rendu piano) :

| descripteur audio | statistique MIDI | ρ |
|---|---|---|
| hauteur_midi (piptrack) | hauteur moyenne MIDI | **0,854** |
| log_centroide | hauteur moyenne MIDI | 0,624 |
| log_rolloff | hauteur moyenne MIDI | 0,581 |
| onsets_par_s | notes par seconde | **0,650** |
| onsets_par_s | nombre de notes | 0,590 |
| rms_db | vélocité moyenne | 0,457 |

Moyennes par arôme (n = 20) contre Fresco-Cálido du panel : hauteur_midi −0,58 (p 0,008), log_centroide −0,54
(p 0,014), log_rolloff −0,53, log_largeur −0,48, rms_db +0,46, onsets −0,11. Le signal de l'article (plus frais =
plus aigu ; MIDI ρ = −0,63) passe donc bien dans des descripteurs **audio** simples.

## 2. Tête odeur → descripteurs (`tete.py`, env `odeur`)

- **Cible** : les 6 descripteurs standardisés sur les 280 improvisations, moyennés par arôme (20 × 6).
- **Entrées** (variantes) : `z` = z texte « sensory: <nom> » du modèle final (centré par la moyenne des matières,
  normalisé, comme l'étape 8) ; `c` = logit Fresh + V + A prédits depuis le texte ; `fresh` = logit Fresh seul ;
  `chaud_texte` = note frais/chaud du panel **prédite depuis z** (ridge sur les arômes d'entraînement ; pour
  l'entraînement de la 2e étape, prédictions LOO internes) ; `chaud_panel` = note du panel de l'arôme lui-même :
  **oracle**, pas disponible pour une nouvelle odeur, donné comme repère seulement.
  Repère : le logit Fresh du texte suit Fresco-Cálido du panel, ρ = −0,59 (p 0,006).
- **Modèle** : ridge (forme duale, entrées standardisées), α ∈ {0,01 … 100} choisi par LOO interne **sur les
  arômes d'entraînement seulement**.
- **Validation LOAO stricte** : pour l'arôme tenu à part, ses descripteurs sont prédits depuis son texte par une
  tête qui ne l'a pas vu ; chaque autre arôme est aussi prédit par sa propre tête LOAO (plein LOAO). Pour chaque
  improvisation, on classe les 20 arômes par la distance euclidienne entre ses descripteurs et les descripteurs
  prédits. Contrôle encore plus strict (« L2O ») : quand on classe une improvisation de l'arôme a, la prédiction
  de chaque concurrent j vient d'une tête qui n'a vu ni a ni j. Permutations comme l'étape 8 (10 000).

**Piège trouvé : l'intercept en LOAO.** Avec un intercept appris, la moyenne des 19 arômes d'entraînement vaut
−y_a/19 : comme la ridge rétrécit fort (n = 19), la prédiction est **anti-corrélée** à la vérité (ρ jusqu'à −0,75
pour les onsets) et les rangs sont pires que le hasard (11,0–11,6 ; `tete_v1_intercept.log`). Correction :
**pas d'intercept appris**, la référence est la moyenne de toutes les musiques (0 après standardisation, sans
étiquette, connue pour toute collection de musiques). Lignes « intercept appris » gardées dans `mesz_loao.csv`.
Limite : la standardisation utilise les 280 improvisations, dont celles de l'arôme tenu à part (sans étiquette).

**Résultats Mesz, LOAO, sans intercept appris, 6 descripteurs bruts** (hasard : 10,5 / 0,05 / 0,15) :

| entrée de la tête | rang moyen | top-1 | top-3 | p rang | rang moyen, L2O strict (p) | ρ hauteur prédite / vraie (par arôme) |
|---|---|---|---|---|---|---|
| étape 8 : cosinus z (a) | 10,28 | 0,039 | 0,150 | 0,06 | — | — |
| `z` | 10,78 | 0,061 | 0,136 | 0,84 | 10,93 (0,93) | −0,18 |
| `c` | 10,43 | 0,046 | 0,136 | 0,41 | 9,99 (0,05) | 0,27 |
| `fresh` | 10,39 | 0,036 | 0,150 | 0,36 | 9,93 (0,03) | 0,14 |
| **`chaud_texte`** (retenue) | **10,02** | 0,043 | 0,154 | 0,06 | 9,70 (0,006) | 0,02 |
| `chaud_panel` (**oracle**) | 9,88 | 0,032 | 0,164 | 0,02 | 9,77 (0,009) | **0,53** |

(« pianiste retiré » : même chose en retirant de chaque improvisation la moyenne de son pianiste ; pas mieux,
dans `mesz_loao.csv`.) La variante retenue est la meilleure au rang moyen en plein LOAO parmi les 4 valides :
c'est une sélection sur Mesz, donc légèrement optimiste.

**Lecture.**

- Gain au rang moyen (10,28 → 10,02) **non significatif** (p = 0,06) et top-1/top-3 au niveau du hasard.
  En L2O, les p sont plus bas (0,006 pour `chaud_texte`), mais ce contrôle donne aux concurrents des têtes
  entraînées sur 18 arômes : je ne m'appuie pas dessus.
- **Même l'oracle** (vraie note frais/chaud du panel) ne fait que 9,88 : c'est le plafond de cette approche. Il
  prédit bien la hauteur par arôme (ρ = 0,53, figure `predit_vs_vrai_oracle.png`), mais une improvisation seule
  est trop dominée par le style du pianiste (cf. étape 8 : même un plus proche centroïde MIDI fait 10,19).
- Depuis le **texte**, la chaîne texte → frais/chaud (ρ ≈ 0,6) → hauteur (ρ ≈ 0,6) ne laisse presque plus rien
  avec 19 points : la hauteur prédite ne suit plus la vraie (ρ 0,02–0,27). Figure : `predit_vs_vrai.png`
  (prédictions très rétrécies vers 0).

## 3. Score combiné odeur → musique

`score = cos(z_odeur, z_musique) − β · ‖d_musique − tête(odeur)‖` (descripteurs standardisés). β ∈ {0 … 3}
choisi sur Mesz en LOAO (sur les 19 autres arômes, appliqué au 20e), puis β final sur les 280.

| | Mesz LOAO : rang moyen / top-1 / top-3 | pubs : rang médian /94 (centile, p perm.) |
|---|---|---|
| hasard | 10,5 / 0,05 / 0,15 | 47,5 |
| existant : cos z | 10,28 / 0,039 / 0,150 | **42,5** (0,450 ; p 0,04) |
| V/A seule (étape 7) | — | **40,5** (0,437 ; p 0,01) |
| descripteurs seuls (`chaud_texte`) | 10,02 / 0,043 / 0,154 | 47,5 (0,494 ; p 0,48) |
| **combiné, β = 3** (choisi sur Mesz, retenu) | 11,30 / 0,025 / 0,104 | **48,0** (0,493 ; p 0,11) |

- Sur Mesz, β choisi pli par pli est soit 0 soit 3 (instable) ; le combiné est **pire** que chaque terme seul.
- Sur les pubs, sans retouche : **pire** que l'existant, au niveau du hasard. Pour information (β non choisi
  ici) : β ≤ 0,1 laisse le rang médian à 42–44, β ≥ 0,2 le dégrade (48–48,5) : les descripteurs n'apportent rien
  sur des chansons de pubs, où genre, voix et production dominent.
- Côté pubs, entrée de la tête : fiche du parfum centrée par la moyenne des **parfums** (comme `requete.py`), alors
  que la tête est apprise sur des noms d'arômes centrés par la moyenne des matières : décalage de domaine.

## 4. Intégration dans la démo : **non**

Critère fixé avant : au moins un des deux tests meilleur que le hasard **et** que l'existant, sans dégrader
l'autre. Le score combiné dégrade les deux. Donc : `requete.py` **inchangé** (pas d'option `--descripteurs`,
pas de mots « high-pitched / sparse / soft » dans le prompt MusicGen), `tests_demo.sh` pas relancé (rien n'a
changé), les 4 wav d'exemple **pas régénérés** (`generations/avant_09/` pas créé).

Fichiers gardés pour une suite éventuelle : `demo/musiques_desc.npy` (49 409 × 6, ordre de `musiques.npz`, NaN
pour 5 musiques, valeurs brutes non standardisées) et `modele_final/tete_desc.npz` (tête `chaud_texte` apprise sur
les 20 arômes, β = 3, sans intercept ; paramètres `*_1` = z → chaud, `*_2` = chaud → descripteurs). **Ils ne sont
lus par aucun code de la démo.**

## Limites

- 20 arômes : toute tête apprise est très instable ; le choix de la variante et de β est fait sur ces mêmes
  20 arômes.
- Rendu piano synthétique (Salamander) : `rms_db` dépend surtout de la normalisation à −1 dB et de la vélocité ;
  `onsets_par_s` est bruité par la pédale et les accords.
- `piptrack` donne la hauteur du pic le plus fort, pas une vraie f0 (harmoniques) ; suffisant ici (ρ 0,85 avec
  le MIDI).
- Figure oracle : l'axe y dit « prédit depuis le texte » alors qu'il s'agit de la note du panel (titre correct).

## Ce qui reste / pistes (rien ne tourne sur deepeirb)

- Prior **sans apprentissage** : classer par le signe attendu (frais → plus aigu) avec le logit Fresh du texte,
  au niveau des moyennes par arôme (corrélation, pas rang par improvisation), pour savoir si la chaîne
  texte → frais → registre passe sans ajustement.
- Mots du prompt MusicGen (« high-pitched / sparse / soft ») : la tête oracle n'existe pas pour une nouvelle
  odeur, et avec `chaud_texte` les prédictions sont trop proches de 0 pour donner des mots fiables. Pas fait.
- Relancer (sur deepeirb, depuis `code/descripteurs/`) :
  - descripteurs : `bash lance.sh` (≈ 25 min ; `audio_desc.py demo` reprend où il s'est arrêté si
    `musiques_desc.npy` existe) ;
  - tête et tests : `bash tete.sh` (≈ 8 min, une carte, `HF_HOME=/data1/mcolin006/odeur-musique/hf_cache`) ;
  - à lancer détaché : `setsid nohup bash tete.sh > /dev/null 2>&1 < /dev/null &`.

## Fichiers

- `code/descripteurs/` : `audio_desc.py` (mesz, pubs, demo, essai), `tete.py`, `lance.sh`, `tete.sh`.
- `resultats/descripteurs/` : `resultats.json` (vérification, toutes les lignes LOAO, combiné, pubs, retenu),
  `mesz_loao.csv`, `mesz_par_arome.csv` (vrai / prédit par arôme : **données Mesz agrégées, ne pas pousser sur
  HF**), `predit_vs_vrai.png`, `predit_vs_vrai_oracle.png`, `tete.log` (version finale), `tete_v1_intercept.log`,
  `tete_v2_sans_fresh.log`, `audio_desc_{mesz,pubs,demo}.log`.
- Rapatriement vérifié par md5 (code entier, `resultats/descripteurs/`, `musiques_desc.npy`, `tete_desc.npz`).
