# Étape 10 : règle de hauteur pour MusicGen (odeur fraîche → aigu, chaude → grave)

*21 décembre 2026. Code : `code/generation/` (`loao.py`, `generer.py`, `analyse.py`, `lance.sh`, `demo.sh`) et la
règle dans `code/modele/requete.py`. Résultats : `resultats/generation_hauteur/` (json, csv, logs, figure
`hauteur_generee.png`). Démo régénérée : `demo/generations/` (anciens fichiers dans `demo/generations/avant_10/`).
Les 372 extraits de l'évaluation restent sur deepeirb (`resultats/generation_hauteur/wav/`). Rien n'a été poussé
sur HF.*

**En bref**

- **Test agrégé (20 arômes, LOAO strict)** : le score frais–chaud calculé depuis le **texte** de l'arôme suit la
  hauteur moyenne réelle de ses 14 improvisations : ρ = 0,42 (p = 0,036) sur l'audio rendu, 0,38 (p = 0,048) sur
  le MIDI. Repère humain (panel, oracle) : 0,58 et 0,63. La tête apprise de l'étape 9 ne fait que 0,02.
  **C'est un résultat sur les moyennes par arôme, pas par improvisation** : pour une improvisation seule, rien ne
  marche (étapes 8–9).
- **Génération** : la hauteur moyenne des extraits MusicGen par arôme suit le frais/chaud du panel. Sans règle,
  ρ = −0,38 (p = 0,09). Avec la règle retenue, ρ = −0,52 (p = 0,02). Chez les humains (audio rendu), ρ = −0,58.
- **Hors Mesz (10 requêtes)** : avec la règle retenue, les requêtes fraîches sortent plus aiguës que les chaudes,
  de +22,8 demi-tons en moyenne (p = 0,03). Sans règle, c'est l'inverse : −6,2 demi-tons.
- **Formulation retenue : la « forte »**, c'est-à-dire registre + instruments. La formulation simple
  (« high-pitched, bright, light, airy ») ne change presque rien hors Mesz. La règle est intégrée par défaut dans
  `requete.py`, avec `--sans_regle_hauteur` pour comparer. Tests de la démo : 0 échec. Les 4 exemples ont été
  régénérés.

## Pourquoi

Les étapes 8 et 9 ont montré deux choses. Retrouver l'arôme d'**une** improvisation de Mesz est impossible : le
style du pianiste domine, même avec les descripteurs et même avec l'oracle. En revanche, deux liens existent au
niveau des **moyennes par arôme** :

- plus l'odeur est fraîche, plus le jeu est aigu (hauteur contre Fresco-Cálido : ρ = −0,63 sur le MIDI, −0,58 sur
  l'audio rendu) ;
- les familles prédites depuis le texte de l'arôme suivent le panel (Fresh −0,59, Floral 0,73, Spicy 0,78).

On se sert donc de ce lien appris des humains là où il compte pour la démo : la **génération**. Le registre
demandé à MusicGen suit le caractère frais ou chaud de l'odeur, prédit par le modèle.

## 1. Test au niveau arôme, LOAO strict (`loao.py`)

**Prédicteurs.** Ils sont orientés pour que « + » veuille dire « plus frais », donc « attendu plus aigu ».

- **`regle`** : le score de `requete.py`, Σ logits (Fresh, Citrus, Green, Aquatic) − Σ logits (Woody, Oriental,
  Gourmand, Resinous, Smoky, Leathery), prédits depuis `sensory: <nom anglais>`. Il est standardisé sur les
  59 769 odeurs de `vecteurs_odeurs.npz`. **Aucun paramètre n'est appris sur Mesz** : le LOAO est strict par
  construction.
- **`fresh`** : le logit Fresh seul.
- **`ridge_z`** : frais/chaud du panel prédit depuis z par une ridge entraînée sur les 19 autres arômes.
- **`tete_desc`** : la hauteur prédite par la tête `chaud_texte` de l'étape 9 (LOAO).
- **`panel`** : −Fresco-Cálido. C'est l'**oracle humain**, donné comme repère seulement.

**Cible** : la hauteur moyenne des 14 improvisations de chaque arôme, en piptrack sur l'audio rendu, ou en MIDI.

**Mesures**

- Spearman sur les 20 arômes, avec un p unilatéral par permutation (10 000).
- Appariement des 20 moyennes par rangs : S[a, j] = −|rang(prédit_a) − rang(vrai_j)|. On regarde le rang de
  l'arôme parmi les 20 (le hasard donne 10,5), avec un p par permutation.

| prédicteur | ρ hauteur audio (p) | rang d'appariement (p) | ρ hauteur MIDI (p) | rang MIDI (p) |
|---|---|---|---|---|
| **`regle`** (retenu pour la démo) | **0,42 (0,036)** | 8,85 (0,10) | **0,38 (0,048)** | 9,18 (0,14) |
| `fresh` | 0,30 (0,10) | 9,40 (0,19) | 0,29 (0,11) | 9,35 (0,18) |
| `ridge_z` (LOAO) | 0,19 (0,20) | 10,00 (0,34) | 0,27 (0,12) | 9,03 (0,12) |
| `tete_desc` (étape 9, LOAO) | 0,02 (0,46) | 10,03 (0,34) | 0,11 (0,32) | 9,97 (0,34) |
| panel (**oracle**) | 0,58 (0,005) | 8,15 (0,03) | 0,63 (0,002) | 7,75 (0,01) |

**Lecture**

- Le score à base de familles, sans rien apprendre sur Mesz, retrouve environ 70 % de la corrélation humaine.
- Le score `regle` contre le frais du panel donne ρ = 0,69.
- Les têtes apprises sur 19 points font moins bien, car elles rétrécissent trop leurs prédictions.
- La règle utilise donc le **score familles**, pas `tete_desc.npz`.
- Il s'agit d'une tendance sur **20 moyennes**. L'appariement par rang ne dépasse pas le hasard de façon
  significative (8,85, p = 0,10). C'est un résultat agrégé, pas une capacité à reconnaître une improvisation.

## 2. La règle dans `requete.py`

- **Constantes** : `FRAIS`, `CHAUD`, `MOTS_HAUTEUR`, `SEUIL_HAUTEUR = 0.5`.
- **Fonctions** : `score_frais(logit_c, logits_odeurs, fam)` et `mots_hauteur(score)`.
- **Application** : seulement avec `--generer`, pour une requête odeur (texte, SMILES, id d'odeur ; pas `--audio`)
  et quand `--prompt` n'est pas donné.
- **Seuils** : un score > +0,5 ajoute les mots « frais », un score < −0,5 ajoute les mots « chaud ». Entre les
  deux, rien n'est ajouté. Le score et les mots ajoutés sont affichés.
- **Option** : `--sans_regle_hauteur` donne le prompt d'avant.
- Le reste de la démo (voisins, c, décodeurs) n'a pas changé.
- **Mots retenus**, c'est la formulation « forte » (voir le §3) :
  - frais → `very high register, flute, celesta, glockenspiel, high-pitched, bright, airy` ;
  - chaud → `bass register, cello, double bass, low-pitched, deep, dark`.

## 3. Vérification de bout en bout (`generer.py`, `analyse.py`)

**Protocole**

- **Requêtes**
  - Les 20 arômes Mesz, en requête `sensory: <nom anglais>`.
  - 11 requêtes hors Mesz. Leur classe a été fixée **a priori**, pas par le score :
    - fraîches : agrumes frais, menthe ; ocean breeze ; lemon zest, green grass ; sea salt, cucumber, fresh ;
      eucalyptus, cold mint, ice ;
    - chaudes : fumée, cuir, bois brûlé ; oud, ambre ; incense, myrrh, dark resin ; tobacco, leather, smoke ;
      cinnamon, honey, warm amber ;
    - neutre : rose et vanille, doux.
- **Prompt de base** : on exécute `requete.py` tel quel (runpy) pour obtenir les voisins musique, puis
  `faire_prompt`. Quatre variantes en dérivent :
  - `sans` ;
  - `regle` : « high-pitched, bright, light, airy » / « low-pitched, deep, warm, dark » ;
  - `registre` : « very high register, high-pitched, bright, airy » / « bass register, low-pitched, deep, dark » ;
  - `forte` : registre + instruments.
- **Génération** : 3 extraits de 8 s par variante, avec MusicGen-small (fp16, guidance 3). Il y a une graine par
  requête, la même pour toutes les variantes. Au total : 372 extraits, environ 1 s par extrait en lot de 3, sur
  une carte.
- **Mesures** : la hauteur (`hauteur_midi`, piptrack) et le centroïde de `audio_desc.py` (env `desc`). On fait la
  moyenne par requête et par variante.
- **Panel Mesz** : il n'est lu **que dans `analyse.py`**, pour l'évaluation. Il n'entre jamais dans le prompt.
- **Arômes neutres** : 7 arômes sur 20 tombent en zone neutre (|score| < 0,5) : cedar, vanilla, rosemary,
  sandalwood, mint, lavender et peach. Leur prompt est le même dans toutes les variantes, donc leurs extraits sont
  identiques.

**Mesz : hauteur générée moyenne par arôme contre Fresco-Cálido du panel** (n = 20, p bilatéral par permutation).
Repère humain : −0,58 sur l'audio rendu, −0,63 sur le MIDI.

| variante | ρ hauteur (p) | ρ centroïde (p) | effet propre : ρ(hauteur variante − sans, score) (p) |
|---|---|---|---|
| sans règle | −0,38 (0,09) | +0,14 (0,55) | — |
| `regle` (simple) | −0,49 (0,03) | −0,09 (0,71) | 0,42 (0,07) |
| `registre` | −0,52 (0,02) | −0,01 (0,96) | 0,62 (0,004) |
| **`forte`** (retenue) | **−0,52 (0,02)** | −0,31 (0,17) | **0,75 (0,0002)** |

**Hors Mesz : hauteur moyenne (MIDI) des 5 requêtes fraîches contre les 5 chaudes** (Mann-Whitney unilatéral sur
les moyennes par requête)

| variante | fraîches | chaudes | écart | p | ρ(score, hauteur), 11 requêtes |
|---|---|---|---|---|---|
| sans règle | 52,9 | 59,1 | −6,2 | 0,85 | −0,35 |
| `regle` | 49,6 | 47,6 | +2,0 | 0,27 | 0,10 |
| `registre` | 47,0 | 45,1 | +1,8 | 0,27 | −0,02 |
| **`forte`** | **72,7** | **50,0** | **+22,8** | **0,03** | 0,53 |

Figure : `resultats/generation_hauteur/hauteur_generee.png`. Elle montre 4 panneaux (hauteur générée contre
frais/chaud du panel, un panneau par variante).

**Lecture**

- **Sans règle**, la musique générée suit déjà un peu la correspondance humaine sur Mesz (−0,38, n.s.). Les
  voisins musique apportent des tags comme « flute, whistling » pour mint, ou « water sound, bell » pour lemon.
  Hors Mesz en revanche, c'est l'inverse : les requêtes chaudes donnent du metal ou de l'ambiant aigu.
- **La règle simple** améliore un peu Mesz (−0,49), mais son effet propre n'est pas significatif (p = 0,07).
  Hors Mesz, elle ne sépare pas frais et chaud (+2 demi-tons). MusicGen tient peu compte de « high-pitched » au
  milieu d'une liste de genres.
- **La formulation `registre`** a un effet propre net sur Mesz (0,62), mais toujours rien hors Mesz.
- **La formulation `forte`** est la seule qui marche sur les deux contrôles. Sur Mesz, ρ = −0,52, presque le
  niveau humain (−0,58). Son effet propre est fort (0,75). Hors Mesz, l'écart est de +23 demi-tons. Les
  instruments (flûte, célesta contre violoncelle, contrebasse) fixent le registre beaucoup plus sûrement que des
  adjectifs.
- **Décision** : on garde `forte`. C'est la plus simple des formulations qui passe **les deux** contrôles.
- Le centroïde suit moins : −0,31, n.s. Les instruments graves restent dans des productions brillantes (batterie,
  guitares).

## 4. Démo

- **Tests** : `tests_demo.sh` a été relancé sur deepeirb (env `odeur`, `HF_HOME` sur `hf_cache`). Résultat :
  **0 échec**, avec les 14 lancements et les 7 vérifications de sens (`demo/tests.log`).
- **Exemples** : les 4 exemples ont été régénérés (`--generer --duree 10`, environ 4 s chacun). Les anciens sont
  dans `generations/avant_10/` (y compris `test_agrumes.wav`).

| exemple | score frais–chaud | mots ajoutés |
|---|---|---|
| agrumes frais, menthe | +1,60 | frais (flute, celesta…) |
| fumée, cuir, bois brûlé | −1,45 | chaud (cello, double bass…) |
| rose et vanille, doux | −0,78 | chaud |
| vanilline (SMILES) | −1,01 | chaud |

Rose + vanille et la vanilline tombent du côté chaud. Ça va dans le sens du panel, où la vanille est l'arôme le
plus chaud après le chocolat.

## Limites

- **Agrégé seulement.** Tous les résultats portent sur des moyennes (20 arômes, ou 10 requêtes) de 3 extraits de
  8 s. Pour un extrait seul, la règle n'est pas garantie, car la variance de MusicGen est grande.
- **Choix de la formulation.** La formulation a été choisie au vu de ces mêmes tests (Mesz et hors Mesz) : les
  chiffres de `forte` sont légèrement optimistes. Les p ne sont pas corrigés (4 variantes).
- **Hors Mesz** : 5 requêtes contre 5, avec des classes fixées par moi.
- **Mesure de hauteur.** `piptrack` donne le pic spectral le plus fort entre 50 Hz et 2 kHz, pas une vraie f0.
  Sur de la musique produite (batterie, basse), c'est une mesure grossière du registre.
- **Prompts contradictoires.** Les mots d'instruments peuvent contredire les tags des voisins (« metal, distortion
  guitar … cello, double bass »). MusicGen fait un compromis, et le timbre change autant que le registre. La règle
  pousse donc vers certains instruments, pas seulement vers une hauteur.
- **Zone neutre.** Le seuil de ±0,5 est arbitraire. Des arômes très marqués pour le panel tombent en zone neutre :
  vanilla (le plus chaud après le chocolat), rosemary et mint (les plus frais). Le score familles ne les place pas
  assez loin.
- **Répétitions** : une seule graine par requête. Les écarts entre variantes sont appariés, mais ne sont pas
  répliqués sur d'autres graines.

## Fichiers

- **`code/generation/`**
  - `loao.py` : test agrégé.
  - `generer.py` : prompts et génération (variantes `sans`, `regle`, `registre`, `forte`).
  - `analyse.py` : descripteurs, statistiques et figure (env `desc`).
  - `lance.sh` : lancement détaché, qui reprend en sautant les wav existants.
  - `demo.sh` : tests et régénération des 4 exemples.
- **`code/modele/requete.py`** : la règle et `--sans_regle_hauteur`.
- **`resultats/generation_hauteur/`**
  - Résultats : `loao.json`, `resultats.json` (version finale), `resultats_passage1.json` (sans `registre`),
    `hors_mesz.csv`, `descripteurs.csv` (par extrait), `requetes.json` (scores et prompts),
    `hauteur_generee.png`.
  - Logs : `loao.log`, `generer*.log`, `analyse*.log`, `requetes.log`, `tests_demo.log`, `demo*.log`.
  - **À ne pas pousser sur HF** (données Mesz agrégées par arôme) : `mesz_par_arome_NE_PAS_POUSSER.csv` et
    `mesz_generation_par_arome_NE_PAS_POUSSER.csv`.
- **`demo/generations/`** : les 4 nouveaux exemples et `test_agrumes.wav`, plus `avant_10/`.
- **Rapatriement** : code, résultats, wav et `demo/tests.log`, vérifiés par md5 (39 fichiers, tous identiques).

## Relancer (sur deepeirb, depuis `code/generation/`)

- `setsid nohup bash lance.sh > /dev/null 2>&1 < /dev/null &` : environ 10 min. Il saute `loao.py` si
  `loao.json` existe et les wav déjà générés.
- `setsid nohup bash demo.sh > /dev/null 2>&1 < /dev/null &` : environ 5 min.
