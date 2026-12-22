# Étape 14 — Le modèle v2 : un seul tronc, rien de gelé, des décodeurs génératifs

*22 décembre 2026. Code : `projet/code/v2/` (`modele.py`, `donnees.py`, `entrainer.py`, `evaluer.py`, `demo.py`,
`lance.sh`). À lancer sur deepeirb : `/data1/mcolin006/odeur-musique/resultats/v2/base/`, suivi dans
`/data1/mcolin006/odeur-musique/envoi_v2/`.*

## Quoi

La v1 apprenait de petits réseaux au-dessus de trois encodeurs **gelés**, et ses « décodeurs » reconstruisaient
un vecteur (CLAP, bge, Morgan) : rien n'était vraiment généré depuis `z`. Les extraits de musique de la démo
venaient d'un **prompt écrit à la main** à partir de `c`, pas de `z`. La v2 enlève ces deux béquilles :

- **plus rien de gelé** : CLAP et bge sont affinés, les molécules passent par un réseau de graphe appris de zéro ;
- **un seul tronc commun** partagé par les trois modalités, au lieu de trois projecteurs séparés ;
- **trois décodeurs génératifs** branchés sur `z` : MusicGen (jetons audio EnCodec), un petit modèle de langage
  (la fiche d'odeur, mot à mot), un GRU (le SMILES, caractère par caractère).

Décision de Melissa du 22 décembre : **la v2 est le seul modèle du projet**. Il n'y a donc pas de comparaison
v1/v2 à produire et pas de référence gelée ; les mesures de la v1 sont gardées à l'identique uniquement parce
qu'elles restent les bonnes mesures, pas pour comparer.

## L'architecture

```
 audio 10 s ---> CLAP (affiné) ----------> entree[audio] 512->768 --\
 texte ---------> bge (affiné) -----------> entree[texte] 768->768 ---> TRONC COMMUN ---> z
 molécule ------> réseau de graphe --------> entree[mol]   256->768 --/   4 blocs, 768      512
                  (appris de zéro)                                                      normalisé
                                                                                            |
        /-----------------------------------------------------------------------------------+
        |
        +--> AdaptateurMusique -> MusicGen (cross-attention affinée) -> jetons EnCodec -> audio
        +--> préfixe (8 vecteurs) -> distilgpt2 (dernier bloc affiné) -> jetons -------> fiche
        +--> GRU (appris de zéro) ------------------------------------------------------> SMILES
        +--> c : 21 familles + valence + arousal --> z'    (perte : lambda * ||z - z'||^2)
```

### Les encodeurs

| modalité | encodeur | sortie | état |
|---|---|---|---|
| audio | CLAP `laion/larger_clap_general`, 10 s à 48 kHz | 512 | **entraîné** (la tour texte de CLAP, inutile, est gelée) |
| texte | `BAAI/bge-base-en-v1.5`, vecteur CLS | 768 | **entraîné** |
| molécule | réseau de graphe maison | 256 | **appris de zéro** |

Chaque sortie est normalisée (même échelle pour les trois), passe par une **petite couche d'entrée** propre à la
modalité (un simple `Linear` vers 768, les encodeurs ne sortant pas la même taille), puis par le **tronc commun** :
4 blocs résiduels pré-LN de dimension 768 (couche cachée 3 072), partagés par toutes les modalités. Une dernière
couche donne `z` (512), normalisé comme en v1.

### Le réseau de graphe des molécules

L'empreinte de Morgan n'est pas un réseau : elle ne peut pas s'affiner. Elle est remplacée par un **message
passing écrit à la main** (torch seul, aucune dépendance nouvelle : pas de torch-geometric) ; RDKit ne sert plus
qu'à **lire** le graphe.

- **atome** (29 nombres) : numéro atomique parmi C, N, O, F, P, S, Cl, Br, I (+ « autre »), degré, charge
  formelle, aromaticité, nombre d'hydrogènes, appartenance à un cycle ;
- **liaison** (6 nombres) : simple / double / triple / aromatique, conjuguée, dans un cycle ;
- **3 couches** : chaque atome reçoit `GELU(W·[h_i, h_j, liaison])` sommé sur ses voisins, puis une mise à jour
  résiduelle avec LayerNorm. Le graphe est non orienté : chaque liaison donne deux arêtes.
- **lecture** : moyenne et maximum sur les atomes, concaténés, puis une couche vers 256.
- Les molécules d'un lot sont empilées dans un seul grand graphe (un vecteur `lot` dit de quelle molécule vient
  chaque atome) : pas besoin de padding, tout se fait avec `index_add_` et `index_reduce_`.

### Les décodeurs (importés de `code/decodeurs/`)

On réutilise les classes et les pertes des deux autres sessions, sans les réécrire :

| décodeur | classe importée | perte | ce qui s'affine |
|---|---|---|---|
| musique | `musique.AdaptateurMusique` | `perte_musicgen(z, codes)` : entropie croisée des jetons EnCodec | la couche `z → 8×768` **et la cross-attention de MusicGen** |
| texte | `texte.DecodeurTexte` | `perte_texte(z, jetons)` : entropie croisée de distilgpt2 | le préfixe (`z → 8` embeddings) **et le dernier bloc + la norme finale du LM** |
| molécule | `molecule.DecodeurSmiles` | `perte_smiles(z, caractères)` | tout (GRU appris de zéro) |

**Affinage léger : pourquoi pas LoRA.** LoRA demanderait `peft`, une dépendance de plus à installer dans l'env
`odeur`, et un fichier de plus à comprendre. Dégeler quelques couches choisies fait le même travail et tient en
dix lignes (`Modele.affiner_leger`). On ne dégèle **que là où notre conditionnement entre** :

- MusicGen : la **cross-attention** du décodeur, c'est-à-dire exactement les couches qui lisent
  `encoder_hidden_states`, donc `z`. Tout le reste (self-attention, MLP, EnCodec) reste gelé : le modèle garde
  son métier de générateur de musique et apprend seulement à écouter notre conditionnement.
- distilgpt2 : il n'a **pas** de cross-attention (le préfixe entre par les embeddings). On dégèle son dernier
  bloc et la normalisation finale ; les couches du bas, qui portent la langue, ne bougent pas.

Au total : **317 M de paramètres entraînés sur 1 003 M** (le reste est gelé : EnCodec, le T5 de MusicGen, les
couches basses du LM, la tour texte de CLAP).

## Les pertes

| perte | sur quoi | poids |
|---|---|---|
| `rec_mus` | `z` de l'audio → jetons EnCodec de **cette** musique | 1 |
| `rec_txt` | `z` du texte → **ce** texte (moyenne des fiches musique, molécule, parfum) | 1 |
| `rec_mol` | `z` du graphe → **ce** SMILES | 1 |
| `croise` | texte de la musique → son audio ; audio → son texte ; texte de la molécule → son SMILES ; molécule → son texte (moyenne des 4) | 0 → 1 (échauffement) |
| `nce_mus`, `nce_mol` | InfoNCE symétrique sur les vraies paires, température apprise | 1 |
| `fam` | BCE multi-label sur les 21 familles Parfumo, sur les fiches de parfums | 1 |
| `va` | MSE pondérée sur sigmoïde(c[21:23]) : V/A humaine 1, lexique 0,2 | 1 |
| `ae` | `λ·‖z − z'‖²` | λ = 1 |

**Tout à 1**, comme en v1, et pour la même raison : c'est le choix le plus simple, et les pertes de génération
sont des entropies croisées **par jeton** (de l'ordre de 2 à 7 nats), donc du même ordre que l'InfoNCE. On ne
changera les poids que si `pertes_pas.csv` montre qu'une perte écrase les autres.

**Ordre de convergence (demandé par Melissa, pour avoir quelque chose à montrer tôt).** La reconstruction dans
sa propre modalité pèse 1 dès le premier pas : c'est elle qui donne les sorties montrables (une musique qui
ressemble à la musique d'entrée, une fiche qui ressemble à la fiche). Le **croisé** monte linéairement de 0 à 1
sur les `--echauffement` premiers pas (2 000 par défaut, ≈ 1 h) : tant que `z` est mauvais, décoder dans l'autre
modalité n'apprend rien d'utile et ne fait qu'ajouter du bruit. Les étiquettes, la contrastive et λ‖z−z'‖²
pèsent 1 du début à la fin (elles sont peu coûteuses et structurent `z` tout de suite).

## Les données

`donnees.py` ne lit plus **aucun vecteur précalculé** pour l'audio, le texte et les molécules.

- **Le découpage est exactement celui de la v1** : on relit son cache `resultats/modele/cache/donnees.npz`
  (tirage 90/5/5 sur le sha1 de l'ID, et les ~3 % de doublons audio déjà retirés de val et test). Le fichier
  `final/code/donnees.py` est chargé sous le nom `donnees_v1` (les deux fichiers s'appellent `donnees.py`) et
  **n'est pas modifié**. Rien n'est recalculé : les comparaisons avec l'ancien test restent valables si on en
  veut un jour.
- **Un élément du Dataset est un pas entier**, pas un exemple : c'est le plus simple pour mélanger dans un même
  pas trois sous-lots de tailles différentes (24 musiques, 8 molécules, 16 parfums). Les 8 musiques à **V/A
  humaine** ne forment plus un quatrième sous-lot comme en v1 : elles sont simplement **ajoutées au lot
  musique**, ce qui évite de payer un second passage de CLAP pour elles.
- **Audio** : un seul appel à ffmpeg par musique. Les 10 s à 48 kHz servent au mel de CLAP, et
  `resample_poly(y, 2, 3)` donne les 32 kHz d'EnCodec. Les **jetons EnCodec sont calculés à la volée** dans le
  pas (sans gradient) : pas d'étape hors ligne à maintenir, et EnCodec coûte peu à côté du décodeur de MusicGen.
- Tout le travail CPU (ffmpeg, mel, tokenisation bge et gpt2, lecture du graphe RDKit) se fait dans les
  processus du `DataLoader` (`--processus 8`).

## Coûts mesurés

Mesure locale, env conda `dev`, **sur CPU** : la carte du PC (RTX A500, 4 Go) était occupée à 3,5 Go par le
serveur ollama d'un autre outil pendant toute la session, il restait moins de 150 Mo libres. Le pas GPU n'a donc
**pas** pu être mesuré en local ; `entrainer.py` écrit le pic mémoire dans `pertes_pas.csv` à chaque trace, la
vraie mesure se fera au premier lancement sur deepeirb.

| mesure | valeur |
|---|---|
| paramètres entraînés | **317,5 M sur 1 003 M** (le reste est gelé) |
| un pas complet, lot (2 musiques + 2 molécules + 2 parfums + 1 V/A), T = 60 jetons, **CPU, 8 fils** | 36 à 42 s |
| pertes aux 4 premiers pas (faux jeu) | total 20,14 → 19,95 → 18,55 → 18,68 ; `rec_txt` 7,13 → 6,62 ; `rec_mol` 2,33 → 2,22 ; `nce_mus` 1,19 → 0,89 ; `ae` 1,94 → 1,29 |
| `dernier.pt` (poids entraînés + état AdamW) | **3,8 Go** |
| `epoque<N>.pt` (poids entraînés seuls) | **1,27 Go** |
| écriture d'un point toutes les 20 min | ≈ 3,8 Go, soit quelques dizaines de secondes : 1 à 2 % du temps |
| coûts des décodeurs seuls | mesurés par les deux autres sessions (décodeur musique et décodeurs texte/molécule) |

Les pertes baissent toutes dès les premiers pas, ce qui est le seul but de ce test : il ne dit rien de la
qualité du modèle (4 pas sur 60 fausses musiques).

### Estimation pour une carte de 48 Go

Les deux cartes de deepeirb font 49 140 Mio chacune. Le modèle est **coupé en deux** : encodeurs, tronc, branche
`c`, décodeur texte et décodeur molécule sur la carte 0 ; **MusicGen sur la carte 1** (c'est lui qui prend le
plus de place, et le gradient traverse les cartes tout seul, sans DDP ni code en plus). C'est plus simple que
deux processus en parallèle et ça double la mémoire disponible.

Ce qui occupe la mémoire, en bf16 (autocast) avec AdamW :

- poids gelés : ~2,7 Go (fp32) ; poids entraînés 317 M → 1,3 Go, plus 2,5 Go d'état AdamW ;
- activations : le gros morceau est le décodeur de MusicGen sur 500 jetons × 4 livres de codes, **deux fois par
  pas** (propre et croisé), plus la tour audio de CLAP sur des mels de 1 001 × 64.

Proposition de dimensionnement, à confirmer par le premier `pertes_pas.csv` sur deepeirb :

| | valeur | pourquoi |
|---|---|---|
| lot musique | **24** (+ 8 à V/A humaine) | le double de ce que tiendrait une carte seule, grâce à la coupure en deux |
| lot molécule / parfum | 8 / 16 | les tables sont petites ; au-delà, la branche molécule surapprend (leçon de la v1) |
| `--t_max` | 500 jetons (10 s) | la même durée que l'extrait audio |
| pas par époque | ≈ 377 000 / 24 ≈ **15 700** | une époque = toutes les paires musique une fois |
| temps par pas (estimé) | **1,5 à 2,5 s** | dominé par MusicGen, deux passages avant/arrière |
| une époque | **7 à 11 h** | |
| **3 époques** | **1 à 1,5 jour** par époque, soit **2 à 4 jours** | Melissa accepte plusieurs jours |

On garde `--epoques 3` : la v1 avait besoin d'environ 30 époques, mais ses encodeurs étaient gelés et une époque
durait 4 secondes. Ici chaque époque voit déjà toutes les paires, et les encodeurs pré-entraînés n'ont pas
besoin de beaucoup de passages. Si le temps le permet avant le 13 janvier, il suffit de relancer `lance.sh` avec
`--epoques` plus grand : la reprise se fait toute seule.

## Reprise, points de sauvegarde et suivi

L'entraînement dure des jours, et la soutenance est le **13 janvier** : il faut qu'il y ait toujours quelque
chose de présentable.

- **`dernier.pt`** est écrit toutes les 20 minutes (`--minutes`) et à la fin de chaque époque : modèle,
  optimiseur, époque, pas. Relancer la même commande reprend exactement où on en était (le Dataset est un
  `Subset` qui redémarre au bon pas, la permutation de l'époque ne dépendant que de la graine et du numéro
  d'époque).
- Les points ne contiennent **que les paramètres entraînés** (`Modele.etat`) : sinon chaque fichier ferait
  plusieurs Go de poids gelés recopiés.
- L'écriture est **atomique** (fichier temporaire puis `os.replace`) : `evaluer.py` peut lire `dernier.pt`
  pendant que l'entraînement tourne, et il en fait d'abord une copie.
- `epoque<N>.pt` garde en plus une photo sans optimiseur à chaque fin d'époque.
- **`lance.sh`** lance (ou reprend) l'entraînement, puis **évalue le dernier point toutes les 4 heures** et
  recopie dans `envoi_v2/<nom>/` tout ce qui n'est pas un `.pt` : `pertes.csv`, `pertes_pas.csv`, `config.json`,
  `resultats.json` de chaque évaluation, les journaux, et le dossier `exemples/`. Le suivi se fait donc par le
  dépôt HF, sans SSH.

### Le jeu d'exemples fixe

À chaque évaluation, les **mêmes quatre entrées** sont décodées dans les trois modalités, et les sorties sont
écrites dans `envoi_v2/<nom>/eval_dernier/exemples/` :

1. `sensory: rose and vanilla, soft and sweet` (texte d'odeur)
2. `sensory: fresh citrus, mint, cold and sharp` (texte d'odeur)
3. `O=Cc1ccc(O)c(OC)c1` (vanilline, molécule)
4. `final/demo/exemples/DEAM-10.mp3` (audio)

Pour chacune : un `.wav` de 8 s, une fiche d'odeur écrite, un SMILES (avec sa validité), la valence, l'arousal
et les 3 familles les plus fortes. On voit ainsi l'évolution au fil de l'entraînement, et on a toujours de quoi
montrer même avec un modèle à moitié entraîné.

## L'évaluation

`evaluer.py` refait **exactement les mesures de `final/code/evaluer.py`** — (a) retrouver le texte depuis
l'audio et depuis la molécule, (b) valence/arousal, (c) goût sur trois jeux, (d) Diatonic, (e) Seeing Scent,
(f) 98 paires pub de parfum ↔ chanson, (g) Mesz 2023 — avec les mêmes statistiques, les mêmes doubles centrages,
les mêmes tests de permutation et les mêmes repères de hasard. Seule la façon d'obtenir `z` change : l'audio
d'évaluation, les textes et les molécules sont **relus** et repassés dans les encodeurs affinés, au lieu d'être
lus dans `features/*.npy`.

S'ajoute **(h)**, qui n'existait pas en v1 puisque rien n'était généré :

- **musique** : entropie croisée des jetons EnCodec depuis le `z` de l'audio (reconstruction), depuis le `z` du
  texte (croisé), et un **témoin** où les `z` sont mélangés entre les musiques. Sans ce témoin on ne sait pas si
  le décodeur utilise `z` ou s'il écrit de la musique générique ;
- **texte** : recouvrement des mots (F1) et cosinus bge entre la fiche écrite et la vraie, chacun avec son
  témoin (fiche mal appariée). Le cosinus est calculé avec le bge **gelé** de la v1, pour que la mesure ne
  dépende pas du modèle évalué ;
- **molécule** : part de SMILES valides (RDKit), part de molécules retrouvées exactement, Tanimoto avec la
  molécule attendue et son témoin — depuis le graphe (propre) et depuis le texte (croisé).

## Écarts assumés

1. **Pas de LoRA** pour MusicGen et le LM : on dégèle des couches choisies (voir plus haut). Justifié, pas subi.
2. **`z` d'un fichier d'évaluation** = moyenne des `z` de ses extraits de 10 s, renormalisée. La v1 moyennait
   les vecteurs CLAP *avant* le projecteur. Comme l'encodeur est maintenant une seule chaîne, moyenner à la fin
   est la seule option simple.
3. **Rééchantillonnage 48 → 32 kHz** par `scipy.signal.resample_poly` plutôt que par un second appel à ffmpeg :
   un décodage au lieu de deux, pour une qualité très proche.
4. **Moyenne de centrage de l'audio** calculée sur 2 000 musiques du train (`--n_moy`) au lieu de 20 000 : il
   faut maintenant relire l'audio, alors que la v1 lisait un vecteur.
5. **Le cache de la v1 est une dépendance** : `resultats/modele/cache/donnees.npz` doit exister (il est sur
   deepeirb). Si on le supprime, `final/code/donnees.py` le reconstruit, ce qui demande encore
   `features/audio_clap.npy` pour le retrait des doublons.
6. **Mesure GPU manquante en local** (carte occupée par ollama). À faire au premier lancement.

## Incident : l'env conda `dev` du PC

`conda install -n dev -c conda-forge rdkit` (RDKit est nécessaire pour lire les graphes) a écrasé les fichiers
Python de `charset-normalizer` sans écraser ses extensions compilées, ce qui cassait `requests`, donc
`huggingface_hub`, donc tout `transformers`. Réparé par
`conda run -n dev python -m pip install --force-reinstall --no-deps charset-normalizer==3.4.0`. À retenir si on
réinstalle quelque chose dans `dev`. Sur deepeirb, l'env `odeur` a déjà RDKit (la v1 l'utilisait pour Morgan),
il n'y a rien à installer.

## Ce qui a été testé en local

Sur un **faux deepeirb** reconstruit dans le bac à sable (60 musiques avec de vrais fichiers audio, 10 vraies
molécules, 40 parfums, les sept modes Diatonic, les sept de Seeing Scent, les jeux de goût, 8 pubs, 40
improvisations Mesz), env `dev`, CPU :

- `donnees.py` : cache de la v1 construit, lots corrects (mels 1 001 × 64, audio 32 kHz, graphes empilés —
  11 atomes et 11 liaisons pour la vanilline —, jetons bge et gpt2, SMILES codés) ;
- `entrainer.py` : les 8 pertes baissent, `pertes.csv` et `pertes_pas.csv` écrits, point de sauvegarde écrit ;
- **la reprise** : arrêté au pas 2, relancé avec la même commande, il repart bien à l'époque suivante avec
  l'état de l'optimiseur et continue à baisser (20,14 → 19,95 → 18,55 → 18,68). Si le code change entre deux
  lancements et que les groupes de l'optimiseur ne correspondent plus, le script le dit et repart avec un
  optimiseur neuf plutôt que de s'arrêter (cas vu pendant la mise au point) ;
- `evaluer.py` : **toutes** les mesures (a) à (h) calculées sur un point de sauvegarde pendant que
  l'entraînement tournait, plus les 4 exemples fixes (4 `.wav`, 4 fiches, 4 SMILES, `exemples.json`). Sur un
  modèle de 3 pas les chiffres sont au niveau du hasard et les sorties sont du charabia, ce qui est attendu ;
- `demo.py` : une entrée texte → `c` affiché en barres, 3 fiches, 3 SMILES, un `.wav`.

## Ce qui reste à lancer sur deepeirb

```bash
cd /data1/mcolin006/odeur-musique/code/v2     # copier projet/code/v2/ et projet/code/decodeurs/
./lance.sh base 4
```

1. **Vérifier le cache de la v1** (`resultats/modele/cache/donnees.npz`) : il doit être là.
2. **Premier lancement** : lire les 50 premières lignes de `pertes_pas.csv` pour avoir le vrai temps par pas et
   le vrai pic mémoire, et ajuster `--n_mus` (monter si le pic est bas, descendre sinon).
3. Laisser tourner ; `lance.sh` évalue tout seul toutes les 4 heures et remplit `envoi_v2/base/`.
4. Pousser `envoi_v2/` sur le dépôt HF privé `Melissa0/odeur-musique-suivi` pour suivre sans SSH.

## Questions ouvertes

1. **Deux passages de MusicGen par pas** (propre + croisé) : c'est la moitié du coût. Si le pas est trop lent,
   on pourra n'en faire qu'un sur deux (alterner), ou baisser `--t_max` à 250 jetons (5 s).
2. **Surapprentissage des molécules** : la v1 le voyait déjà (7 202 molécules vues ~13 fois par époque). Ici le
   réseau de graphe a bien moins de paramètres que le MLP sur 2 048 bits, ce qui devrait aider, mais il faudra
   regarder `nce_mol`.
3. **Le tronc commun partagé** peut, au contraire des projecteurs séparés, rapprocher artificiellement les
   modalités (« hubs »). Les mesures (f) et (g) se font toujours sur des `z` centrés par type, comme en v1.
4. **Combien d'époques** avant le 13 janvier : à décider en regardant la première courbe.
