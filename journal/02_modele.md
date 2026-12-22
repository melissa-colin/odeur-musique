# Étape 2 — Le modèle, son entraînement et son évaluation

*18 décembre 2026. Code : `projet/code/modele/` (copié sur deepeirb dans `/data1/mcolin006/odeur-musique/code/modele/`).*

## Quoi

Six petits fichiers Python (PyTorch) :

| fichier | rôle |
|---|---|
| `donnees.py` | lit les vecteurs gelés (`features/`) et les cibles (`unifie/`), et construit une fois pour toutes les tables qui relient les lignes des vecteurs aux cibles (cache `resultats/modele/cache/donnees.npz`) |
| `modele.py` | le modèle : 3 projecteurs, 3 décodeurs, la branche interprétable z → c → z' |
| `entrainer.py` | l'entraînement, avec les options des ablations |
| `evaluer.py` | les mesures sur le test et sur les jeux humains, écrit `resultats.json` et `rapport.md` |
| `exporter_demo.py` | prépare les fichiers de la démo (poids + vecteurs des odeurs) |
| `demo.py` | fichier audio → c (familles, valence, arousal) + odeurs les plus proches, sur le PC |

## Pourquoi (chaque choix)

### Les données

- **On ne relit pas l'audio ni le texte** : on part des vecteurs gelés de l'étape 1 (CLAP pour l'audio, bge pour le texte, Morgan pour les molécules). Les réseaux à entraîner sont donc petits, et une époque prend quelques secondes.
- **Tout est mis sur la carte graphique d'un coup** (en float16, environ 1,2 Go). On évite ainsi un chargeur de données avec des processus en plus : c'est plus simple et plus rapide, et la machine est partagée.
- **Trois sortes de lots à chaque pas** :
  1. des **paires musique** (audio, texte de la même musique) : 1 024 par pas. On parcourt toutes les paires du train une fois par époque.
  2. des **paires molécule** (empreinte Morgan, texte de la molécule) : 256 par pas.
  3. des **textes de parfums qui ont des accords Parfumo** : 512 par pas. Ils servent à apprendre les 21 familles.
  
  On ajoute un quatrième petit lot de **256 musiques dont la valence/arousal est humaine**. Sans lui, ces musiques (environ 6 500 sur 400 000) ne feraient qu'environ 1,5 % de chaque lot, et la V/A humaine serait noyée par la V/A du lexique.
- **V/A humaine prioritaire** : une cible humaine a le poids 1 et une cible lexique le poids 0,2 (`--poids_lexique`). La V/A lexique est calculée sur les mots du texte : elle est facile à « deviner » depuis le texte et dit peu de chose de la musique. Pour les odeurs à « valence humaine », l'arousal reste du lexique : on donne alors le poids 1 à la valence et 0,2 à l'arousal.
- **Familles** : seulement les accords Parfumo (21 familles, plusieurs à la fois → classification multi-label). Les familles doevent et Scento ont d'autres noms. On ne les a pas traduites pour rester simple (voir les questions ouvertes).
- **Cache** : il est reconstruit tout seul si un fichier `features/*_ids.txt` ou `index.csv` est plus récent que lui. La première construction lit environ 450 000 petits JSON, ce qui prend quelques minutes.
- **Split** : celui de `index.csv` (train / val / test), qui ne dépend que de l'ID.

### Le modèle

- **Projecteurs** : un MLP à 2 couches par modalité (couche cachée 1 024, GELU, dropout 0,1), qui sort un z de 512 nombres.
- **z est normalisé** (longueur 1). Trois raisons :
  1. la perte contrastive compare des cosinus, comme dans CLIP et CLAP ;
  2. tous les z ont la même échelle, quelle que soit la modalité, donc les décodeurs et la branche c voient des entrées comparables ;
  3. ‖z − z'‖² reste entre 0 et 4, donc λ garde le même sens d'une expérience à l'autre.
- **Décodeurs** : un MLP par modalité, z → vecteur d'entrée (512 pour CLAP, 768 pour bge, 2 048 pour Morgan).
- **Branche interprétable** : un MLP z → c, avec 23 logits (21 familles + valence + arousal), suivi d'une sigmoïde. Un second MLP fait sigmoïde(c) → z', puis on normalise z'. z' ne passe **que** par les 23 nombres. Les décodeurs des modalités partent de z, pas de c, comme dans les slides.
- **Température** de la perte contrastive **apprise**, comme dans CLIP. Elle part de 0,07 et ne descend pas sous 0,01. On n'a ainsi pas à la régler à la main.
- Taille : environ 10 millions de paramètres, soit 40 Mo de poids. La démo tourne donc sur un PC.

### Les pertes

| perte | sur quoi | forme |
|---|---|---|
| contrastive | paires musique et paires molécule | InfoNCE symétrique (audio→texte et texte→audio) |
| reconstruction propre | chaque entrée | 1 − cosinus pour CLAP et bge (ces vecteurs s'utilisent au cosinus) ; BCE pour Morgan (des bits 0/1) |
| reconstruction croisée | les paires | décodeur texte appliqué au z de l'audio (et l'inverse), idem pour les molécules |
| familles | textes de parfums Parfumo | BCE multi-label sur les 21 premières sorties de c |
| valence/arousal | tous les éléments du lot qui ont une V/A | erreur quadratique pondérée (humaine 1, lexique 0,2) sur sigmoïde(c[21:23]) |
| λ·‖z − z'‖² | tous les z du lot | λ = 1 par défaut (`--lam`) |

Toutes les pertes ont le poids 1, sauf le terme en λ. C'est le choix le plus simple. On le changera seulement si une perte écrase les autres dans `pertes.csv`.

### L'entraînement

- **Early stopping** (version 1, remplacé le 19 déc. par un arrêt sur le rappel@10 val, patience 5 : voir `03_entrainement.md`) : on s'arrête quand la perte totale sur le val ne baisse plus pendant 3 époques (`--patience`). On garde les poids de la meilleure époque. La perte val est calculée sur 20 lots fixes, toujours les mêmes, pour pouvoir comparer les époques entre elles.
- **Une seule carte** : celle qui a le plus de mémoire libre (choisie avec `nvidia-smi`). On lance avec `nice -n 19` et on limite à 8 fils CPU. Il n'y a aucun processus de chargement.
- **Options pour les ablations** :
  - `--lam` (0 = sans la contrainte des 23 nombres) ;
  - `--sans_va` (c = 21 familles) ;
  - `--sans_molecules` ;
  - `--epochs`, `--sortie`.
- **Sorties** : `modele.pt`, `config.json` (toutes les options + meilleure époque), `pertes.csv` (une ligne par époque, chaque perte en train et en val, la température).

### L'évaluation (`evaluer.py`)

- **(a) Retrouver le texte depuis l'audio** : 1 000 paires du test. Pour chaque audio, on classe les 1 000 textes. On donne le rappel@1 et le rappel@10 (hasard : 0,001 et 0,01), le rang médian, et aussi le sens texte → audio.
- **(b) V/A** : sigmoïde(c) de l'audio comparée à la V/A humaine du test (Spearman), au total et par source. On donne aussi la même chose depuis le texte, pour comparer.
- **(c) Diatonic** : on regroupe les 21 familles de c en 4 avec **la même table que le test sans entraînement** (Fresh / Floral / Oriental / Woody, Synthetic ignoré). On compare aux votes de l'exp. 2 : top-1 sur 7 modes et r de Pearson moyen. Comme repères, on donne l'a priori (la répartition des familles des parfums), « toujours Floral », et le vote des 50 parfums voisins dans z.
- **(d) Seeing Scent** : S[i, j] = cosinus moyen entre z(audio du mode i) et z(textes d'odeurs écrits pour le mode j). On centre S deux fois, en retirant les moyennes de ligne et de colonne : certains audios et certains groupes de textes sont proches de tout. On donne :
  - le top-1 ;
  - un p de permutation exact (5 040 permutations des 7 modes) ;
  - une mesure par texte : pour chacun des ~1 700 textes, l'audio le plus proche est-il le bon mode ? (hasard 1/7)
- **(e) Goût** : similarité entre z(audio) et z(« sweet », « bitter », « sour », « salty », « spicy »). Chaque mot est la moyenne de 3 formulations. On centre par extrait sur les 4 goûts de base, ce qui donne une préférence relative. On compare aux notes humaines de Taste & Affect, de Sonic Seasoning et du jeu interculturel (Spearman par goût). On donne aussi le top-1 (hasard ≈ 0,25). « spicy » est comparé à la note « hot » du jeu interculturel.
- **(f) Exemples** : 10 musiques du test, avec c lisible, les 5 parfums et les 5 molécules les plus proches dans z, et les 5 parfums les plus proches dans c. Les voisins dans z sont calculés **avec centrage** : le test sans entraînement a montré que c'était le meilleur remède aux « hubs ». On mesure aussi les hubs : nombre de parfums distincts parmi les 5 voisins de 1 000 musiques, en brut et en centré.
- Les textes d'éval (Seeing Scent, mots de goût) ne sont pas dans `unifie/texte`. On les encode avec le même bge que l'étape 1, une seule fois (cache `resultats/modele/cache/textes_bge.npz`).

### La démo

- `exporter_demo.py` (sur deepeirb) copie les poids dans `resultats/modele_final/`. Il écrit `resultats/demo/vecteurs_odeurs.npz` : le z centré (par type) et le c de **toutes les odeurs**, c'est-à-dire les parfums (texte), les molécules (Morgan), les matières premières et les odeurs nommées, avec leur ID, un extrait de fiche et les accords. Il y ajoute le z moyen des audios.
- `demo.py` (sur le PC) calcule CLAP **exactement comme l'éval de l'étape 1** : jusqu'à 6 extraits de 10 s, ffmpeg en mono 48 kHz, moyenne des vecteurs normalisés. Il affiche c sous forme de barres, puis les plus proches voisins par type d'odeur.

## Comment ça a été testé

Les vrais vecteurs n'étaient pas encore prêts. On a donc testé tout le pipeline sur **de fausses données de la bonne forme**, en local (env conda `dev`) :

- Un vrai échantillon des cibles a été copié depuis deepeirb : 3 400 musiques (dont 400 à V/A humaine), 1 800 parfums, 400 molécules, 150 matières et odeurs nommées, avec leurs lignes de `index.csv`, leurs JSON, leurs textes, tout `eval/` et la liste des 21 accords.
- De faux vecteurs de la bonne taille et du bon type ont été tirés au hasard : CLAP float16 × 512, bge normalisés float16 × 768, Morgan uint8 × 2 048. Ils partagent une structure cachée commune, pour que la perte contrastive ait quelque chose à apprendre.
- Ce qui a tourné sans erreur :
  - `donnees.py` (construction du cache) ;
  - `entrainer.py` en version de base, `--sans_va`, `--sans_molecules --lam 0` (les pertes baissent, l'early stopping et la sauvegarde marchent) ;
  - `evaluer.py` sur les trois modèles : toutes les mesures de (a) à (f) sont calculées. Sur les fausses données, (a) donne un rappel@1 de 1,0 car la structure est très simple. Les autres mesures sont au niveau du hasard, ce qui est attendu ;
  - `exporter_demo.py` ;
  - `demo.py` avec le **vrai CLAP** sur un son de test (transformers installé dans l'env `dev`).

## Questions ouvertes

1. **Familles doevent / Scento** : environ 54 % des parfums n'ont pas d'accords Parfumo. On pourrait traduire leur famille doevent en noms Parfumo pour avoir plus d'exemples. On ne l'a pas fait pour garder le code simple.
2. **Équilibre des sources musique** : JamendoMaxCaps fait environ 85 % des paires, avec des légendes générées automatiquement. Si le rappel@k est bon sur JMC mais mauvais ailleurs, on pourra réduire JMC (l'étape 1 a l'option `--jmc N`).
3. **λ** : 1 par défaut. À comparer avec 0 et avec 10 (ablation). Avec λ = 0, le décodeur c → z' n'apprend rien. La fonction « piloter » (choisir c à la main) n'a donc de sens que pour λ > 0.
4. **Poids des pertes** : tous à 1. À revoir si `pertes.csv` montre qu'une perte domine.
5. Les mesures humaines portent sur de très petits jeux (7 modes pour Diatonic et Seeing Scent). Il faut toujours lire les résultats à côté de leur repère de hasard.
