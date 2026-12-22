# Étape 13 : les décodeurs génératifs texte et molécule de la v2

*22 décembre 2026. Code : `code/decodeurs/` — `commun.py`, `texte.py`, `molecule.py`,
`texte_molecule_deepeirb.sh`. Le décodeur musique (`code/decodeurs/musique.py`) est écrit en parallèle.*

**SSH coupé** : rien n'a tourné sur deepeirb. Tout a été écrit et essayé **sur le PC**, à petite taille, avec
les fichiers déjà rapatriés (`final/demo/`). Le GPU du PC était pris par un autre entraînement : les essais
ont tourné sur CPU.

## Quoi

Jusqu'ici, ce qu'on appelait « décodeurs » rendait des **vecteurs** : z → CLAP (512), z → bge (768),
z → Morgan (2 048). On ne peut ni lire, ni écouter, ni dessiner la sortie d'une régression vers les vecteurs
d'un autre modèle. Cette étape écrit deux décodeurs qui rendent **l'objet lui-même** :

| fichier | ce qu'il produit | comment |
|---|---|---|
| `texte.py` (`DecodeurTexte`) | une fiche en anglais, jeton par jeton | préfixe appris devant un petit modèle de langage gelé |
| `molecule.py` (`DecodeurSmiles`) | un SMILES, caractère par caractère | GRU autorégressif entraîné de zéro |

Ce sont les décodeurs de la **v2** (tronc commun partagé, rien de gelé côté modèle) : chaque classe expose sa
perte de génération, et l'entraîneur de la v2 les importe telles quelles.

```python
sys.path.insert(0, ".../code/decodeurs")
from texte import DecodeurTexte
from molecule import DecodeurSmiles, vocabulaire, coder

perte = dec_texte.perte_texte(z, dec_texte.jetons(fiches)) + dec_smiles.perte_smiles(z, coder(smiles, vocab))
```

Les deux pertes sont **dérivables par rapport à z** : le gradient de l'entropie croisée remonte jusqu'au tronc
commun (le modèle de langage est gelé, mais un paramètre gelé n'arrête pas la rétropropagation, il ne reçoit
simplement pas de mise à jour). C'est ce qui permet à l'objectif de génération de façonner z.

## Pourquoi (chaque choix)

### Le principe commun aux deux

- **Le même z entre dans les deux décodeurs**, sans rien entre les deux. Chaque décodeur est entraîné sur
  **sa vraie perte de génération** : entropie croisée sur les jetons pour le texte, sur les caractères pour le
  SMILES. **Aucune cible intermédiaire** : pas de régression vers les embeddings d'un autre modèle, pas de
  distillation, pas d'empreinte de Morgan à reconstruire au passage.
- La seule chose devant chaque décodeur est **une couche d'entrée qui met z (512) à la forme attendue** :
  k × 768 pour le préfixe du modèle de langage, 3 × 512 pour l'état caché initial du GRU. C'est la **première
  couche du décodeur**, rendue nécessaire par la seule différence de dimensions ; elle s'apprend avec la perte
  de génération, comme le reste du décodeur. Ce n'est pas une cible empruntée à un autre modèle.
- Conséquence pour la comparaison entre modalités : les trois décodeurs partent du même vecteur et sont jugés
  chacun sur sa propre perte, donc ce qui les sépare vient de la modalité, pas du montage.

### `texte.py` : prefix tuning plutôt que fine-tuning

- **Pourquoi ne pas réentraîner le modèle de langage** : nos fiches sont courtes et très stéréotypées
  (« sensory: rose, vanilla, powdery… »). Un modèle de langage réentraîné dessus oublierait l'anglais et
  deviendrait un générateur de listes de mots ; de plus, ses poids feraient 100 fois ceux du reste du modèle et
  domineraient l'entraînement conjoint. Le prefix tuning n'ajoute que **6,8 M de paramètres** (l'adaptateur) et
  laisse le modèle de langage intact.
- **Pourquoi `distilgpt2`** : il est anglais comme nos fiches, se télécharge sans compte, et ses 82 M de
  paramètres (6 couches, embeddings de 768) laissent passer la rétropropagation jusqu'au préfixe dans les 4 Go
  du PC. `gpt2` (124 M) marche aussi (`--lm gpt2`) ; le code ne dépend d'aucun modèle particulier, il lit la
  taille des embeddings dans la configuration.
- **Longueur du préfixe k = 8** : assez pour porter 512 nombres (8 × 768 valeurs), assez court pour que le
  préfixe ne noie pas une fiche de 60 jetons.
- **L'adaptateur est un MLP à 2 couches** (512 → 1 024 → k × 768), initialisé petit pour que le préfixe de
  départ soit à l'échelle des embeddings de GPT-2 et que l'entraînement ne commence pas par du bruit.
- **Les cibles de la perte** sont les jetons de la fiche seulement : le préfixe est masqué (−100), on ne demande
  pas au modèle de prédire son propre préfixe.

### `molecule.py` : un GRU plutôt qu'un transformeur

- **~8 000 molécules et des SMILES de ~40 caractères** : un transformeur a plus de paramètres et moins de biais
  utile à cette taille. Un GRU à 3 couches de 512 unités (4,9 M de paramètres) est le bon ordre de grandeur.
- **z en état caché initial** plutôt qu'en préfixe : avec un récurrent, l'état initial est présent à tous les
  pas sans dépendre d'une attention qui doit apprendre à regarder loin en arrière. Une couche linéaire + tanh
  met z à la forme (3 couches × 512).
- **Caractère par caractère** : le vocabulaire est celui des caractères vus à l'entraînement, plus `<debut>`,
  `<fin>` et le remplissage. Pas de tokenisation chimique (SELFIES, BPE) : un caractère par symbole est la
  version la plus simple, et c'est la perte demandée (entropie croisée sur les caractères).

### Les mesures d'évaluation (écrites, à lancer sur deepeirb)

| décodeur | mesures | témoin |
|---|---|---|
| texte | recouvrement des mots (F1 sur les mots de ≥ 3 lettres) et similarité bge entre fiche générée et vraie fiche | la même fiche générée comparée à une **autre** vraie fiche |
| molécule | taux de SMILES valides (RDKit), taux de molécules déjà vues à l'entraînement, Tanimoto (Morgan) avec la molécule attendue | Tanimoto contre une autre molécule du test |

Les témoins sont indispensables : sans eux, on ne sait pas si un recouvrement de 0,3 ou un Tanimoto de 0,2 dit
quelque chose ou vient du fond commun des fiches de parfum et des empreintes moléculaires. Chaque évaluation
écrit un CSV d'exemples (vrai / généré ligne par ligne) dans `resultats/decodeurs/`.

## Comment ça a été essayé, en local

Les deux chaînes complètes (données → entraînement → sauvegarde → génération → évaluation → CSV) tournent. Les
deux classes s'importent aussi depuis un autre dossier, et le gradient de chaque perte revient bien jusqu'à z
(vérifié avec un z aléatoire qui `requires_grad`) : c'est ce dont l'entraîneur de la v2 a besoin.

- **Molécule.** Les SMILES ne sont que sur deepeirb (`unifie/molecule/`). On a donc fabriqué dans le
  *scratchpad* un jeu factice : 25 SMILES simples écrits à la main, répartis sur 300 des vrais z de molécules de
  `final/demo/`. **Rien de factice n'a été ajouté au projet** (le jeu se branche par `ODEUR_RACINE=<dossier>`).
  Sur ce jeu, la perte descend de 2,37 à 0,27 en 40 époques, `generer` sort des SMILES bien formés et `evaluer`
  écrit son CSV. RDKit n'étant pas installé en local, la validité et le Tanimoto ne sont pas vraiment calculés
  (le code le dit dans sa sortie) : ils ne le seront que dans l'env `odeur`.
- **Texte.** Entraîné sur 2 400 fiches de `final/demo/` (extraits de 100 à 300 caractères), 2 époques, lots de
  16, sur CPU : perte 3,35 → 2,80 en train, 2,54 → 2,30 en validation. `generer` et `evaluer` écrivent bien une
  fiche et le CSV. Avec `--id MATIERE-vanilla` (« sensory: vanilla; warm, creamy, sweet and slightly smoky »),
  le décodeur sort `sensory: vanilla, raspberry, and vanilla, with a vanilla-rich aroma…` : après une seule
  époque, **ce qu'il écrit dépend déjà de z**. Sur 48 fiches de test, le recouvrement des mots est de 0,104
  contre 0,049 pour le témoin « fiche mal appariée », et la similarité bge de 0,774 contre 0,713. L'écart avec
  le témoin va dans le bon sens ; la valeur absolue, elle, ne veut rien dire à cette taille.
- Une boucle de répétition est apparue en génération (« with a vanilla note, with a vanilla note… »), typique
  d'un adaptateur peu entraîné. `generate` est donc appelé avec `no_repeat_ngram_size=4`.

Ces essais servent à savoir que le code tourne ; les chiffres qu'ils donnent ne sont pas des résultats (petite
taille, jeu factice pour les molécules, z figés, 2 époques sur CPU). Les vrais chiffres viendront de la v2.

## Coût d'un pas (ce qu'il faudra ajouter à chaque pas de l'entraînement conjoint)

| décodeur | paramètres entraînés | lot | temps par pas (CPU) | mémoire GPU |
|---|---|---|---|---|
| texte (`distilgpt2`, k = 8, 64 jetons) | 6,8 M (l'adaptateur) | 16 | 2,4 s | à mesurer |
| molécule (GRU 3 × 512, 40 caractères) | 4,9 M | 256 | 8,1 s (17 s machine chargée) | à mesurer |

**Ces nombres sont des mesures CPU, prises sur une machine chargée (GPU occupé, autres entraînements en cours) :
ils ne servent qu'à dire que rien n'explose, et ne se comparent pas entre eux** — la même mesure sur le décodeur
molécule a donné 8,1 s puis 16,9 s selon la charge. La vraie mesure
(lot de 256, temps par pas et mémoire GPU) est faite par l'étape 3 de `texte_molecule_deepeirb.sh`, qui lance
`texte.py cout --lot 256` et `molecule.py cout --lot 256` et écrit `cout_un_pas.log`. Ce qu'on peut déjà dire :

- le décodeur **molécule** est négligeable (4,9 M de paramètres, séquences de 40 caractères) ;
- le décodeur **texte** est le poste coûteux, parce qu'il faut une passe avant **et arrière** dans les 6 couches
  de `distilgpt2` pour que le gradient revienne au préfixe. Le modèle est gelé, donc il n'y a ni gradients de
  poids à stocker ni état d'optimiseur pour lui, mais les activations, elles, sont bien là. Avec des lots de 256
  et des séquences de 64 jetons, c'est l'ordre de grandeur d'un petit GPT-2 en entraînement : à surveiller en
  mémoire, et c'est le levier à régler si l'entraînement conjoint ne tient pas (lot de texte plus petit que le
  lot principal, ou un pas de décodeur texte tous les n pas).

Melissa a dit que le temps d'entraînement n'a pas d'importance : on dimensionne, on ne coupe pas.

## Limites

1. **8 000 molécules, c'est peu.** Il faut s'attendre à un décodeur SMILES médiocre : beaucoup de molécules déjà
   vues à l'entraînement, et un Tanimoto bas avec la molécule attendue. C'est un résultat honnête à rapporter,
   pas un bug à cacher.
2. **Les fiches sont très stéréotypées.** Un décodeur texte peut obtenir un recouvrement de mots correct en
   écrivant toujours la même liste de notes passe-partout. D'où le témoin « fiche mal appariée » : c'est l'écart
   entre les deux qui compte, pas la valeur absolue.
3. **Découpage train/test par hachage de l'ID**, pas celui de `index.csv`. C'est reproductible et indépendant du
   reste, mais ce n'est pas le même découpage que le modèle : à aligner sur celui de la v2 quand l'entraîneur
   conjoint sera écrit.
4. **Le texte d'entraînement local est tronqué** : `final/demo/` ne contient qu'un extrait de fiche (100 à 300
   caractères). Sur deepeirb, `commun.donnees_texte()` lit les fiches complètes de `unifie/texte/` dès que le
   dossier existe, et ne retombe sur l'extrait que sur le PC.
5. **Aucune contrainte de chimie** : le décodeur peut écrire des SMILES syntaxiquement invalides. On les compte
   (taux de valides) au lieu de les interdire ; les forcer demanderait SELFIES ou un décodage contraint, hors
   sujet ici.

## Ce qui reste à lancer sur deepeirb

`bash code/decodeurs/texte_molecule_deepeirb.sh` (depuis `code/decodeurs/`), qui :

1. entraîne les deux décodeurs en parallèle, un par carte (`CUDA_VISIBLE_DEVICES=0` et `1`, `nice -n 19`) ;
2. lance les deux évaluations (avec RDKit, donc validité et Tanimoto réels) ;
3. **mesure le coût d'un pas** pour un lot de 256, temps et mémoire GPU → `cout_un_pas.log` ;
4. écrit quelques fiches et molécules générées à partir de requêtes texte, pour le rapport ;
5. copie les CSV, le JSON, les logs et les exemples dans
   `/data1/mcolin006/odeur-musique/envoi_decodeurs/texte_molecule/` (**pas les `.pt`**).

Tout passe par `HF_HOME=/data1/mcolin006/odeur-musique/hf_cache` et
`conda run --no-capture-output -n odeur python -u`. `distilgpt2` sera téléchargé au premier lancement.
