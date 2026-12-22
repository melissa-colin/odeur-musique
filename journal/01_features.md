# Étape 1 : les vecteurs gelés (18 décembre 2026)

## Quoi

On transforme une fois pour toutes chaque élément du dataset unifié en vecteurs de taille fixe, avec des
modèles pré-entraînés qu'on ne modifie pas (« gelés »). L'entraînement (étape 2) ne travaille ensuite que sur
ces vecteurs : il tient alors en quelques minutes sur un GPU, au lieu de relire 1 To d'audio à chaque époque.

Fichiers produits sur deepeirb, dans `/data1/mcolin006/odeur-musique/features/` (chaque `.npy` a son
fichier `_ids.txt` : la ligne i du `.npy` correspond à l'ID de la ligne i) :

| fichier | contenu | taille |
|---|---|---|
| `audio_clap.npy` | CLAP audio, 1 extrait de 10 s par élément musique, float16, normalisé | 429 736 × 512 |
| `eval_audio_clap.npy` | CLAP audio des éléments d'évaluation, moyenne de ≤ 6 extraits de 10 s | 391 × 512 |
| `texte_bge.npy` | bge-base sur `unifie/texte/<ID>.txt` (musique et odeurs), float16, normalisé | 484 821 × 768 |
| `molecule_morgan.npy` | empreinte de Morgan des molécules (0/1), uint8 | 8 021 × 2048 |

Code : `projet/code/features/` (copie locale, envoyée par `rsync -a` vers `code/features/` sur deepeirb).

## Pourquoi ces choix

- **CLAP pour l'audio.** CLAP est entraîné à rapprocher un son de sa description en anglais. Son espace
  audio est donc déjà « aligné » avec le langage, ce qui colle à notre idée de passer par le texte pour relier
  musique et odeurs. Sortie : un vecteur de 512 nombres.
- **Modèle `laion/larger_clap_general` et pas `laion/larger_clap_music`** (prévu au départ). La version
  « music » publiée sur Hugging Face est cassée : tous ses vecteurs sont presque identiques (similarité
  cosinus 0,999 entre « rock guitar », « classical piano » et « a dog barking » ; 0,98 entre trois morceaux
  différents), avec transformers 5.27 comme avec 4.46 (testé dans un env conda séparé `clap4`). Les poids
  chargés sont bien ceux du fichier : c'est le fichier publié qui pose problème. `larger_clap_general`
  (même architecture, entraîné sur musique + sons + parole) donne des résultats cohérents : « classical piano »
  0,39 sur un morceau de piano contre 0,08 pour « rock guitar ». On a vérifié aussi `clap-htsat-unfused`
  (correct, mais plus petit).
- **Un seul extrait de 10 s par morceau.** CLAP prend 10 s en entrée. Prendre plusieurs extraits par morceau
  multiplierait le temps de calcul (362 000 morceaux JamendoMaxCaps, dont la lecture sur le disque dur est déjà
  le facteur limitant). Position de l'extrait : pour JamendoMaxCaps, le début de la tranche de 30 s décrite par la
  première légende (le texte d'entrée résume justement cette légende, donc audio et texte parlent du même
  passage) ; pour les autres, le milieu du morceau (l'intro est souvent peu représentative) ; durée inconnue : 0 s.
- **Éval : moyenne de plusieurs extraits.** Les éléments d'évaluation sont peu nombreux (391) : on peut se
  permettre jusqu'à 6 extraits de 10 s répartis sur le morceau, puis on fait la moyenne (renormalisée). C'est
  plus stable qu'un seul extrait.
- **bge-base-en-v1.5 pour le texte.** Bon modèle d'embedding anglais, petit (110 M paramètres, 768
  dimensions), rapide, et qui accepte des textes longs (512 tokens) ; le même modèle pour les fiches musique et
  les fiches odeurs, ce qui met les deux côtés dans le même espace dès le départ. Vecteurs normalisés.
- **Empreinte de Morgan pour les molécules.** Représentation standard en chimie : chaque bit dit si un petit
  motif d'atomes (rayon 2 autour de chaque atome) est présent. Pas de modèle à télécharger, rapide, et deux
  molécules proches ont des empreintes proches.

## Comment

Environnement : conda `odeur` sur deepeirb (`/data1/mcolin006/conda`), créé avec
`conda create -n odeur -c conda-forge python=3.11 ffmpeg rdkit pandas pyarrow numpy scipy matplotlib tqdm`,
puis dans l'env : torch 2.11 (CUDA 12.8, compatible avec le pilote 595 / CUDA 13.2), transformers 5.27,
sentence-transformers 6.3. Toujours lancé par `conda run -n odeur python …`, avec `nice -n 19`.

Scripts (`code/features/`) :

- `audio_clap.py eval` : éval (fait en premier, 15 s).
- `audio_clap.py train` : gros calcul. 16 processus CPU décodent les extraits avec ffmpeg
  (`-ss <début> -t 10`, sortie PCM float 48 kHz mono par un pipe) et calculent les spectrogrammes mel ; le
  processus principal envoie les lots de 64 au GPU (une seule carte, celle qui a le plus de mémoire libre,
  ~2,5 Go utilisés, modèle en float16). Résultat écrit par tranches de 20 000 dans `features/audio_parts/` :
  si le calcul s'arrête, on le relance et il saute les tranches déjà écrites.
- `audio_clap.py concat` : recolle les tranches en `audio_clap.npy`.
- `lance.sh` : enchaîne train → concat → texte, lancé détaché (`setsid nohup bash lance.sh … &`).
- `fin.sh` : attend la fin de `lance.sh`, lance `verifie.py` (log `features/logs/verifie.log`) et, si tous les
  contrôles bloquants passent, crée le fichier vide `features/PRET` : c'est le signal attendu par
  l'entraînement de nuit.
- `texte_bge.py`, `molecule_morgan.py`, `verifie.py`.
- Les fichiers finaux (`audio_clap`, `texte_bge`) sont écrits de façon atomique : d'abord en `.tmp`, puis
  renommés (le `.npy` en dernier), pour qu'un programme qui les lit ne tombe jamais sur un fichier à moitié écrit.

Durées et débits :

- Molécules : 6 s.
- Textes : 484 821 fichiers lus puis encodés en ~2 min (dont 1 min 23 d'encodage GPU, lots de 128, float16),
  une fois le disque libéré par l'audio.
- Audio (calcul définitif) : 429 742 éléments en 2 h 28 (18 déc., 21 h 10 → 23 h 38), soit ~48
  éléments/s en moyenne. Le facteur limitant est le **disque dur partagé**, pas le GPU : ~10 à 30
  éléments/s sur les morceaux MTG-Jamendo, ~40 éléments/s sur JamendoMaxCaps.

Astuces qui ont compté :

- **Lire les fichiers dans l'ordre des inodes** (≈ ordre d'écriture sur le disque) au lieu de l'ordre
  alphabétique ou aléatoire : beaucoup moins de déplacements de la tête de lecture du disque dur. Fait pour
  l'audio JamendoMaxCaps et pour les textes.
- **1 fil de calcul par processus** (`OMP_NUM_THREADS=1`) : sans ça, chaque processus de décodage lançait
  des dizaines de fils et l'éval avait consommé 45 min de CPU en 1 min 30.
- Ne pas lire les textes pendant le calcul audio : les deux se battaient pour le même disque (33 fichiers/s
  seulement). Les textes sont donc lus juste après l'audio.

Pas besoin de réduire JamendoMaxCaps : le calcul complet finit bien avant samedi.

## Résultats

Comptes (index du 18 déc. 21 h, MusicCaps complété) :

- audio : 429 736 vecteurs sur 429 742 éléments musique avec audio (6 audios illisibles) ;
- éval : 391 / 391 ;
- texte : 484 821 / 484 821 (musique et odeurs) ;
- molécules : 8 021 / 8 021, aucun SMILES invalide ; 23,5 bits allumés en moyenne sur 2048.

Contrôles (`verifie.py`, log `features/logs/verifie.log`) : bonnes dimensions, aucun NaN, ids uniques et
tous présents dans l'index, vecteurs de norme 1. Tout est fini et vérifié le 18 déc. à 23 h 41 (fichier `PRET`).

Tests de bon sens :

1. « rock guitar » / « classical piano » sur deux morceaux connus : le morceau rock est plus proche de
   « rock guitar » (0,08 contre −0,04), le morceau de piano classique de « classical piano » (0,42 contre 0,09).
2. Retrouver la fiche d'un morceau à partir de son audio (CLAP audio contre CLAP texte, parmi 500 morceaux) :
   la bonne fiche est dans les 10 premières dans 25 % des cas (hasard : 2 %), rang médian 42 / 500. Correct
   sans entraînement ; les fiches contiennent beaucoup d'infos que l'audio ne voit pas (tags, mots d'émotion).
3. Genre en zéro-shot (« rock music », « jazz music »… 8 genres) sur 300 morceaux dont la fiche ne nomme
   qu'un genre : 66 % de bonnes réponses (hasard : 12,5 %).
4. bge : le plus proche voisin d'un texte est du même côté (musique / odeur) dans 100 % des cas ; similarité
   moyenne 0,77 du même côté contre 0,61 entre les côtés. Les deux types de fiches restent donc bien séparés :
   ce sera le travail des projecteurs de les rapprocher.
5. Morgan : vanilline–éthylvanilline (molécules presque identiques) Tanimoto 0,66, vanilline–limonène 0,09.

Pour comparaison, avec `larger_clap_music` (cassé) : test 2 au niveau du hasard (R@10 = 1,6 %), test 3
sous le hasard (9 %).

## Problèmes rencontrés

- **`laion/larger_clap_music` cassé** (voir plus haut) : découvert par les tests de bon sens après un premier
  calcul complet (3 h). Les vecteurs de ce premier calcul sont gardés dans
  `features/ancien_larger_clap_music/` (inutilisables, à ne pas utiliser), et tout a été recalculé avec
  `larger_clap_general`. Leçon : faire les tests de bon sens sur quelques éléments **avant** le gros calcul.
- **Index modifié pendant le calcul** : MusicCaps a été complété à 21 h (3 545 → 5 252 éléments). Les
  vecteurs texte calculés juste avant ne couvraient pas les nouveaux éléments ; ils sont rangés dans
  `features/ancien_index_18dec_20h/` et recalculés sur le nouvel index.
- Disque dur partagé très chargé (autres utilisateurs, 100 de charge moyenne) : débit audio variable.
- Audios illisibles (ffmpeg ne rend rien ou moins de 0,5 s) : 6, listés dans
  `features/audio_parts/part_*_echecs.txt` : CAL500-jade_leary-going_in (fichier de 313 octets),
  WIKIMUTE-Gustav_Mahler-_Symphony_Number_7-_3_Scherzo, WIKIMUTE-PopABottleFillMeUp, JMC-607426,
  JMC-1124464, JMC-633042. Ils n'ont simplement pas de vecteur audio.
- Un env conda de test `clap4` (transformers 4.46, torch CPU) a été créé sur deepeirb pour la comparaison des
  versions ; il ne sert plus.
