# Étape 12 : le décodeur « musique » de la v2 (z → MusicGen)

*22 décembre 2026. Code : `code/decodeurs/musique.py` et `code/decodeurs/musique_deepeirb.sh`.
**Le SSH vers deepeirb est coupé : rien n'a tourné là-bas.** Tout ce qui est chiffré ici a été mesuré sur le PC
(env conda `dev`, CPU — la carte locale de 4 Go était occupée par ollama, 3,5 Go sur 4). Les jetons EnCodec de
toutes les musiques et les mesures de coût sur carte restent à lancer.*

**En bref**

- Le décodeur musique de la v2 est `AdaptateurMusique` : `z (512) → L × 768`, puis **MusicGen gelé**. Il
  s'entraîne avec l'**entropie croisée sur les jetons audio EnCodec** de la vraie musique, pas contre une cible
  intermédiaire.
- La plomberie marche : les vecteurs produits sont acceptés par MusicGen en `encoder_hidden_states`, et la voie
  « vecteurs » rend **exactement le même audio** que la voie « texte » quand on lui donne les vrais vecteurs T5
  d'un prompt (test bit à bit).
- Le **gradient remonte jusqu'à z** : `|dL/dz|` max = 2,6 × 10⁻⁴ sur un exemple, et **0 paramètre de MusicGen**
  n'a de gradient. C'est donc bien utilisable pour l'entraînement conjoint.
- La perte d'un décodeur non entraîné vaut **5,95** sur un exemple, contre **ln 2048 = 7,63** au hasard : MusicGen
  prédit déjà ses propres jetons depuis le passé, le conditionnement ne sert qu'à faire baisser la différence.
  **C'est le repère à garder en tête** : l'essentiel de la perte ne vient pas de z.
- **Coût d'un pas, sur CPU, T = 500 (10 s)** : 23,4 s en lot de 1, 33,5 s en lot de 2. Sur une carte de 48 Go, il
  faudra refaire la mesure (`musique.py cout`), mais l'ordre de grandeur attendu est ~1 s par pas en lot de 16.
- **Jetons EnCodec** : 10 s → 500 pas × 4 livres, en `uint16` = **3,9 ko par musique**, soit **198 Mo** pour les
  49 409 musiques. Aucun sous-ensemble n'est nécessaire.
- **La perte baisse** quand on n'optimise que la couche d'entrée : 4,97 → 4,31 en 10 époques sur 27 musiques
  locales, sans plateau (test de plomberie, pas de musicalité).

## Quoi

Un seul fichier, `code/decodeurs/musique.py`, avec quatre modes et une classe que la v2 importe :

| | |
|---|---|
| `AdaptateurMusique` | la couche d'entrée du décodeur : `z (512) → L × 768`, et `perte_musicgen(z, codes)` |
| `musique.py codes` | précalcule les jetons EnCodec (et le z) de chaque musique → un `.npz` aligné par id |
| `musique.py cout` | vérifie le gradient jusqu'à z, mesure temps et pic mémoire d'un pas par taille de lot |
| `musique.py generer` | z → wav (depuis `--z` un `.npy`, ou `--texte` / `--audio` / `--id`) |
| `musique.py brut` | repère externe : le nom anglais de l'odeur donné tel quel à MusicGen |

Rien ne se calcule au niveau module : tout est dans des fonctions, l'`argparse` est sous
`if __name__ == "__main__":`. L'entraîneur conjoint de la v2 n'a donc qu'à faire

```python
from musique import AdaptateurMusique
dec = AdaptateurMusique()
dec.attacher_musicgen(device)             # MusicGen gelé, rangé hors du Module
perte = dec.perte_musicgen(z, codes)      # z vient du tronc commun, le gradient y remonte
```

MusicGen est volontairement rangé dans une **liste** (`self._mg`) et non comme sous-module : ses poids ne partent
donc ni dans `state_dict()` ni dans l'optimiseur.

## Pourquoi (chaque choix)

### Une couche d'entrée reste nécessaire, et ce n'est pas une cible intermédiaire

MusicGen ne lit pas du texte brut. Son décodeur reçoit en `encoder_hidden_states` une suite de **L vecteurs de
dimension `d_model` = 768** — ce que son encodeur de texte T5 produit à partir d'un prompt — et y fait de
l'attention croisée. Notre z fait 512 nombres : **les dimensions ne coïncident pas**, il faut une couche entre les
deux. C'est exactement le statut de la première couche linéaire de nos décodeurs actuels (`z → 512` pour CLAP,
`z → 768` pour bge, `z → 2048` pour Morgan) : une couche du décodeur, apprise avec la perte du décodeur. Elle
n'est **pas** entraînée à reproduire ce que T5 produirait depuis une description : cette voie-là (régression sur
les embeddings T5) a été écrite puis abandonnée, voir « Écart au plan initial ».

### L = 8

`L` est la longueur de la suite donnée à MusicGen. Plus elle est grande, plus la couche est grosse :

| L | paramètres de la couche | poids (fp32) |
|---|---|---|
| 8 | 6,8 M | 27 Mo |
| 16 | 13,1 M | 52 Mo |

On garde **L = 8**, la plus petite des deux valeurs envisagées : 8 vecteurs de 768, c'est 6 144 nombres pour
décrire une musique, déjà douze fois z. Le prompt d'un morceau fait rarement moins de 8 jetons T5 ; mais ici on ne
cherche pas à imiter un prompt, seulement à donner assez de place à l'attention croisée. Si la perte plafonne, L
est le premier paramètre à augmenter (`--L`, et l'argument `L=` de la classe).

La couche est un MLP à 2 couches (512 → 1024 → L × 768, GELU au milieu), comme les décodeurs existants de
`modele.py`. Pas de normalisation en sortie : MusicGen attend des vecteurs non normalisés (les sorties de T5 ont
un écart-type d'environ 0,26 et un maximum d'environ 1,6, mesuré sur un prompt de la démo), et c'est à la couche
de trouver l'échelle qui fait baisser la perte.

### La perte : entropie croisée sur les jetons audio

`perte_musicgen(z, codes)` :

1. `h = couche(z)`, de forme `(B, 8, 768)` ;
2. `h` part en `encoder_hidden_states`, avec un masque **tout à 1** ;
3. les entrées du décodeur sont les jetons EnCodec de la vraie musique **décalés d'un pas** (jeton de départ
   2048 en tête) — c'est donc bien une prédiction du jeton suivant ;
4. entropie croisée par livre de codes, moyennée sur les 4 livres (c'est ce que fait MusicGen lui-même, et
   AudioCraft avant lui).

On construit le décalage à la main plutôt que de laisser `labels=` le faire : `config.decoder.decoder_start_token_id`
vaut `None` dans le dépôt de `musicgen-small`, et la fonction de transformers lève une erreur. On prend donc
`generation_config.decoder_start_token_id` (= 2048).

MusicGen est chargé avec `requires_grad_(False)` et en `eval()`. Le gradient traverse quand même ses poids pour
atteindre `h`, puis la couche, puis z.

### Les jetons EnCodec, précalculés

Comme les vecteurs CLAP et bge : un `.npz` écrit une fois, relu par l'entraînement.

- **10 s par musique**, le même extrait que CLAP (milieu du morceau, ou début de la tranche légendée pour JMC :
  `features.debut_extrait`, réutilisé tel quel). 10 s à 50 Hz = **500 pas**.
- **32 kHz mono** — c'est la fréquence de MusicGen, pas les 48 kHz de CLAP. C'est le seul vrai piège du
  décodage ; `decoder_32k` reprend la commande ffmpeg de `code/features/audio_clap.py` avec `-ar 32000`.
- **4 livres de codes**, valeurs 0 à 2047 → `uint16`.
- Décodage ffmpeg dans 8 processus (`Pool`, créé **avant** CUDA, comme `audio_clap.py`), EnCodec sur la carte.
- Le fichier contient `id`, `codes`, `longueur` et `z`. Toutes les musiques ont 500 pas : les morceaux plus courts
  que 10 s sont **complétés par le jeton de remplissage 2048**, que MusicGen remplace lui-même par −100 dans la
  perte — ces pas ne comptent donc pas. `longueur` dit combien de pas sont réels. (Prendre à la place le minimum
  sur toute la collection écraserait tout le monde à la longueur du morceau le plus court.)
- Le z vient de `demo/musiques.npz` quand il y est (déjà centré par `moy_audio` et normalisé) ; sinon il est
  recalculé par CLAP → projecteur → centrage, par la même recette. Pour la v2, le z sera celui du nouveau tronc
  commun : **seules les colonnes `id`, `codes` et `longueur` comptent vraiment**, `z` n'est là que pour pouvoir
  essayer sans attendre.

**Taille** : 500 × 4 × 2 octets = 3,9 ko par musique, soit **198 Mo** pour 49 409 musiques (plus 51 Mo de z). On
reste donc sur **toutes** les musiques de la démo, sans sous-ensemble. À titre de comparaison, le même calcul avec
30 s par musique ferait 593 Mo, et sur les 429 736 musiques de `unifie/` (10 s) 1,7 Go — encore tenable si la v2
veut aller au-delà des 49 409.

### Générer : la branche nulle du guidage

Pour générer, MusicGen double le lot et met une branche **nulle** (vecteurs à zéro, masque à zéro) pour le
guidage sans classifieur. Quand on lui passe `encoder_outputs` soi-même, il ne le fait plus : `generer_vecteurs`
le fait donc explicitement, et passe un `input_ids` factice de forme `(B, 1)` pour que `generate` déduise la bonne
taille de lot.

**Vérification** : en donnant à cette voie les vrais vecteurs T5 d'un prompt (`mg.text_encoder(...)`), on obtient
avec la même graine un audio **bit à bit identique** à `mg.generate(**processeur(text=[prompt]))`. La plomberie
est donc exacte, et la seule différence avec la démo actuelle est l'origine des vecteurs.

### Le repère « nom brut »

`generer_nom_brut` (mode `brut`) donne le nom anglais de l'odeur tel quel à MusicGen, sans passer par z. Ce n'est
pas l'ancienne architecture : c'est le point de comparaison externe qui répond à « à quoi sert le modèle ». Le
script deepeirb le lance sur les 10 noms du test d'écoute (`evaluation_humaine/extraits.csv`, colonnes `requete`
et `graine`), 8 s, mêmes graines que le test d'écoute.

## Ce qui a été vérifié, et avec quels chiffres

Tout sur le PC, en CPU.

| vérification | résultat |
|---|---|
| EnCodec sur un fichier de 10 s | `(500, 4)` jetons, valeurs < 2048 |
| voie « vecteurs » contre voie « texte », mêmes vecteurs T5, même graine | audio identique (écart max 0,0) |
| gradient jusqu'à z | `|dL/dz|` max 2,6 × 10⁻⁴ ; `|dL/dW|` couche 1 : 1,5 × 10⁻³ |
| MusicGen reste gelé | 0 paramètre avec gradient après `backward()` |
| perte d'un décodeur non entraîné, 1 exemple | 5,95 (hasard : ln 2048 = 7,63) |
| la perte descend quand on optimise la couche seule | 4,967 → 4,307 en 10 époques, voir ci-dessous |

**Petit surapprentissage local.** 27 audios du PC (les 20 extraits du test d'écoute, les 5 générations de la démo
et les 2 exemples), T = 150 jetons (3 s), lots de 9, AdamW 10⁻³, 10 époques, CPU :

| époque | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| perte | 4,967 | 4,791 | 4,662 | 4,561 | 4,491 | 4,436 | 4,396 | 4,362 | 4,331 | 4,307 |

2 067 s au total (3 pas par époque), mais les temps par époque sont inutilisables : la machine était partagée avec
un autre agent, et ils vont de 200 s à 56 s selon la charge. Une seconde passe plus petite (T = 50, lots de 3) a
donné la même allure : 5,064 → 4,543 en 4 époques.

Ça ne mesure rien de musical — 27 exemples dont 25 sont eux-mêmes des sorties de MusicGen — mais la perte **baisse
régulièrement** quand on n'optimise que la couche d'entrée, sans plateau au bout de 10 époques, et la boucle tourne
de bout en bout.

**Génération depuis z.** Avec une couche non entraînée : `h` de forme `(1, 8, 768)` → audio `(1, 1, 62080)`,
soit 1,94 s à 32 kHz, écrit en wav. À l'initialisation, `h` a un écart-type de 0,021 contre ~0,26 pour une sortie
de T5 : un décodeur non entraîné équivaut donc presque à « pas de conditionnement ». C'est cohérent avec la perte
de départ, et c'est à la couche d'apprendre son échelle.

## Coût d'un pas

Mesuré sur le PC, en CPU, avec `musique.py cout` (lot de taille B, T = 500 jetons = 10 s, fp32) :

| lot | T | temps par pas (CPU) |
|---|---|---|
| 1 | 500 | 23,4 s |
| 2 | 500 | 33,5 s |

Ce sont les seuls temps propres : la machine était ensuite partagée avec un autre agent, et les mesures faites
pendant l'entraînement d'essai (lots de 3 ou 9) varient d'un facteur 4 selon la charge.

La carte locale (RTX A500, 4 Go) n'a pas pu être utilisée : ollama en occupait 3,5 Go sur 4. Le pic mémoire GPU
n'a donc **pas** été mesuré — c'est ce que fait l'étape 2 de `musique_deepeirb.sh`, à lancer là-bas. (Au passage :
avec une carte pleine, un entraînement **sur CPU** plante quand même dans `AdamW.step()`, qui interroge
l'accélérateur ; en local il faut lancer avec `CUDA_VISIBLE_DEVICES=""`.)

**Estimation pour deepeirb** (cartes de 48 Go, à confirmer par la mesure) : le décodeur de `musicgen-small` fait
environ 300 M de paramètres ; un pas avant + arrière sur un lot de 16 séquences de 500 jetons représente de
l'ordre de 1,4 × 10¹³ opérations, soit **autour de 1 s par pas** sur une carte de cette classe. Les activations
gardées pour l'arrière sont de l'ordre du gigaoctet par exemple à T = 500 en fp32, donc un **lot de 16 à 32**
devrait passer, et davantage à T = 250. Une époque sur les 49 409 musiques en lot de 16 ferait ~3 100 pas, soit
**30 min à 1 h pour la seule branche musique**. Melissa a dit que le temps n'importait pas : on garde les 10 s par
musique et la perte exacte plutôt qu'une version tronquée, et `--t_max` permettra de raccourcir si la mémoire
coince.

## Écart au plan initial

- **Le plan de départ** était la voie (a) : entraîner la couche contre les **embeddings T5 de la légende** de la
  musique (régression MSE), ce qui évite de faire tourner MusicGen à l'entraînement. Elle a été écrite, mesurée
  (les légendes de `musiques.npz` font 33 jetons T5 en médiane, donc L = 8 ou 16 les tronque beaucoup) puis
  **abandonnée sur décision de Melissa** : z ne doit pas apprendre à imiter la représentation d'un autre modèle,
  et une cible intermédiaire ajoute une étape entre z et le son. Le mode `cibles` qui précalculait ces embeddings
  a été supprimé.
- **La comparaison « z / prompt propre / nom brut »** demandée au départ n'existe plus non plus : le prompt
  construit à la main (`prompt_propre` de l'étape 10) appartient à la v1. Seul le **nom brut** reste, comme
  repère externe.
- **L'entraînement autonome de la couche sur un z figé** (le modèle actuel gelé) n'est pas conservé : il n'y aura
  qu'un seul modèle, la v2 de bout en bout. Le surapprentissage local ci-dessus en est le seul reste, comme test.

## Limites

- **Pas de motif de décalage entre livres de codes.** MusicGen s'entraîne normalement avec le *delay pattern*
  (chaque livre décalé d'un pas de plus), et il l'applique à la génération. Ici la perte est calculée sans lui :
  les 4 livres sont prédits au même instant. Comme seule la couche d'entrée s'apprend, le signal « quel
  conditionnement rend ces jetons probables » reste valable, mais il y a un décalage avec la génération. C'est le
  premier point à reprendre si les extraits déçoivent.
- **Pas de dropout du conditionnement.** MusicGen a été entraîné en effaçant parfois le texte, ce qui donne un
  sens à la branche nulle du guidage. Notre couche ne voit jamais ce cas : à la génération, `guidance_scale = 3`
  extrapole donc à partir d'un point que l'entraînement n'a pas visité. Si c'est gênant, il faudra soit baisser le
  guidage, soit effacer z de temps en temps pendant l'entraînement.
- **La perte de départ est déjà basse** (5,95 contre 7,63 au hasard) : le conditionnement ne joue que sur une
  petite part de la perte. Une baisse en apparence faible peut quand même changer beaucoup le son, et inversement.
  Il faudra écouter, pas seulement lire la courbe.
- **10 s par musique** : la couche n'apprend jamais à conditionner au-delà de 10 s, alors que la démo génère 8 à
  10 s. Ça tombe juste, mais ça ne monte pas.
- **Aucune mesure sur carte** : tous les coûts viennent du CPU. L'estimation pour deepeirb est un calcul, pas une
  mesure.
- **Le z des `codes.npz`** est celui du modèle actuel. Il ne sert qu'aux essais ; la v2 recalculera le sien.

## Fichiers

- `code/decodeurs/musique.py` : la classe et les quatre modes.
- `code/decodeurs/musique_deepeirb.sh` : jetons EnCodec de toutes les musiques, coût d'un pas sur la carte
  (T = 500 et T = 250), et les 10 repères « nom brut ». Copie dans
  `/data1/mcolin006/odeur-musique/envoi_decodeurs/musique/` les **logs seulement** (ni wav, ni `.pt`, ni
  `codes.npz`).
- `resultats/decodeurs/musique/` : `codes.npz` (198 Mo, sur deepeirb), `cout_500.log`, `cout_250.log`,
  `codes.log`, `brut.log`, `wav_brut/`.

## Ce qui reste à lancer sur deepeirb

```bash
cd code/decodeurs
setsid nohup bash musique_deepeirb.sh > /dev/null 2>&1 < /dev/null &
```

1. `musique.py codes` : les 49 409 musiques (décodage ffmpeg dans 8 processus + EnCodec sur carte).
2. `musique.py cout` : **les vrais chiffres** de temps et de pic mémoire par taille de lot, qui fixeront le lot de
   l'entraînement conjoint.
3. Les 10 extraits « nom brut » du repère externe.
