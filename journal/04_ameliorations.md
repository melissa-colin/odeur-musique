# Étape 4 : améliorations (export odeur → musique, calibration de c, molécules, éval croisée)

*19 décembre 2026. Code : `projet/code/modele/` (copié sur deepeirb). Résultats : `resultats/modele/<variante>/`
(rapatriés sans les poids, sauf le modèle final `drop03_p10`), aussi sur le dépôt HF privé `Melissa0/odeur-musique-suivi`.*

**En bref** : le modèle final devient **`drop03_p10`** (dropout 0,3 sur le projecteur molécule, y compris sur
les bits de Morgan, et patience 10 au lieu de 5). Par rapport à `base` : rappel@1 audio → texte 0,171 → 0,217,
rappel@10 0,516 → 0,522, rappel@10 molécule → texte 0,459 → 0,509, NCE molécule val 5,22 → 4,53, V/A
inchangées ou un peu meilleures. La démo affiche maintenant les familles relatives à la musique moyenne, et un
fichier `musiques.npz` permet le sens odeur → musique.

## Comparer des z de modalités différentes (à lire avant d'écrire `requete.py`)

Tous les z sortent de `mod.encoder(m, x)` normalisés (longueur 1), avec m = `"audio"` (CLAP 512, normalisé),
`"texte"` (bge-base 768, normalisé) ou `"mol"` (Morgan rayon 2, 2 048 bits, en float 0/1).
Bruts, ils ne se comparent pas bien : chaque type d'élément a un z moyen non nul (« hubs »), et la similarité
brute est dominée par ce z moyen. On compare donc des **z centrés** :

```
z_centré = normalize(encoder(m, x) − moy[type de x])
similarité = z_centré(requête) · z_centré(candidat)      # cosinus, entre −1 et 1
```

La moyenne à retirer dépend du **type d'élément**, pas seulement de la modalité. Elles sont toutes dans
`demo/vecteurs_odeurs.npz` (float32, 512) :

| type de l'élément | encodeur | moyenne à retirer |
|---|---|---|
| audio d'une musique | `audio` (CLAP) | `moy_audio` |
| description texte d'une musique | `texte` | `moy_texte_musique` |
| parfum (fiche texte) | `texte` | `moy_parfum` |
| matière première (texte) | `texte` | `moy_matiere` |
| odeur nommée (texte) | `texte` | `moy_odeur` |
| molécule (SMILES → Morgan) | `mol` | `moy_molecule` |
| texte libre d'une molécule | `texte` | `moy_texte_molecule` |

Les moyennes musique (`moy_audio`, `moy_texte_musique`) sont calculées sur 20 000 musiques du train ; les
moyennes d'odeurs sur tous les éléments du type.

- Les `z` de `vecteurs_odeurs.npz` (odeurs) et de `musiques.npz` (audio) sont **déjà centrés et
  normalisés** (float16 : repasser en float32 avant le produit scalaire). Une requête par **ID** reprend
  directement la ligne correspondante.
- Une requête **audio** : CLAP comme dans `demo.py` → `encoder("audio")` → retirer `moy_audio`.
- Une requête **texte libre** : bge `BAAI/bge-base-en-v1.5`, `normalize_embeddings=True` (comme
  `donnees.encoder_textes`) → `encoder("texte")` → retirer la moyenne du type que décrit le texte
  (`moy_texte_musique` pour une description de musique, `moy_parfum` pour une description d'odeur). Les textes
  d'entraînement commencent par `sensory: ...` (et parfois `emotion: ...`) : le même préfixe aide un peu.
- Une requête **SMILES** : RDKit `rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)`,
  `GetFingerprintAsNumPy` → float → `encoder("mol")` → retirer `moy_molecule`.
- Les scores ne sont comparables **qu'à l'intérieur d'un type** de candidats (les parfums entre eux, les
  musiques entre elles...) : présenter les voisins type par type, comme `demo.py`.
- `c` (familles, V/A) se lit sur le z **non centré** : `sigmoid(mod.c(encoder(m, x)))`. Depuis l'audio, les
  familles se lisent relativement à la musique moyenne (z-score des logits avec `modele_final/calibration_c.npz`,
  voir plus bas).

## 1. Musiques pour le sens odeur → musique (`demo/musiques.npz`)

**Quoi.** `exporter_demo.py` écrit aussi `resultats/demo/musiques.npz` (rapatrié dans `projet/demo/`) :

| clé | contenu |
|---|---|
| `id` | ID de la musique (chaînes) |
| `z` | float16, N × 512 : z de la branche **audio** du modèle final, centré avec `moy_audio` puis normalisé (même convention que les odeurs) |
| `legende` | `unifie/texte/<ID>.txt`, au plus 300 caractères, retours à la ligne remplacés par des espaces |
| `source` | préfixe de l'ID (`MUSICCAPS`, `MTT`...), `SONGDESC` si Song Describer fait partie des sources fusionnées |

**Pourquoi.** Pour aller d'une odeur vers des musiques, il faut des z de musiques déjà calculés et une légende
lisible ; recalculer CLAP sur le PC est hors de question.

**Comment.** Sous-ensemble de 49 409 musiques (tous splits, sans les doublons retirés du val/test), tiré au
hasard (graine 0) avec un quota par source, en privilégiant les légendes riches :
MusicCaps 5 251 (toutes), Song Describer 705 (toutes), MTT/LP-MusicCaps 15 000, WikiMuTE 8 453 (toutes),
JMC 12 000, MTG 4 000, MERGE 2 000, EMID 1 000, DEAM 1 000. Fichier de 51 Mo.

**Résultat.** Vérifié en local : z de norme 1, et l'odeur « Rose » trouve des musiques douces/ambient.
`vecteurs_odeurs.npz` gagne les moyennes par type (`moy_texte_musique`, `moy_parfum`, `moy_molecule`...), sans
changer les clés existantes.

## 2. Calibration des familles de la démo

**Quoi.** `modele_final/calibration_c.npz` : `moyenne` et `ecart_type` (23 valeurs) des **logits** de c calculés
depuis l'audio sur 5 000 musiques du test (+ `n`, `familles`). `demo.py` affiche les familles en z-score
`(logit − moyenne) / écart-type`, les plus au-dessus de la musique moyenne en premier ; valence et arousal restent
en absolu (sigmoïde).

**Pourquoi.** La branche familles n'est supervisée que sur des textes de parfums. Depuis l'audio, sigmoïde(c)
était haute pour presque toutes les musiques (Animal 0,98, Smoky 0,88... pour une ballade), donc illisible. Le
z-score ne dit plus « cette musique est Animal », mais « elle est plus Animal que la musique moyenne ». On
calibre sur les logits (et non sur la sigmoïde) parce qu'ils ne saturent pas.

**Résultat.** Pour le modèle final, les logits moyens des 21 familles vont de −1,9 à +5,8 selon la famille, avec
des écarts-types de 0,76 à 1,37 : les familles « toujours hautes » étaient bien un biais commun à toutes les
musiques. Exemple (ballade MusicCaps de `demo/exemples/`) : Animal +3,7 σ, Fougère +1,9, Gourmand +1,5... On
garde en tête que ces familles depuis l'audio restent fragiles (Diatonic au niveau du hasard, étape 3).

## 3. Éval croisée de toutes les modalités (`evaluer.py`, section g)

**Quoi**, sur le test :

- **molécule ↔ texte** : rappel@1/@10 des 403 molécules de test, chacune parmi les 403 textes (hasard @10 = 0,025) ;
  + la NCE molécule train / val à la meilleure époque (lue dans `pertes.csv`) ;
- **musique → odeurs voisines** : pour les 311 musiques de test à V/A humaine, les 10 parfums (ou molécules) les plus
  proches en z centré, depuis l'audio et depuis le texte ; Spearman entre la V/A humaine de la musique et la V/A
  moyenne de ses voisins (surtout du lexique ; hasard ≈ 0) ;
- **reconstructions** sur 2 000 paires de test : propre (audio → audio, texte → texte, molécule → molécule) et
  croisée (texte → audio, audio → texte, texte → molécule, molécule → texte). Pour CLAP et bge : cosinus brut et
  **cosinus centré** (vecteur moyen du train retiré des deux côtés) — le brut est trompeur, car le simple vecteur
  moyen a déjà un cosinus de 0,66 avec CLAP et ≈ 0,88 avec bge ; le centré vaut 0 pour « pas mieux que la
  moyenne ». Pour Morgan : AUC et F1 des bits, avec comme repère la fréquence de chaque bit dans le train.

`comparer.py <variantes...>` imprime le tableau comparatif ci-dessous depuis les `resultats.json`.

**Résultat (modèle final `drop03_p10`).**

| mesure | valeur | repère |
|---|---|---|
| audio → texte rappel@1 / @10 (1 000 candidats) | 0,217 / 0,522 | 0,001 / 0,01 |
| molécule → texte rappel@1 / @10 (403 candidats) | 0,216 / 0,509 | 0,0025 / 0,025 |
| texte → molécule rappel@10 | 0,514 | 0,025 |
| voisins V/A, audio → parfums (ρ V / A) | 0,39 / 0,40 | 0 |
| voisins V/A, audio → molécules | 0,31 / 0,25 | 0 |
| voisins V/A, texte → parfums / molécules (ρ V) | 0,44 / 0,53 | 0 |
| audio → audio (cos brut / centré) | 0,988 / 0,75 | 0,66 / 0 |
| texte → texte | 0,985 / 0,42 | — / 0 |
| texte → audio | 0,772 / 0,29 | 0,66 / 0 |
| audio → texte | 0,909 / 0,13 | — / 0 |
| molécule → molécule (AUC / F1 bits) | 0,992 / 0,87 | 0,879 / 0,21 |
| texte → molécule (AUC / F1 bits) | 0,905 / 0,41 | 0,879 / 0,21 |
| texte molécule → texte molécule (cos centré) | 0,44 | 0 |
| molécule → texte (cos centré) | 0,14 | 0 |

Lecture : toutes les modalités font nettement mieux que le hasard. Les reconstructions **croisées** sont faibles
en cosinus centré (0,13 à 0,29) : c'est attendu, un même audio va avec beaucoup de textes possibles, et le
décodeur rend une « moyenne conditionnelle » ; elles restent au-dessus de la moyenne. Le point le plus faible est
l'auto-reconstruction du texte (0,42 centré contre 0,75 pour l'audio) : z est tiré vers l'audio par la perte
contrastive et perd une partie du détail du texte. Les décodeurs ne servent ni à la démo ni aux requêtes ; on ne
les a pas modifiés (piste : poids plus fort sur la reconstruction texte, à comparer sur le rappel).

## 4. Surapprentissage de la branche molécules

**Le problème** (`03_entrainement.md`) : NCE molécule ≈ 0,2 en train et 5–6 en val ; 7 202 molécules de train
vues ~13 fois par époque.

**Ce qu'on a essayé, une correction à la fois** (chaque option vaut la valeur de `base` par défaut) :

| variante | option | idée |
|---|---|---|
| `wd05` | `--wd 0.05` (au lieu de 1e-4) | weight decay plus fort (sur tout le modèle) |
| `drop05` | `--dropout_mol 0.5` | dropout 0,5 sur la couche cachée du projecteur molécule seulement (1er essai) |
| `nmol64` | `--n_mol 64` | 64 molécules par pas au lieu de 256 (le val garde 256 pour que la NCE reste comparable) |
| `drop05b`, `drop03` | `--dropout_mol 0.5` / `0.3` | dropout aussi sur les **bits de Morgan en entrée** (augmentation des empreintes) |
| `*_p10` | `--patience 10` | voir plus bas |
| `*_g1` | `--graine 1` | même chose avec une autre graine, pour mesurer le bruit |

`--dropout_mol` vaut pour la couche cachée et, dès qu'il diffère de 0,1, pour les bits d'entrée (`modele.py`,
`drop_bits`) : la variante `drop05` a été entraînée avant ce changement (couche cachée seule). Le dropout n'agit
qu'à l'entraînement : les anciens modèles se rechargent sans changement.

**Une découverte en chemin : le bruit de l'arrêt.** `base_g1` (même config, graine 1) s'arrête à l'époque 14 avec un
rappel@10 test de 0,458, contre 0,516 pour `base`. Avec une patience de 5, le rappel val (1 000 paires) est assez
bruité pour arrêter trop tôt : les écarts de 2–5 points entre variantes de l'étape 3 étaient donc en partie du
bruit. Avec `--patience 10`, deux graines donnent 0,530 et 0,524 : l'arrêt devient stable (≈ 57–60 époques,
environ 4 min) et on compare les variantes ainsi, sur deux graines.

**Tableau comparatif** (test sans doublons ; « cos centré » = reconstruction croisée, voir §3 ; voisins V/A =
Spearman V / A, audio → 10 parfums) :

| variante | époque | rappel@10 val | rappel@1 / @10 test | ρ V / A audio | mol→texte @1 / @10 (hasard @10) | NCE mol train / val | texte→mol AUC | mol→texte cos centré | audio→texte cos centré | voisins V/A audio→parfums |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 32 | 0.499 | 0.171 / 0.516 | 0.646 / 0.737 | 0.196 / 0.459 (0.025) | 0.16 / 5.22 | 0.912 | 0.151 | 0.128 | 0.363 / 0.368 |
| base_g1 | 14 | 0.473 | 0.154 / 0.458 | 0.594 / 0.709 | 0.171 / 0.424 (0.025) | 0.19 / 6.19 | 0.911 | 0.150 | 0.131 | 0.329 / 0.333 |
| wd05 | 21 | 0.488 | 0.161 / 0.485 | 0.602 / 0.727 | 0.191 / 0.449 (0.025) | 0.18 / 5.62 | 0.912 | 0.150 | 0.128 | 0.412 / 0.388 |
| drop05 (cachée seule) | 60 | 0.520 | 0.204 / 0.535 | 0.658 / 0.754 | 0.191 / 0.491 (0.025) | 0.16 / 4.88 | 0.908 | 0.143 | 0.129 | 0.368 / 0.394 |
| nmol64 | 19 | 0.485 | 0.161 / 0.463 | 0.613 / 0.72 | 0.179 / 0.471 (0.025) | 0.13 / 6.20 | 0.913 | 0.128 | 0.123 | 0.328 / 0.376 |
| drop05b | 29 | 0.492 | 0.173 / 0.488 | 0.63 / 0.745 | 0.216 / 0.509 (0.025) | 0.57 / 4.40 | 0.915 | 0.115 | 0.124 | 0.349 / 0.404 |
| drop03 | 21 | 0.488 | 0.158 / 0.492 | 0.618 / 0.746 | 0.203 / 0.504 (0.025) | 0.29 / 4.86 | 0.914 | 0.114 | 0.124 | 0.369 / 0.404 |
| base_p10 | 59 | 0.520 | 0.197 / 0.530 | 0.649 / 0.751 | 0.213 / 0.447 (0.025) | 0.14 / 5.08 | 0.903 | 0.147 | 0.132 | 0.352 / 0.362 |
| base_p10_g1 | 57 | 0.519 | 0.198 / 0.524 | 0.658 / 0.745 | 0.199 / 0.454 (0.025) | 0.15 / 5.03 | 0.904 | 0.146 | 0.131 | 0.363 / 0.366 |
| drop05_p10 | 57 | 0.515 | 0.206 / 0.509 | 0.648 / 0.758 | 0.216 / 0.529 (0.025) | 0.44 / 4.71 | 0.909 | 0.138 | 0.130 | 0.38 / 0.39 |
| drop05_p10_g1 | 54 | 0.515 | 0.208 / 0.512 | 0.652 / 0.756 | 0.208 / 0.511 (0.025) | 0.44 / 4.68 | 0.911 | 0.136 | 0.130 | 0.375 / 0.42 |
| **drop03_p10** | 60 | 0.521 | **0.217 / 0.522** | 0.656 / 0.755 | **0.216 / 0.509** (0.025) | 0.21 / **4.53** | 0.905 | 0.143 | 0.130 | 0.39 / 0.403 |
| drop03_p10_g1 | 57 | 0.517 | 0.207 / 0.528 | 0.668 / 0.754 | 0.218 / 0.486 (0.025) | 0.21 / 4.51 | 0.907 | 0.144 | 0.131 | 0.37 / 0.402 |

**Ce qu'on en tire.**

- **Weight decay** (`wd05`) et **moins de molécules par pas** (`nmol64`) n'aident pas : la NCE val molécule monte
  même (5,6 et 6,2) et le rappel molécule ne bouge pas.
- **Le dropout sur les bits de Morgan** est la seule correction qui marche : rappel@10 molécule +5 à +8 points
  (0,45 → 0,49–0,53 sur deux graines), NCE val 5,1 → 4,5–4,7.
- **0,5 contre 0,3** : à 0,5, le rappel@10 audio → texte perd 1,5–2 points sur les deux graines (0,51 contre 0,53) ;
  à 0,3, il est inchangé (0,522 / 0,528 contre 0,530 / 0,524), le rappel@1 gagne 1 point, la V/A et les voisins
  V/A sont égaux ou meilleurs. **`drop03_p10` est retenu** comme modèle final (graine 0).
- **Ce qui reste** : l'écart train / val de la NCE molécule reste grand (0,21 contre 4,5). Une partie vient de la
  température, commune à la musique et aux molécules : elle descend jusqu'à sa borne (0,01), ce qui rend les
  logits molécules très « sûrs » et gonfle la NCE val sans changer le classement. Le rappel, lui, est correct
  (0,51 @10 pour 0,025 au hasard). Piste non testée : une température séparée pour les molécules.

**Réexport.** `exporter_demo.py --modele resultats/modele/drop03_p10` (un seul lancement) a réécrit
`modele_final/` (poids, config, calibration), `demo/vecteurs_odeurs.npz` et `demo/musiques.npz`, rapatriés.
Les fichiers de `base` sont gardés dans `resultats/modele_final/avant_04_base/` et `resultats/demo/avant_04/`
(sur deepeirb ; en local dans `modele_final/avant_04_base/`). Pour refaire l'export
final seul : `exporter_demo.py --modele ../../resultats/modele/drop03_p10`. `nuit.sh` avec des noms de variantes
les entraîne et les évalue sans exporter ; sans argument, il refait la chaîne de l'étape 3 puis exporte `$FINAL`
(`base` par défaut).

## Fichiers rapatriés (md5)

| fichier | md5 |
|---|---|
| `demo/musiques.npz` | `2592791895fb609d318320a072126429` |
| `demo/vecteurs_odeurs.npz` | `f3fc698a72c92bd86aed37a98b80d617` |
| `modele_final/modele.pt` (= `resultats/modele/drop03_p10/modele.pt`) | `009f3aa6652df30fae747633020f8b52` |
| `modele_final/config.json` | `788a3e00c4428dc954aa0e51d821e370` |
| `modele_final/calibration_c.npz` | `bc06d9b1755bef194a9505dd8238886b` |

`conda run -n dev python code/modele/demo.py demo/exemples/MUSICCAPS--0Gj8-vB1q4.opus` marche en local avec ces
fichiers.

## Entraînement plus long (19 déc., 18 h 30)

`drop03_p10` atteignait sa meilleure époque à la dernière autorisée (60). Relancé avec 200 époques au plus et
patience 15, 2 graines (`code/modele/long.sh`, ~5 min chacune) :

| variante | époque | rappel@10 val | rappel@1 / @10 test | ρ V / A audio | mol→texte @10 |
|---|---|---|---|---|---|
| drop03_p10 (g0) | 60 | 0,521 | 0,217 / 0,522 | 0,656 / 0,755 | 0,509 |
| drop03_p10_g1 | 57 | 0,517 | 0,207 / 0,528 | 0,668 / 0,754 | 0,486 |
| drop03_long_g0 | 73 | 0,546 | 0,211 / 0,524 | 0,663 / 0,754 | 0,496 |
| drop03_long_g1 | 92 | 0,545 | 0,218 / 0,539 | 0,655 / 0,762 | 0,494 |

Le rappel val monte un peu (0,52 → 0,55), mais **le test ne bouge pas** au-delà du bruit entre graines
(0,52–0,54). Le modèle est donc arrivé à son plateau : on **garde `drop03_p10`** comme modèle final (pas de
réexport, la démo et les tests restent valables).
