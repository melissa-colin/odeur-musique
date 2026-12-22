# Étape 11 : musique → odeur avec la règle inverse (aigu → frais, grave → chaud)

*21–22 décembre 2026 (soir). Code : `code/modele/regle_musique.py` (règle, hauteur en numpy),
`code/musique_odeur/` (`evaluer.py`, `deepeirb.py`, `exemples.sh`, `lance.sh`, `figure.py`), et `requete.py`.
Résultats : `resultats/musique_vers_odeur/` (json, exemples, figure `musique_vers_odeur.png`).*

**Important : le travail a commencé à 23 h 40, après la coupure du SSH (14 h).** Rien n'a tourné sur deepeirb.
Tout ce qui est mesuré ici l'a été **sur le PC**, avec les fichiers déjà rapatriés (`demo/`, `modele_final/`,
`resultats/`). Les évaluations qui demandent les données brutes de deepeirb (Mesz par improvisation, pubs, V/A
humaine du test, 372 extraits de l'étape 10, tests complets de la démo) sont **écrites mais pas lancées** :
voir « Ce qui reste ».

**En bref**

- **Mesz au niveau arôme (le seul test avec vérité humaine fait ici)** : la règle **n'aide pas** avec la
  standardisation fixée a priori (rang du bon arôme 10,2 → 11,4 en LOAO ; hasard 10,5). Avec la hauteur
  standardisée sur les 20 arômes, 10,2 → 9,35 (LOAO, p = 0,11 ; nul LOAO 10,9) : tendance, non significative.
- **Musiques générées de la démo (10 wav)** : voisins du bon côté frais/chaud 0,41 → 0,74 (score frais des
  parfums), 0,52 → 0,64 (familles Parfumo). Hasard 0,5. Très petit échantillon.
- **Cohérence (2 000 musiques de la démo)** : avant la règle, la hauteur suit déjà un peu la fraîcheur Parfumo des
  parfums voisins (ρ = 0,16). Après, ρ = 0,68, mais c'est en partie construit. Coût : 77 % du top-10 change, le
  cosinus moyen des voisins passe de 0,270 à 0,246. La V/A prédite des voisins reste proche (ρ avant/après
  0,86 / 0,89). La V/A **humaine** n'a pas pu être mesurée (deepeirb).
- **Familles par vote des 10 parfums voisins** : sur Diatonic (7 modes, centré), r = 0,49 (p exact = 0,07)
  contre 0,16 pour c (p = 0,24). Mais avec 50 voisins, r = 0,01 : fragile. Le test principal (panel Mesz par
  arôme) reste à faire sur deepeirb.
- **Intégration** : dans `requete.py`, la hauteur, le score frais–chaud prédit de la musique et les familles par
  vote sont **toujours affichés** pour une requête musique (`--audio`, ou `--id` d'une musique). Le
  **reclassement** des odeurs voisines est **optionnel** (`--regle_musique`), pas par défaut : il n'est pas
  meilleur sur le seul test humain disponible. `--sans_regle_hauteur` le désactive aussi.

## Pourquoi

Dans le sens musique → odeur, il ne passe que l'émotion (V/A audio contre V/A des parfums voisins : ρ 0,39 /
0,40 ; pubs : pas mieux que la V/A ; Mesz : le hasard, rang 10,3 sur 20). Les familles prédites depuis l'audio
sont quasi constantes. Dans l'autre sens, la règle frais ↔ aigu apprise des humains a fait marcher la génération
(étape 10). On essaie donc la même règle à l'envers : une musique aiguë devrait évoquer une odeur fraîche, une
grave une odeur chaude.

## Comment

**Hauteur.** La même mesure que `audio_desc.py` : à chaque trame, le pic `piptrack` le plus fort entre 50 Hz et
2 kHz, moyenne en MIDI pondérée par la magnitude. Elle est réécrite en numpy dans `regle_musique.py`, car l'env
`odeur` n'a pas librosa. Vérification : identique à librosa à 1e-6 près, et égale à la valeur stockée dans
`musiques_desc.npy` (DEAM-10 : 61,834).

**Score frais–chaud de la musique (une seule pente).**
`frais_musique = PENTE · (h − 58,1) / 10,2`. 58,1 ± 10,2 MIDI est la hauteur des 49 398 musiques de la démo
(fixé a priori). La pente est calée **hors de toute évaluation** : sur les 33 extraits « forte » des 11 requêtes
hors Mesz de l'étape 10, où le côté frais/chaud demandé est connu. Moindres carrés sans constante du score
demandé sur la hauteur standardisée : **PENTE = 0,70** (ρ = 0,63). Pour information, sur les extraits « sans »
la pente serait −0,23 : sans les mots de registre, MusicGen ne suit pas.

**Reclassement.** `score = cos(z) − β · |frais_musique − score_frais(odeur)|`, appliqué aux 50 meilleurs
cosinus (pour ne pas sortir des voisins). `score_frais(odeur)` est le score de `requete.py` (Σ logits Fresh,
Citrus, Green, Aquatic − Σ logits Woody, Oriental, Gourmand, Resinous, Smoky, Leathery), calculé depuis le c de
chaque odeur de `vecteurs_odeurs.npz` et standardisé sur les parfums.

**Choix de β : sur Mesz seulement.** Grille {0 ; 0,005 ; … ; 1}. Pour le rapport Mesz, β est choisi en LOAO
(sur les 19 autres arômes). Pour tout le reste (cohérence, musiques générées, Diatonic, démo), on prend le β
choisi sur les 20 arômes : **β = 0,5** (version « hauteur standardisée dans la collection »). Avec la version
globale, Mesz choisit β = 0,005, c'est-à-dire presque pas de règle.

**Familles par vote.** Moyenne des familles Parfumo (lues dans les noms exportés, « [Fresh, Woody] » ; 23 556
parfums sur 50 983 en ont) des 10 parfums voisins qui ont des familles, moins la moyenne de tous les parfums.
k = 10 a été fixé avant de regarder les résultats.

## Résultats

### Mesz au niveau arôme (`evaluer.py mesz_arome`)

On part de la matrice de l'étape 8 (`resultats/mesz/matrice_modele_final.npy`) : M[a, j] est le cosinus moyen
entre les 14 improvisations de l'arôme a et le texte « sensory: <arôme j> ». La hauteur est la moyenne des 14
improvisations (audio rendu, piptrack). `score_frais` vient du texte de l'arôme (étape 10). **Rien n'est appris
sur le panel.** Hasard : en mélangeant les arômes (10 000 permutations ; 2 000 pour la procédure LOAO entière).

| version | rang moyen du bon arôme (sur 20) | top-1 / top-3 | p |
|---|---|---|---|
| avant (cosinus seul) | 10,20 | 1 / 3 | 0,13 |
| règle, hauteur globale (a priori), β en LOAO | 11,40 | 1 / 2 | 0,44 (nul LOAO 11,6) |
| règle, hauteur standardisée sur les 20, β en LOAO | 9,35 | 0 / 3 | 0,11 (nul LOAO 10,9) |
| règle seule (sans cosinus), globale | 10,70 | — | — |
| hasard | 10,5 | 1 / 3 | — |

Grille β (rang sur les 20, non LOAO) : globale 10,1–10,7, jamais mieux que 10,1. Standardisée : 10,2 → 8,7
(β = 0,5).

**Lecture.**
- Avec la standardisation fixée a priori (sur les musiques de la démo), tout le piano de Mesz paraît « frais »
  (61–69 MIDI, au-dessus de la moyenne 58). La règle pousse alors tous les arômes vers les odeurs fraîches, et le
  rang se dégrade.
- En standardisant dans la collection (une improvisation aiguë **pour du piano**), on retrouve la tendance de
  l'étape 10 (ρ hauteur–score texte = 0,42), mais le gain (10,2 → 9,35) n'est pas significatif.
- Cette version a été vue après la version a priori : elle est à confirmer, par exemple au niveau improvisation
  ou sur une autre collection.

### Musiques générées de la démo (`evaluer.py generees`)

Il s'agit de 5 requêtes : agrumes + menthe et `test_agrumes` (frais) ; fumée + cuir, vanilline, rose + vanille
(chaud). On prend la version avec mots de registre (`demo/generations/`) et sans (`avant_10/`), soit 10 wav. On
mesure la part des 10 parfums voisins du bon côté.

| | sans règle | avec règle (β = 0,5) |
|---|---|---|
| signe du score frais du parfum | 0,41 | **0,74** |
| familles Parfumo (frais − chaud) | 0,52 | **0,64** |
| hasard | 0,5 | 0,5 |

- Sur les 5 wav générés avec les mots de registre : 0,46 → 0,96.
- Sur les 5 sans : 0,36 → 0,52. Deux ont une hauteur du mauvais côté (vanilline à 63 MIDI, agrumes à 47), et la
  règle les envoie alors du mauvais côté.
- La règle ne fait que transmettre la hauteur : elle marche quand la hauteur est du bon côté.

### Cohérence, 2 000 musiques de la démo (`evaluer.py coherence`)

Il s'agit de 2 000 musiques tirées au hasard parmi celles de `musiques.npz` qui ont une hauteur : MTT, JMC,
Wikimute… Ce n'est pas le split de test, qui est sur deepeirb.

| | avant | après |
|---|---|---|
| ρ frais musique ↔ score frais moyen des 10 voisins (circulaire) | 0,18 | 0,98 |
| ρ frais musique ↔ fraîcheur Parfumo des voisins (familles humaines) | 0,16 | 0,68 |
| cosinus moyen des 10 voisins | 0,270 | 0,246 |
| recouvrement du top-10 | — | 23,5 % |
| ρ (V/A prédite des voisins avant, après) | — | 0,86 / 0,89 |

- Le ρ = 0,16 **avant** la règle est intéressant : le modèle relie déjà un peu les musiques aiguës aux parfums
  frais, dans le sens humain.
- Après, la hausse est en grande partie construite (on reclasse justement sur ce critère).
- Le coût est réel : les voisins changent beaucoup. La V/A moyenne des voisins bouge peu, mais l'effet sur
  l'accord avec la **V/A humaine** (ρ 0,39 / 0,40) n'est pas mesuré.

### Familles par vote (`evaluer.py diatonic`)

Diatonic, exp. 2 : 7 modes de la même mélodie, votes Floral / Fresh / Oriental / Woody, centrés sur les 7 modes.
Le p exact est calculé sur 5 040 permutations des modes.

| prédiction | top-1 centré | r centré | p |
|---|---|---|---|
| c (branche interprétable) | 2/7 | 0,16 | 0,24 |
| **vote 10 voisins** | 2/7 | **0,49** | 0,07 |
| vote 10 voisins + règle | 1/7 | 0,27 | 0,21 |
| vote 50 voisins | 3/7 | 0,01 | 0,48 |
| vote 50 voisins + règle | 3/7 | 0,36 | 0,11 |

Le vote varie moins d'un mode à l'autre que c (écart-type 0,027 contre 0,058), mais dans un sens plus proche des
votes. Le résultat dépend fortement de k (0,49 à k = 10, 0,01 à k = 50) : on ne peut rien conclure de 7 modes.
Le vote est **affiché à côté** de c, pas à la place. Le test principal (panel Mesz par arôme : Floral,
Amaderado, Especiado, Frutal, Fresco-Cálido, Terroso, Seco-Dulce) est écrit (`deepeirb.py mesz`) mais pas lancé.

### Exemples (`exemples.sh`, `resultats/musique_vers_odeur/exemples/`)

| musique | hauteur | frais prédit | parfums voisins avant | après la règle |
|---|---|---|---|---|
| DEAM-10 (blues) | 65,3 | +0,50 | Faynt Pink Cheeks, Jimmy Choo Blossom (rose, vanille, praline) | La Colle Noire, Beach Fun, Escada Sexy Graffiti (fruits rouges) |
| MusicCaps -0Gj8 (ballade) | 67,4 | +0,64 | Mon Amie la Rose, Antiqua 20-20 | Boca Raton, Essência Ousada (« fresh notes »), Pure White Linen |
| généré « agrumes, menthe » | 78,4 | +1,39 | Ange ou Démon Tendre, Calandre | Lush yuzu, Odore Mio, Calandre, L'Eau d'Issey (agrumes) |
| généré `test_agrumes` | 87,0 | +1,99 | Afnan Retaj (boisé), « URL » | Avon cologne (bergamote, aquatique), Calandre, Zara little-lisboa (marin) |
| généré « fumée, cuir » | 45,8 | −0,85 | « URL », Najm Noir, Veilleur de Nuit | « URL », Périlleusement Vôtre (oud), Black Tar (gaïac, vétiver) |
| généré vanilline | 48,5 | −0,66 | Al Qurashi Night, Noces de Nerola | Afnan Abraaj, Retaj (boisés) |
| musique grave (MusicCaps s59pQGs7Q3E, drone) | 43,0 | −1,04 | Coveri pour Homme, Froggy's Fog Cinnamon | Noir Extreme, Deep Forest (tabac), Tobacco Sense |
| musique aiguë (MusicCaps bwHPVG6vbNQ, cordes) | 81,6 | +1,61 | Phantom Intense, Hayaati (encens, oud) | Foconero (citron, genévrier), Citrusy Magnolia |

Familles par vote, avant la règle : DEAM-10 Fruity, Sweet ; ballade Floral, Citrus ; « agrumes » Citrus ;
musique grave Spicy, Resinous, Gourmand ; musique aiguë Woody, Spicy. Après la règle, la musique aiguë passe à
Citrus et la grave à Spicy, Woody.

## Limites

- **SSH coupé** : pas de test sur les pubs, ni sur la V/A humaine, ni au niveau improvisation Mesz, ni sur les
  372 extraits. Les tests de la démo n'ont pas été relancés sur deepeirb. En local, `--audio` et `--id` marchent
  (env `dev`). `--texte`, `--smiles` et `--decoder` demandent bge et rdkit, absents du PC.
- **Mesz** : 20 moyennes, 14 pianistes. Le seul effet positif vient d'une standardisation choisie après coup.
- **β = 0,5 vient de cette même version.** Il est fort : il reclasse presque uniquement par la hauteur parmi les
  50 premiers cosinus.
- **Hauteur `piptrack`** grossière (pic spectral, pas une f0). Elle dépend du mixage, de la basse et de la
  batterie.
- **Circularité** : le ρ frais après la règle et le taux « score frais » mesurent ce qu'on optimise. Seules les
  familles Parfumo et le côté demandé dans le prompt sont des repères extérieurs.
- **Parfum « URL »** (« top notes, middle notes, base notes ») : c'est une ligne d'en-tête du scraping restée
  dans les parfums. C'est un hub qui sort souvent dans les voisins. À retirer de l'export.
- **Familles par vote** : seulement 46 % des parfums ont des familles Parfumo. Le résultat dépend de k.

## Ce qui reste (à lancer sur deepeirb, ou par la session Remote Control)

Rien n'est à rapatrier avant ces calculs. Depuis `code/musique_odeur/` (le code doit d'abord être copié sur
deepeirb, `rsync` du dossier `code/` vers `deepeirb:/data1/mcolin006/odeur-musique/code/`) :

```bash
setsid nohup bash lance.sh > /dev/null 2>&1 < /dev/null &   # ~15 min
```

`lance.sh` enchaîne :

1. `deepeirb.py pubs` : chanson → parfum parmi les 84, avant / après / règle seule (`pubs.json`). β et la pente
   ne sont pas appris sur les pubs.
2. `deepeirb.py coherence` : ρ V et ρ A entre la V/A humaine des musiques de test et la V/A des 10 parfums
   voisins, avant / après (`coherence_test.json`). Il ne garde que les musiques de test qui ont une hauteur dans
   `musiques_desc.npy`. Repère : 0,39 / 0,40.
3. `deepeirb.py mesz` : rangs par improvisation avant / après, plus les familles par vote contre c face au panel
   (`mesz_impro.json`, `mesz_familles_NE_PAS_POUSSER.csv`). Attention : β a été choisi sur ces mêmes arômes.
4. `deepeirb.py generees` : taux du bon côté sur les 276 extraits non neutres de l'étape 10 (`generees_372.json`).
   Seuls les sous-ensembles « mesz » sont indépendants de la pente.
5. `tests_demo.sh` (14 lancements, attendu : 0 échec) et `exemples.sh` avec l'env `odeur`.

**Règle de décision** : mettre `--regle_musique` par défaut seulement si les pubs ne baissent pas, si la V/A
humaine ne baisse pas de plus de 0,02, et si les extraits Mesz montrent un gain du bon côté. Sinon, garder
l'option.

Les fichiers dérivés de Mesz par arôme (`*_NE_PAS_POUSSER*`) ne vont pas sur HF.

## Fichiers

- `code/modele/regle_musique.py` : hauteur (numpy), `frais_musique`, `reclasser`, `familles_parfumo`,
  `familles_vote`, et les constantes `PENTE`, `BETA`, `N_RECLASSE`, `K_VOTE`.
- `code/modele/requete.py` : affichage de la hauteur, du score frais–chaud prédit et des familles par vote ;
  `--regle_musique`.
- `code/musique_odeur/` :
  - `evaluer.py` : calibrer, mesz_arome, coherence, generees, diatonic (PC) ;
  - `deepeirb.py` et `lance.sh` : la partie deepeirb ;
  - `exemples.sh` et `figure.py`.
- `resultats/musique_vers_odeur/` :
  - `calibrage.json`, `mesz_arome.json`, `coherence_demo.json`, `generees_demo.json`, `diatonic.json` ;
  - `musique_vers_odeur.png` ;
  - `exemples/*_avant.txt`, `*_apres.txt` ;
  - `mesz_arome_NE_PAS_POUSSER.csv`.

## Résultats sur deepeirb (22 déc., 10 h 30, via la session Remote Control)

Lancé par `lance_rc.sh` (sans « generees » ni « exemples » : le nouveau `requete.py` n'a pas pu être transféré, le
dépôt HF refusait les gros envois), sur CPU (~1 min). Résultats agrégés sur le dépôt HF privé, `resultats/etape11/`.

| test | avant | après la règle | hasard |
|---|---|---|---|
| pubs parfum → chanson (rang médian / 94) | 42,5 (p 0,04) | 49,0 (p 0,70) | 47,5 |
| pubs chanson → parfum (rang médian / 84) | 38,0 | 42,0 | 42,5 |
| test V/A humaine, ρ V / A avec 10 parfums voisins (158 musiques) | 0,40 / 0,29 | 0,31 / 0,39 | 0 |
| Mesz par improvisation, hauteur globale (rang / 20) | 10,28 | 10,34 | 10,5 |
| Mesz, hauteur standardisée sur les 280 | 10,28 | 9,90 (p 0,02) | 10,5 |
| familles par vote vs panel Mesz (ρ moyen signé) | c : 0,12 | vote : −0,04 | 0 |

Sur les vraies paires pub, la hauteur de la chanson ne suit pas le frais/chaud du parfum (ρ = −0,10). La règle
échange de la valence contre de l'arousal sur la V/A humaine. Le seul gain (Mesz standardisé) n'est pas
indépendant (β choisi sur ces arômes). **Décision : `--regle_musique` reste une option, pas le défaut** (critère
fixé avant : les pubs ne doivent pas baisser). Le sens musique → odeur ne transmet que l'émotion.
Reste : transférer le nouveau `requete.py` sur deepeirb (à la rentrée par SSH), puis lancer `exemples.sh`.
