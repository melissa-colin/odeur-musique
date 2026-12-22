# Étape 3 : corriger l'entraînement et relancer

*19 décembre 2026. Code : `projet/code/modele/` (copié sur deepeirb). Résultats : `resultats/modele/{base,jmc50,lam0,lam01,lam10,sans_va,sans_mol}/`.
Les résultats de la première nuit sont gardés dans `resultats/modele/v1_nuit/`. Tous les résultats, sans les poids, sont aussi sur le dépôt HF privé `Melissa0/odeur-musique-suivi`.*

## Le problème

Dans la nuit du 18 décembre, le modèle de base s'est arrêté après **4 époques** (environ 13 s d'entraînement en tout) et a gardé l'**époque 1**. Le `val_nce` **montait** dès l'époque 2 (9,40 → 9,96 → 10,23 → 10,68) alors que le `train_nce` baissait (7,09 → 4,66). Le modèle était donc sous-entraîné. Pourtant, l'évaluation donnait déjà un rappel@10 de 0,40 sur le test (le texte retrouvé depuis l'audio parmi 1 000, alors que le hasard donne 0,01).

## Le diagnostic

Un script à part (`odeur-musique/diag/diag_val.py`) a recalculé les pertes du modèle v1, en séparant musique et molécule et en comparant deux façons de former les lots.

| mesure (modèle v1, époque 1) | train | val |
|---|---|---|
| NCE musique, lots tirés au hasard | 4,55 | 4,58 |
| NCE musique, lots **contigus** (ordre des IDs) | 6,45 | 5,03 |
| NCE molécule (lots de 256) | **0,82** | **4,09** |

Deux causes, aucune n'est un « décalage » des paires (les paires val sont bien alignées) :

1. **`val_nce` additionnait deux pertes contrastives, musique et molécule, et c'est la molécule qui montait.** Il n'y a que 7 202 molécules dans le train, et on en tire 256 à chaque pas. Avec 373 pas par époque, chaque molécule est vue environ **13 fois par époque**. Le projecteur Morgan apprend donc les paires par cœur dès l'époque 2 : la NCE molécule tombe à 0,3 en train mais monte à 5–6 en val. Comme la température apprise baisse (0,048 → 0,028), les erreurs de cette partie surapprise coûtent de plus en plus cher. La partie musique, elle, ne surapprenait pas du tout (4,55 en train, 4,58 en val).
2. **Les lots val de musique étaient des tranches contiguës** de la liste triée par ID. Un lot ne contenait donc qu'une ou deux sources (en moyenne 2,3, et souvent 1 024 JMC à la suite). Les négatifs y sont plus durs, donc la perte n'était pas comparable à celle du train, où les lots sont tirés au hasard (environ 12 sources par lot). Cet effet est plus petit (5,03 contre 4,58).

L'early stopping se faisait sur la **perte totale val**. Il réagissait donc au surapprentissage des molécules, pas à la qualité du lien audio ↔ texte.

### Les fuites entre splits

- **Alias** : aucun problème. Un élément fusionné n'a qu'un ID, aucun alias n'est aussi un ID, et aucun alias n'apparaît deux fois.
- **Même audio sous deux IDs** : il y a des doublons dans JamendoMaxCaps. Des morceaux ont été mis en ligne deux fois sous deux IDs, avec la même durée et un audio CLAP identique ou presque. Exemples : JMC-1863413 (test) et JMC-1863333 (train) ont un cosinus de 1,0 ; JMC-919263 (val) et JMC-919271 (train) ont 0,9995. Environ **3 %** des musiques de val et de test avaient un quasi-double dans le train (cosinus CLAP > 0,99).
- **Textes identiques entre splits** : 1 220 groupes. Ce sont surtout des listes de tags courtes et génériques (par exemple « sensory: rock »), avec des audios différents. Ce n'est pas une fuite de paire, on les garde.

## Les corrections (code minimal)

- **`donnees.py`** : la nouvelle fonction `retirer_doublons` retire du val et du test toute musique dont l'audio CLAP a un cosinus > 0,99 avec une musique du train (son split devient −1). Cela retire **620 musiques du val sur 21 053 et 612 du test sur 21 792**. Le cache s'appelle maintenant `donnees_v2.npz`.
- **`entrainer.py`** :
  - le **critère d'arrêt** est le **rappel@10 audio → texte** sur **1 000 paires val fixes**, calculé à chaque époque en moins d'une seconde ;
  - patience 5, au plus 60 époques ;
  - les lots val sont tirés au hasard dans un ordre fixe, toujours le même ;
  - `pertes.csv` garde **chaque composante** en train et en val, avec `nce_mus` et `nce_mol` séparées, plus `val_rappel10` ;
  - nouvelle option **`--part_jmc p`** : chaque époque prend toutes les paires hors JMC et un tirage de JMC, pour que JMC fasse au plus une part p des paires.
- **`evaluer.py`** : ajout du **rappel@10 par source** sur le test. Pour chaque source, on prend jusqu'à 200 audios et on les classe parmi 1 000 textes de test, pour que toutes les sources aient la même difficulté. Ajout aussi d'une version **centrée** de Diatonic (voir plus bas).
- **`nuit.sh`** : prend une liste de variantes en argument (par défaut les 7). Il n'attend plus `features/PRET` et envoie chaque variante sur HF.
- **`demo.py`** : il chargeait encore `laion/larger_clap_music`. Or les vecteurs de l'étape 1 sont calculés avec **`laion/larger_clap_general`**, car `larger_clap_music` est cassé sur HF : il donne des vecteurs effondrés (voir `01_features.md`). La démo importe maintenant `MODELE`, `SR`, `DUREE` et `decode` depuis `code/features/audio_clap.py`, ce qui garantit le même modèle et le même décodage. Avec l'ancien code, la démo aurait donné des z sans rapport avec ceux de l'entraînement. Plus aucun fichier de `code/modele/` ne mentionne `larger_clap_music`. Seul `PLAN_FINAL.md` le nomme encore, comme texte historique.

## Les nouvelles courbes (modèle de base)

![courbes du modèle de base](figures/03_courbes_base.png)

- **NCE musique** : la courbe val suit maintenant celle du train (de 4,6 à 3,9) et baisse jusqu'au bout. Il n'y a pas de surapprentissage.
- **NCE molécule** : elle surapprend dès l'époque 2 (train ≈ 0,2, val ≈ 5–6), comme le diagnostic le prévoyait. Ce n'est plus elle qui décide de l'arrêt.
- **Rappel@10 val** : 0,37 à l'époque 1, puis 0,50 vers l'époque 25–32 (plateau). Meilleure époque : **32**. L'entraînement s'arrête à l'époque 37.
- **Durée** : environ 4 s par époque, **2,5 min** pour le modèle de base, 1 à 3 min par variante. Toute la chaîne (7 variantes, évaluations, export) a pris environ 15 min sur une seule carte (`nice -n 19`). Les données occupent environ 1,2 Go sur la carte.

## Comparaison des 7 variantes

Toutes les mesures sont faites sur le **test sans doublons**.

- **V/A** : ρ de Spearman sur les 311 musiques de test à V/A humaine.
- **Diatonic** : « brut » compare c aux votes sur les 4 familles ; « centré » est expliqué plus bas.
- **Seeing Scent** : top-1 sur S centré, p de permutation, et part des textes rattachés au bon mode (hasard 0,143).
- **Goût** : top-1 (hasard ≈ 0,25) pour Taste & Affect (TA), Sonic Seasoning (SS) et le jeu interculturel (CC).

| variante | époques (meilleure) | rappel@10 val | rappel@1 / @10 test | ρ V / A audio | Diatonic brut top-1 / r ; centré top-1 / r | Seeing Scent top-1 / p / par texte | goût top-1 TA / SS / CC |
|---|---|---|---|---|---|---|---|
| v1 (nuit du 18, ancien test) | 4 (1) | — | 0,105 / 0,402 | 0,49 / 0,68 | 0/7 / −0,38 | 2/7 / 0,024 / 0,150 | 0,54 / 0,48 / 0,44 |
| **base** (λ = 1) | 37 (32) | **0,499** | **0,171 / 0,516** | **0,65 / 0,74** | 0/7 / −0,41 ; 3/7 / +0,34 | 2/7 / 0,026 / 0,150 | 0,58 / 0,47 / 0,39 |
| jmc50 (JMC ≤ 50 %) | 28 (23) | 0,427 | 0,141 / 0,423 | 0,58 / 0,70 | 0/7 / −0,54 ; 0/7 / −0,52 | 1/7 / 0,052 / 0,155 | 0,58 / 0,53 / 0,53 |
| lam0 (λ = 0) | 22 (17) | 0,479 | 0,167 / 0,491 | 0,65 / 0,75 | 0/7 / −0,10 ; 2/7 / −0,00 | 0/7 / 0,023 / 0,164 | 0,60 / 0,51 / 0,47 |
| lam01 (λ = 0,1) | 22 (17) | 0,478 | 0,167 / 0,490 | 0,65 / 0,75 | 0/7 / −0,29 ; 2/7 / +0,09 | 0/7 / 0,023 / 0,163 | 0,58 / 0,49 / 0,44 |
| lam10 (λ = 10) | 38 (33) | 0,468 | 0,150 / 0,461 | 0,54 / 0,70 | 0/7 / −0,50 ; 2/7 / +0,05 | 1/7 / 0,038 / 0,159 | 0,51 / 0,46 / 0,41 |
| sans_va | 34 (29) | 0,499 | 0,172 / 0,503 | — | 3/7 / −0,21 ; 5/7 / +0,56 | 2/7 / 0,014 / 0,154 | 0,60 / 0,47 / 0,38 |
| sans_mol | 22 (17) | 0,486 | 0,167 / 0,492 | 0,63 / 0,74 | 0/7 / −0,38 ; 3/7 / +0,37 | 3/7 / 0,017 / 0,159 | 0,59 / 0,50 / 0,43 |

Le v1 a été évalué sur l'ancien test, qui contenait encore les ~3 % de doublons. L'écart avec v2 vient donc presque entièrement de l'entraînement plus long, pas du retrait des doublons.

### Rappel@10 par source (modèle de base, test)

| DEAM | EMID | JMC | MERGE | MIREX | MTG | MTT | MusicCaps | WikiMuTE |
|---|---|---|---|---|---|---|---|---|
| 0,24 | 0,46 | 0,46 | 0,58 | 0,35 | 0,57 | 0,70 | 0,76 | 0,54 |

JMC fait environ 85 % des paires, mais il n'« écrase » pas les autres sources : celles-ci sont aussi bien ou mieux retrouvées que JMC. Les sources faibles sont DEAM (textes réduits à quelques tags de genre) et MIREX (clusters d'humeur). Plafonner JMC à 50 % (`jmc50`) gagne un peu sur MERGE, DEAM et MusicCaps, mais perd beaucoup sur JMC et sur la V/A, et le rappel global tombe à 0,42. **On garde donc le modèle de base sans plafond.** L'option `--part_jmc` reste dans le code.

## Diatonic : pourquoi ça échoue

On a d'abord vérifié qu'il n'y avait pas de bug :

- la table 21 → 4 familles trouve bien toutes les familles, y compris « Fougère » avec son accent ;
- les votes sont bien lus (exp. 2 seulement : l'exp. 1 n'a pas de votes de familles) ;
- l'ordre Floral / Fresh / Oriental / Woody est le même pour les prédictions et pour les votes.

Ce qu'on observe sur les 14 mélodies (7 modes × exp. 1 et exp. 2) :

- **c est presque constant.** Le top-3 est toujours Fresh + Green/Citrus/Floral, et l'écart-type entre mélodies est au plus 0,07 par famille (0,006 en moyenne après passage aux 4 familles, pour le modèle de base).
- **La cause vient de CLAP lui-même.** Les 14 mélodies ont un cosinus CLAP brut moyen de **0,94** entre elles, contre 0,44 pour deux musiques prises au hasard. Les mélodies ne diffèrent que par le mode, avec le même instrument et le même tempo, et CLAP ne « voit » presque pas cette différence. Rien en aval ne peut recréer l'information perdue.
- **Le r brut négatif est un biais de niveau, pas un mauvais classement.** Les votes sont surtout Floral et Woody, alors que c met beaucoup de masse sur « Fresh ». Fresh regroupe 5 familles Parfumo (Fresh, Citrus, Green, Aquatic, Fougère), qui sont fréquentes, et la somme de 5 sigmoïdes indépendantes gonfle ce groupe. « Toujours Floral » fait donc 4/7 et c fait 0/7.
- **La version centrée** retire la moyenne sur les 7 modes et ne compare que les différences entre modes. Elle donne pour le modèle de base 3/7 et r = +0,34, et pour `sans_va` 5/7 et r = +0,56. Mais ces différences portent sur des écarts de l'ordre de 0,01, avec seulement 7 modes, et elles changent d'une variante à l'autre (lam0 donne r = 0,00, jmc50 donne −0,52). **On ne peut pas en conclure quoi que ce soit** : c'est compatible avec du bruit.

Conclusion honnête : avec des vecteurs CLAP gelés, le modèle ne peut pas distinguer les modes diatoniques d'une même mélodie. Diatonic teste une finesse musicale (le mode) que notre représentation audio n'encode pas.

## Ce qu'on en conclut

1. **Il y avait bien un bug d'arrêt**, sans erreur dans les paires. La perte val mélangeait la musique avec des molécules surapprises, et ses lots n'étaient pas comparables à ceux du train. Une fois corrigé, le modèle s'entraîne environ 30 époques au lieu de 1. Le rappel@10 test passe de 0,40 à **0,52** (rappel@1 de 0,10 à 0,17). La V/A prédite depuis l'audio passe de 0,49 / 0,68 à **0,65 / 0,74** en Spearman, et pour DEAM la valence passe de 0,24 à 0,66.
2. **Meilleur modèle : `base`** (λ = 1, toutes les modalités, sans plafond JMC). Il est exporté pour la démo dans `resultats/modele_final/` et `resultats/demo/vecteurs_odeurs.npz`.
3. **λ** : λ = 0 et λ = 0,1 donnent presque le même résultat que λ = 1 (rappel 0,49 contre 0,52). λ = 10 dégrade le rappel (0,46) et la V/A (0,54 / 0,70) : la contrainte « z doit se résumer en 23 nombres » coûte quand elle est trop forte. λ = 1 est un bon compromis, et c'est la seule valeur qui garde un décodeur c → z' utile pour « piloter ».
4. **V/A dans c** : la retirer (`sans_va`) ne change pas le rappel (0,50). La V/A ne gêne donc pas l'alignement.
5. **Molécules** : les retirer (`sans_mol`) coûte peu sur la musique (0,49). La branche molécule surapprend fortement (NCE val 5–6 contre 0,2 en train). Les voisins « molécules » de la démo sont donc à prendre avec prudence. Remède possible, non fait faute de temps : moins de molécules par pas ou plus de régularisation.
6. **Ce qui reste faible** :
   - **Diatonic** : niveau du hasard, la limite vient de CLAP (voir plus haut).
   - **Seeing Scent** : 2/7 en top-1. Le p de permutation est d'environ 0,02 pour presque toutes les variantes, mais seulement 15 % des textes sont rattachés au bon mode (hasard 14,3 %). L'effet est donc minuscule.
   - **Goût** : le top-1 est de 0,4 à 0,6 (hasard 0,25). « sweet » marche bien (ρ ≈ 0,6–0,77), « spicy » est négatif (ρ = −0,40), « bitter » et « salty » sont instables.

   Ces trois jeux humains sont minuscules : il faut toujours les lire à côté du hasard.
