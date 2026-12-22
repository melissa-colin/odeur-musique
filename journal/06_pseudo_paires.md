# Étape 6 : pseudo-paires musique → odeur et réglage fin

*19 décembre 2026, soir. Code : `code/modele/pseudo_paires.py`, options ajoutées à `entrainer.py`, section (h) et
option `--split val` dans `evaluer.py`, second tableau dans `comparer.py`, lancement `code/modele/po.sh`.
Résultats : `resultats/pseudo_paires/` (exemples de paires, voisins de la démo) et `resultats/modele/po_*/`
(rapatriés sans les poids). Aussi sur le dépôt HF privé `Melissa0/odeur-musique-suivi`.*

**En bref** : le réglage fin avec des pseudo-paires améliore nettement la **cohérence V/A** entre musiques et
parfums voisins (surtout l'arousal : ρ 0,40 → 0,55 dans le sens audio → parfums, sur deux graines), sans
régression sur audio → texte, molécule → texte ni V/A. En revanche, le **cosinus odeur → musique ne bouge pas**
(0,264 → 0,256–0,264). Les voisins musique de la démo ne sont pas meilleurs à l'oreille, et Seeing Scent ne change
pas au-delà du bruit. **On garde `drop03_p10` comme modèle final** : pas de réexport, la démo et les
générations de l'étape 5 restent valables.

## Le problème

Le modèle relie musique ↔ texte et odeur ↔ texte, mais il n'a jamais vu de paire odeur–musique. Le lien direct
odeur ↔ musique passe uniquement par l'espace commun, et il est faible : un cosinus centré d'environ 0,26 pour
les 5 musiques les plus proches d'une odeur. Seule la V/A passe vraiment (ρ ≈ 0,4 entre la V/A d'une musique et
celle de ses parfums voisins).

## L'idée (inspirée de Music2Palette)

Comme il n'existe pas de paires réelles, on en fabrique automatiquement, en appariant par l'émotion comme
Music2Palette (musique ↔ palette de couleurs). On ne garde une paire que si **deux critères indépendants
concordent** :

1. **V/A proches** ;
2. **textes proches** : le z texte de la légende de la musique et le z texte de la fiche de l'odeur.

Puis on règle finement le modèle avec une perte contrastive audio (musique) ↔ texte (odeur) sur ces paires,
en gardant toutes les autres pertes.

## 1. Construire les pseudo-paires (`pseudo_paires.py`)

**Comment.**

- **Musiques** : celles du train qui ont une V/A (humaine ou lexique), soit 381 125.
- **Odeurs** : celles du train qui ont une V/A, avec leur fiche texte. Cela fait 45 848 parfums, 375 matières,
  279 odeurs nommées et 7 159 molécules (on prend le texte de la molécule).
- **V/A en rangs centiles**, calculés séparément par type et par origine (humaine / lexique). Une V/A de lexique
  et une V/A humaine n'ont pas la même échelle, et les rangs les rendent comparables.
- **Texte** : z texte du modèle `drop03_p10`, centré par la moyenne de son type, comme dans la démo.
- **Règle**, pour chaque musique et chaque type d'odeur :
  - on prend les odeurs à moins de 0,1 en distance V/A ;
  - parmi elles, on garde les 2 plus proches en texte ;
  - on ne garde la paire que si ce texte est **aussi dans le top 5 % de toutes les odeurs du type**. Sinon, le
    critère texte ne concorde pas : l'odeur est seulement « la moins mauvaise » parmi les proches en V/A.
- **Poids de confiance** :
  `w = (1 si V/A humaine, 0,5 si lexique) × (1 − dVA / 0,1) × (rang texte − 0,95) / 0,05`, entre 0 et 1.
- **Au plus 200 musiques par odeur** (les plus sûres). Sans cette limite, quelques fiches « passe-partout »
  prendraient une grande partie des paires.
- **Exclusions** : le test n'est jamais utilisé, et les doublons retirés du val/test non plus. Diatonic,
  Seeing Scent et les jeux de goût ne sont pas dans `unifie/` et ne peuvent donc pas entrer. Des paires sont
  construites aussi sur le **val**, mais seulement pour mesurer et choisir λ_po.

**Résultat.**

| split | paires | musiques | odeurs distinctes | par type | poids moyen |
|---|---|---|---|---|---|
| train | 1 213 079 | 372 982 | 39 106 | parfum 636 k, molécule 464 k, matière 66 k, odeur 47 k | 0,18 |
| val | 51 613 | 20 036 | 2 796 | parfum 38 k, molécule 13 k, matière 0,7 k | 0,12 |

Des exemples sont dans `resultats/pseudo_paires/exemples.md`. Ils sont **bruités**, et c'est attendu : une
légende de musique et une liste de notes de parfum ont peu de mots en commun. Exemples :
- MTG « ambient, easylistening, soundtrack, harp, piano. emotion: sad » ↔ molécule « woody, cedarwood » (w = 0,42) ;
- MTT « loud, rock, techno… emotion: powerful » ↔ molécule « herbal, green; Powerful and refreshing… » (w = 0,25) ;
- JMC « techno beat, synth » ↔ molécule « chlorine, swimming pool » (w = 0,15).

Le fichier `paires.npz` fait 2,4 Go, à cause des IDs stockés en clair. Il n'est ni rapatrié ni envoyé sur HF :
`pseudo_paires.py` le refait en 2 minutes (le calcul est déterministe).

## 2. Réglage fin (`entrainer.py`)

Trois options, sans rien changer au comportement par défaut :

- `--pseudo_paires paires.npz` : à chaque pas, un lot de 512 pseudo-paires tirées au hasard. On calcule une
  **InfoNCE symétrique pondérée** par w entre le z audio de la musique et le z texte de l'odeur. Les faux
  négatifs du lot (la même musique ou la même odeur à une autre ligne) sont masqués.
- `--lam_po` : le poids de cette perte. Toutes les autres pertes sont gardées (NCE musique et molécule,
  reconstructions, familles, V/A, λ·‖z − z'‖²).
- `--depuis modele.pt` : on part de `drop03_p10`.

On garde aussi le reste de la config de `drop03_p10` (dropout molécule 0,3). On utilise lr 1e-4, au plus 30
époques et une patience de 5. Le critère d'arrêt est le rappel@10 val audio → texte plus le **rappel@10 sur
1 000 pseudo-paires val** (une seule fois chaque musique et chaque odeur ; le hasard vaut 0,01). Chaque réglage
prend moins d'une minute. Un **témoin** `po_l0` (λ_po = 0, même réglage fin) sépare l'effet des pseudo-paires de
celui des époques en plus.

## 3. Choix de λ_po (validation seulement)

`evaluer.py --split val` refait les mesures (a), (b), (g) et (h) sur le val et écrit `resultats_val.json`.
Nouvelle section **(h) odeur → musique** :
- le cosinus moyen des 5 musiques les plus proches de chaque odeur (z centrés par type, comme la démo) ;
- le ρ entre la V/A d'un parfum et la V/A humaine moyenne de ses 10 musiques voisines.

| variante (val) | rappel@10 val (arrêt) | pseudo-paires rappel@10 | audio→texte @1 / @10 | ρ V / A audio | mol→texte @10 | ρ V/A audio→parfums | cos top-5 odeur→musique | ρ V/A parfum→musiques |
|---|---|---|---|---|---|---|---|---|
| drop03_p10 (avant) | 0,521 | 0,057 | 0,199 / 0,544 | 0,699 / 0,753 | 0,493 | 0,54 / 0,35 | 0,264 | 0,25 / 0,34 |
| po_l0 (témoin) | 0,532 | 0,063 | 0,210 / 0,549 | 0,695 / 0,753 | 0,510 | 0,54 / 0,36 | 0,256 | 0,26 / 0,29 |
| po_l0_g1 | 0,535 | 0,061 | 0,204 / 0,548 | 0,697 / 0,754 | 0,517 | 0,53 / 0,37 | 0,256 | 0,26 / 0,30 |
| po_l01 (λ_po = 0,1) | 0,527 | 0,071 | 0,208 / 0,546 | 0,698 / 0,755 | 0,522 | 0,55 / 0,44 | 0,261 | 0,30 / 0,41 |
| **po_l03** (0,3) | 0,520 | 0,078 | 0,212 / 0,543 | 0,698 / 0,753 | 0,524 | 0,56 / 0,50 | 0,264 | 0,31 / 0,48 |
| **po_l03_g1** | 0,522 | 0,086 | 0,215 / 0,554 | 0,700 / 0,752 | 0,517 | 0,56 / 0,53 | 0,256 | 0,31 / 0,49 |
| po_l1 (1) | 0,515 | 0,088 | 0,196 / 0,541 | 0,698 / 0,751 | 0,512 | 0,56 / 0,52 | 0,278 | 0,30 / 0,51 |
| po_l1_g1 | 0,517 | 0,089 | 0,208 / 0,538 | 0,696 / 0,750 | 0,510 | 0,55 / 0,53 | 0,278 | 0,33 / 0,50 |
| po_l3 (3) | 0,512 | 0,087 | 0,188 / 0,523 | 0,697 / 0,747 | 0,498 | 0,55 / 0,54 | 0,293 | 0,30 / 0,51 |

**Choix : λ_po = 0,3**, d'après le val seulement.

- C'est la plus grande valeur **sans régression** sur audio → texte val : 0,543 / 0,554 sur les deux graines,
  contre 0,544 avant.
- λ_po = 1 perd 0,3 à 0,6 point (et 1 à 1,5 point par rapport au témoin) pour un petit gain de plus.
- λ_po = 3 perd 2 points (0,523).

Parmi les deux graines de λ_po = 0,3, `po_l03_g1` est la meilleure sur le val. Le témoin montre que le gain V/A
vient bien des pseudo-paires : le témoin seul ne bouge pas la V/A (0,36 contre 0,35) et baisse même le cosinus.

## 4. Avant / après sur le test (et les jeux humains, jamais utilisés pour régler)

| variante (test) | audio→texte @1 / @10 | ρ V / A audio | mol→texte @1 / @10 | ρ V/A audio→parfums | ρ V/A parfum→musiques | cos top-5 odeur→musique (tout / parfums) | Diatonic top-1 / r centré | Seeing Scent top-1 / p / par texte | goût top-1 TA / SS / CC |
|---|---|---|---|---|---|---|---|---|---|
| drop03_p10 (avant) | 0,217 / 0,522 | 0,656 / 0,755 | 0,216 / 0,509 | 0,39 / 0,40 | 0,23 / 0,35 | 0,264 / 0,268 | 0/7 / +0,18 | 2/7 / 0,011 / 0,169 | 0,57 / 0,47 / 0,41 |
| drop03_p10_g1 (bruit) | 0,207 / 0,528 | 0,668 / 0,754 | 0,218 / 0,486 | 0,37 / 0,40 | — | — | 3/7 / +0,11 | 1/7 / 0,017 / 0,165 | 0,50 / 0,45 / 0,43 |
| po_l0 (témoin) | 0,217 / 0,530 | 0,655 / 0,755 | 0,216 / 0,491 | 0,39 / 0,37 | 0,23 / 0,31 | 0,256 / 0,259 | 0/7 / +0,20 | 2/7 / 0,013 / 0,165 | 0,56 / 0,47 / 0,41 |
| po_l03 | 0,216 / 0,530 | 0,653 / 0,760 | 0,228 / 0,499 | 0,42 / 0,54 | 0,25 / 0,53 | 0,264 / 0,270 | 0/7 / +0,24 | 1/7 / 0,010 / 0,180 | 0,55 / 0,46 / 0,41 |
| **po_l03_g1** (retenu au val) | 0,210 / 0,527 | 0,656 / 0,757 | 0,218 / 0,494 | 0,44 / 0,55 | 0,25 / 0,54 | 0,256 / 0,260 | 0/7 / +0,27 | 2/7 / 0,012 / 0,181 | 0,57 / 0,47 / 0,41 |
| po_l1 | 0,207 / 0,519 | 0,657 / 0,760 | 0,226 / 0,504 | 0,41 / 0,57 | 0,25 / 0,55 | 0,278 / 0,285 | 0/7 / +0,28 | 2/7 / 0,008 / 0,180 | 0,57 / 0,47 / 0,42 |

(tableaux complets : `python comparer.py drop03_p10 drop03_p10_g1 po_l0 po_l0_g1 po_l03 po_l03_g1 po_l1 po_l1_g1 po_l3`)

**Lecture.**

- **Pas de régression** avec λ_po = 0,3 :
  - audio → texte : 0,527–0,530 contre 0,522–0,528 avant ;
  - V/A depuis l'audio : identique ;
  - molécule → texte : 0,494–0,499, dans l'écart entre graines de `drop03_p10` (0,486–0,509) ;
  - NCE molécule val : 4,53 → 4,22.
- **Cohérence V/A odeur ↔ musique** : un gain net et stable sur deux graines, et absent du témoin.
  - Audio → parfums : V 0,39 → 0,42–0,44 et A 0,40 → 0,54–0,55.
  - Parfum → musiques : V 0,23 → 0,25 et A 0,35 → 0,53–0,54.
  - Le gain porte surtout sur l'**arousal** : la valence progresse peu.
  - **Mais il est en partie construit d'avance** : les paires ont été choisies justement pour leur V/A proche. Le
    gain montre que la règle se généralise à des musiques jamais vues (V/A humaine du test). Il ne prouve pas que
    le lien odeur ↔ musique soit meilleur au-delà de l'émotion.
- **Cosinus odeur → musique** : il ne change pas à λ_po = 0,3 (0,264 → 0,256–0,264). Il ne monte qu'à
  λ_po ≥ 1 (0,278, puis 0,293 à λ_po = 3), justement là où audio → texte commence à baisser. Monter le
  cosinus « mécaniquement » avec une perte contrastive était prévisible. Ce n'est pas en soi un meilleur lien.
- **Jeux indépendants** :
  - Seeing Scent : la part des textes rattachés au bon mode passe de 0,169 à 0,180 (hasard 0,143) ; top-1 et p
    ne changent pas ;
  - Diatonic : toujours 0/7, et le r centré de +0,18 à +0,27 reste du bruit sur 7 modes ;
  - goût : inchangé.
  
  Aucun effet net.

## 5. Exemples : voisins musique de la démo (`requete.py`), avant / après

On a exporté `po_l03_g1` (et `po_l1`) dans un dossier à part (`diag/po_demo/`), puis interrogé avec les mêmes
requêtes que l'étape 5, avec la correction des hubs. Cosinus moyen des 5 premières musiques :

| requête | drop03_p10 | po_l03_g1 | po_l1 |
|---|---|---|---|
| agrumes frais, menthe | 0,256 | 0,198 | 0,226 |
| fumée, cuir, bois brûlé | 0,242 | 0,258 | 0,302 |
| rose et vanille, doux | 0,244 | 0,288 | 0,334 |
| vanilline (SMILES) | 0,224 | 0,220 | 0,228 |
| **moyenne** | **0,242** | **0,241** | 0,273 |

Les voisins (légendes, 3 premiers) :

- **agrumes, menthe**
  - avant : sound therapy « shrill, droning, reverberating » ; JMC classique-électro rapide ; Daisy Bell (phonographe).
  - après : JMC classique-électro rapide ; xylophone, métallophone, cloches « sharp, metallic » ; chant populaire.
  - Un peu plus « clair / aigu », mais on y trouve aussi une cloche de ruche (WikiMuTE).
- **fumée, cuir, bois brûlé**
  - avant : enregistrement bruité ; grindcore ; metal live saturé.
  - après : solo de guitare saturée ; enregistrement bruité ; **cris et bruits de placard** (MusicCaps : pas de la musique).
  - L'ambiance sombre et violente est la même, avec un bruitage en plus.
- **rose et vanille, doux**
  - avant : jazz lounge ; corporate house ; pop easy listening.
  - après : rock cool ; corporate inspirant ; « soft background, muted guitar, piano, strings » ; chillout lounge piano.
  - Un peu plus « doux ».
- **vanilline**
  - Presque les mêmes voisins : soft rock, corporate piano/cordes, pop-folk piano. On ajoute une « relaxing,
    dreamy, meditation music ».

Les sorties complètes sont dans `resultats/pseudo_paires/voisins_demo/{actuel,po_l03_g1,po_l1}/`.

## Décision

**On garde `drop03_p10`.** Le réglage fin n'est pas « clairement meilleur sur le lien odeur → musique » :

- il ne rapproche pas les z (cosinus inchangé), ni dans l'éval ni dans la démo ;
- les jeux indépendants (Seeing Scent, Diatonic, goût) ne bougent pas au-delà du bruit ;
- les voisins de la démo changent peu, et pas toujours en mieux (un bruitage apparaît pour « fumée ») ;
- le seul gain net, la cohérence d'arousal, est en partie le critère qui a servi à fabriquer les paires.

Rien n'a donc été réexporté. `modele_final/`, `demo/*.npz` et `demo/generations/` sont ceux de l'étape 5.

Si l'on voulait quand même privilégier l'accord émotionnel (arousal) dans la démo, `po_l03_g1` est le candidat :
aucune régression et deux graines cohérentes. Ses poids sont sur deepeirb
(`resultats/modele/po_l03_g1/modele.pt`), et il suffirait de lancer `exporter_demo.py --modele` sur ce dossier.

## Pistes

- **Des paires moins bruitées** : comparer la légende de la musique à des **mots d'odeur** extraits de la fiche
  plutôt qu'à la fiche entière, ou ne garder que les légendes riches (MusicCaps, Song Describer). Les légendes
  JMC générées automatiquement font l'essentiel des paires.
- **Ne pas apprendre la V/A deux fois** : construire les paires sur le texte seul, puis garder la V/A comme
  mesure indépendante. On éviterait ainsi la circularité de l'éval.
- Il manque toujours une vraie mesure du lien odeur → musique : quelques jugements humains sur des couples
  (odeur, musique proposée) seraient plus probants que tous les proxys ci-dessus.
