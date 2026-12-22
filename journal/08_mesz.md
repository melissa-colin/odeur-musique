# Étape 8 : vraies paires odeur → musique de Mesz, Gorla & Zarzo 2023 (« The Music of Perfume »)

*20 décembre 2026. Code : `code/mesz/` (`rendu.py`, `tester.py`, `cv.sh`) et l'option `texte` de
`--paires_reelles` dans `code/modele/entrainer.py`. Données sur deepeirb seulement : `data/mesz/` (MIDI, wav, CLAP ;
**usage académique, jamais redistribuées**). Résultats : `resultats/mesz/` (rapatriés, sans audio ni MIDI ni
poids), aussi sur le dépôt HF privé `Melissa0/odeur-musique-suivi`. Article : `mesz2023music` (Annotheca).*

**En bref** : sans entraînement, le modèle final **ne retrouve pas** l'arôme d'une improvisation mieux que le
hasard : rang moyen 10,28 sur 20 (hasard 10,5), centile 0,488 (0,5), top-1 0,039 (0,05), top-3 0,150 (0,15) ;
permutations p = 0,14 (improvisation) et 0,13 (arôme). La V/A seule ne fait pas mieux (p 0,10–0,17), et z sans sa
part V/A non plus. Pourtant le signal existe dans les données : la **hauteur moyenne du MIDI** suit Fresco-Cálido
du panel (ρ = −0,63, p = 0,003, comme dans l'article). Il n'est presque pas visible dans le CLAP d'un rendu piano :
même un plus proche centroïde CLAP « audio → audio », sans texte, ne fait que 10,2 de rang moyen. Le réglage fin
sur ces paires **dégrade** les plis tenus à part et la cohérence d'arousal. **Décision proposée : garder
`drop03_p10`** ; Mesz devient un second jeu de test externe.

## Pourquoi

Ce sont les seules paires odeur → musique faites par des humains **pour l'odeur elle-même** : 14 pianistes ont
improvisé librement pour chacun de 20 arômes (n° 1–6 et 8–21, le 7 est perdu), soit 280 fichiers MIDI, et un panel
de 14 personnes a noté les mêmes arômes sur 14 dimensions. Contrairement aux pubs (étape 7), pas de biais de
marque ni d'égérie : c'est le test le plus direct du lien odeur → musique qu'on ait.

## 1. MIDI → audio → CLAP (`rendu.py`)

- **Contrôle des fichiers** : 280 MIDI `<Pianiste>_<n>.mid`, 14 pianistes × 20 numéros, exactement
  {1–6, 8–21} (vérifié par `assert`) ; `__MACOSX/` ignoré.
- **Statistiques MIDI** (`pretty_midi`) : durée 14–111 s (médiane 34 s, et non ~20 s), 12–940 notes (médiane 66),
  hauteur moyenne 39–99 (moyenne 63), vélocité moyenne 60 ; une seule piste, programme 0 (un fichier en a deux).
- **Rendu** : fluidsynth 2.6.4 (conda-forge, env `odeur`), soundfont **Salamander Grand Piano SF2 v3+20200602**
  (FreePats, Yamaha C5 échantillonné par Alexander Holm, **CC-BY 3.0** : citation de l'auteur suffisante) ; tout
  forcé en programme 0 ; 48 kHz ; crête normalisée à −1 dB.
- **Contrôle** : durée audio = durée MIDI + 2 à 7 s (queue de résonance), RMS −37 à −19 dB, aucun fichier muet.
- **CLAP** exactement comme l'éval (`audio_clap.py` : `laion/larger_clap_general`, 48 kHz mono par ffmpeg,
  jusqu'à 6 extraits de 10 s répartis sur le morceau, moyenne puis normalisation) ; 2 à 6 extraits par improvisation
  (médiane 4). Les 280 vecteurs se ressemblent beaucoup : cosinus CLAP moyen entre deux improvisations 0,876.
- Installation : `fluidsynth`, `pretty_midi` et `importlib_resources` de conda-forge dans `odeur` (que des
  ajouts) ; le `pretty_midi` 0.2.9 de conda-forge plante avec numpy 2 (`np.int`), remplacé par 0.2.11 (pip dans
  l'env conda, sans dépendances).

## 2. Côté odeur (`tester.py`, `textes`)

Trois textes par arôme, encodés par bge-base (CLS + normalisation, comme `requete.py`) puis la branche texte :

- **(a) principal** : `sensory: <nom anglais>` (`sensory: orange blossom`, `sensory: cinnamon`...). Pour les deux
  produits : `Williams Ice Blue aftershave`, `Ralph Lauren Polo eau de toilette`.
- **(b)** : (a) + les 3 dimensions du panel les plus marquées (écart à la moyenne des 20 arômes, en écarts-types),
  traduites en mots : floral, woody, spicy, fruity, earthy, herbal, sweet/dry, warm/fresh, feminine/masculine,
  intense/soft, sensual. Agrément, activité et familiarité exclus (ce sont des cibles, ou pas des descripteurs).
  Ex. `sensory: cinnamon; spicy, woody, dry`, `sensory: rosemary; herbal, fresh, masculine`. (b) utilise le panel,
  qui est aussi une cible : c'est pourquoi (a) est la version principale.
- **(c)** : la fiche de nos données `unifie/` quand elle existe : 18 `MATIERE-*` (cedar → `MATIERE-cedarwood`) et
  `PARFUM-Ralph_Lauren_Polo_Eau_de_Toilette` ; rien pour Ice Blue (on garde (a)).

**Centrage** (règle de `04_ameliorations.md`) : z texte centré par la moyenne des **matières premières**
(`moy_matiere` ; `moy_parfum` pour la fiche Polo en (c)), z audio par la moyenne de 20 000 musiques du train
(`moy_audio`), recalculées pour chaque modèle ; c (V/A, familles) lu sur le z brut. Cosinus moyen entre versions
du même arôme : a·b 0,66, a·c 0,54.

## 3. Test principal, sans entraînement

Pour chaque improvisation, rang (1 = premier) de son arôme parmi les 20. Permutations (10 000) : **improvisation**
= on mélange les étiquettes d'arômes entre les improvisations d'un même pianiste, statistique = similarité moyenne
des vraies paires après retrait des moyennes de ligne et de colonne ; **arôme** = même chose sur la matrice 20 × 20
des moyennes sur les 14 pianistes, en mélangeant les 20 arômes. `p_rang` = permutation sur le rang moyen.
« V/A » : − distance entre V/A standardisées (prédites depuis l'audio contre V/A de l'arôme, prédites depuis le
texte (a) ou **Agradabilidad / Actividad du panel**). « z − V/A » : cosinus après retrait de sa régression
linéaire sur la similarité V/A (comme `code/pubs/tester.py`). Hasard : rang 10,5, centile 0,5, top-1 0,05,
top-3 0,15.

| modèle | similarité | rang moyen | centile | top-1 | top-3 | p rang | p impro | p arôme |
|---|---|---|---|---|---|---|---|---|
| hasard | — | 10,5 | 0,500 | 0,050 | 0,150 | — | — | — |
| drop03_p10 (final) | **z (a) nom** | 10,28 | 0,488 | 0,039 | 0,150 | 0,06 | 0,14 | 0,13 |
| drop03_p10 | z (b) nom + panel | 10,28 | 0,489 | 0,054 | 0,143 | 0,08 | 0,07 | 0,05 |
| drop03_p10 | z (c) fiche unifie | 10,38 | 0,494 | 0,064 | 0,154 | 0,21 | 0,24 | 0,24 |
| drop03_p10 | V/A (texte a) | 10,44 | 0,497 | 0,061 | 0,146 | 0,41 | 0,17 | 0,15 |
| drop03_p10 | V/A (panel) | 10,12 | 0,480 | 0,064 | 0,175 | 0,06 | 0,12 | 0,10 |
| drop03_p10 | z (a) − V/A (texte) | 10,30 | 0,489 | 0,039 | 0,154 | 0,08 | 0,18 | 0,16 |
| drop03_p10 | z (a) − V/A (panel) | 10,37 | 0,493 | 0,039 | 0,139 | 0,18 | 0,17 | 0,16 |
| po_l03_g1 | z (a) | 10,43 | 0,496 | 0,050 | 0,143 | 0,25 | 0,25 | 0,23 |
| po_l03_g1 | z (b) | 10,26 | 0,487 | 0,046 | 0,139 | 0,06 | 0,17 | 0,15 |
| po_l03_g1 | z (c) | 10,41 | 0,495 | 0,050 | 0,146 | 0,24 | 0,39 | 0,39 |
| po_l03_g1 | V/A (texte a) | 10,38 | 0,494 | 0,050 | 0,143 | 0,31 | 0,17 | 0,15 |
| po_l03_g1 | V/A (panel) | 10,22 | 0,485 | 0,057 | 0,164 | 0,13 | 0,14 | 0,12 |
| po_l03_g1 | z (a) − V/A (texte) | 10,44 | 0,497 | 0,050 | 0,143 | 0,28 | 0,30 | 0,28 |

Variante « hubs retirés » (score moyen de chaque arôme sur les 280 improvisations retiré, car toutes sont du piano
seul) dans `rangs.csv` : même conclusion (final z (a) : rang 10,24, p 0,19 ; au niveau arôme, rang moyen 8,8 sur
20 mais p arôme 0,13).

**Lecture.**

- Rien n'est significatif. Le meilleur est z (b) (p arôme 0,05), mais (b) contient des mots du panel et on a testé
  14 lignes : à lire comme un indice, pas un résultat.
- La V/A ne fait pas mieux que z : ici, contrairement aux pubs, il n'y a même pas de lien émotionnel visible. La
  V/A prédite depuis l'audio varie à peine d'un arôme à l'autre (V moyenne par arôme 0,608–0,639, écart-type 0,008 ;
  depuis le texte 0,40–0,67) : pour le modèle, toutes ces improvisations de piano ont la même émotion.
- Matrice arôme × arôme : `resultats/mesz/matrice_modele_final.png` (cosinus moyen, doublement centré, diagonale
  encadrée). Les arômes les mieux classés : neroli (rang moyen des 14 improvisations 1,6), sandalwood (2,1),
  lavender (4,5), rosemary (5,4), mint (5,8) ; les pires : cinnamon (19,7), orange (17,4), Polo (17,2),
  vanilla (16,9) (`aromes.csv`).

**Plafond sans texte** (`tester.py coherence`) : les improvisations d'un même arôme se ressemblent-elles d'un
pianiste à l'autre ? Plus proche centroïde, un pianiste tenu à part, 20 classes (hasard rang 10,5, top-1 0,05) :

| espace | rang moyen | top-1 | top-3 |
|---|---|---|---|
| CLAP | 10,18 | 0,054 | 0,118 |
| z audio (final) | 10,39 | 0,050 | 0,139 |
| 5 stats MIDI (hauteur, étendue, vélocité, densité, durée) | 10,19 | 0,050 | 0,136 |
| CLAP, moyenne du pianiste retirée | 10,14 | 0,071 | 0,161 |
| MIDI, moyenne du pianiste retirée | 9,86 | 0,046 | 0,189 |

Reconnaître l'arôme d'**une** improvisation est presque impossible même sans passer par le texte : le style du
pianiste domine, et le lien odeur → musique de l'article est une **tendance sur les moyennes par arôme**, pas une
signature de chaque improvisation. Le test par rang est donc très dur ; les corrélations sur n = 20 (§4) sont plus
adaptées.

## 4. Corrélations interprétables (moyennes par arôme, n = 20, Spearman)

| prédit (modèle final) | panel | attendu | ρ | p |
|---|---|---|---|---|
| V depuis l'audio | Agradabilidad | + | 0,28 | 0,24 |
| A depuis l'audio | Actividad | + | −0,11 | 0,64 |
| Floral (audio) | Floral | + | −0,28 | 0,23 |
| Woody (audio) | Amaderado | + | **0,53** | **0,017** |
| Spicy (audio) | Especiado | + | 0,14 | 0,56 |
| Fruity (audio) | Frutal | + | 0,16 | 0,51 |
| Fresh (audio) | Fresco-Cálido | − | 0,18 | 0,45 |
| Earthy (audio) | Terroso | + | **0,45** | **0,046** |
| Sweet (audio) | Seco-Dulce | + | 0,04 | 0,86 |
| V audio | V texte (a) | + | 0,07 | 0,79 |
| A audio | A texte (a) | + | 0,16 | 0,50 |

`po_l03_g1` : même profil (Woody 0,51, p 0,02 ; Earthy 0,54, p 0,015 ; V 0,27 ; A −0,12).

Repères côté **texte** (familles prédites depuis `sensory: <nom>`, mêmes colonnes du panel) : Floral 0,73
(p 0,0003), Spicy 0,78 (p < 0,001), Fruity 0,57, Fresh −0,59, Sweet 0,49, Woody 0,48 ; V texte / Agradabilidad 0,26
(n.s.), A texte / Actividad −0,07. La branche texte sait donc ce qu'est chaque arôme (familles), mais sa V/A ne
suit pas celle du panel.

**Contrôle MIDI (article)** : hauteur moyenne contre Fresco-Cálido **ρ = −0,63, p = 0,003** (plus frais = plus
aigu, comme Mesz et al.) ; densité de notes contre Actividad 0,38 (p 0,10) ; vélocité contre Intensidad 0,22 (n.s.).
Le signal de l'article est bien dans les MIDI ; il ne passe pas par CLAP + notre modèle (Fresh audio : ρ = +0,18).

Lecture : Woody et Earthy depuis l'audio vont dans le bon sens (p < 0,05), mais sur 7 familles + 2 V/A testées,
sans correction (Bonferroni : seuil 0,0056), ce n'est pas solide. Hypothèse : les arômes boisés/terreux ont des
improvisations plus graves, et la branche audio associe « grave » à boisé (à vérifier : Woody audio contre hauteur
moyenne).

## 5. Réglage fin en validation croisée (`cv.sh`, `tester.py plis|cv`)

- Depuis `drop03_p10`, comme les pubs : mêmes pertes + InfoNCE CLAP (improvisation) ↔ bge du texte (a) de l'arôme
  sur toutes les paires du pli d'entraînement à chaque pas (faux négatifs = même arôme, masqués), `--lam_reel 1`,
  lr 1e-4, 5 époques, époque choisie par le rappel@10 val audio → texte. Témoin : même réglage sans les paires.
- `entrainer.py` accepte maintenant une clé `texte` (vecteurs bge donnés directement) dans le `.npz` des paires
  réelles, en plus de `texte_ligne` (pubs) : changement de 2 lignes, rétrocompatible.
- **Plis** : un pianiste tenu à part (14 plis, 260 paires d'entraînement) ; un arôme tenu à part (20 plis,
  266 paires). Mesure : rang de l'arôme des improvisations tenues à part parmi les 20 (texte (a)).

| variante | pianiste tenu à part : rang / centile / top-1 / top-3 | arôme tenu à part : rang / centile / top-1 / top-3 |
|---|---|---|
| départ (drop03_p10) | 10,28 / 0,488 / 0,039 / 0,150 | 10,28 / 0,488 / 0,039 / 0,150 |
| témoin | 10,45 / 0,498 / 0,039 / 0,136 | 10,45 / 0,498 / 0,039 / 0,136 |
| réglé (λ = 1) | 11,03 / 0,528 / 0,054 / 0,114 | **11,74 / 0,565** / 0,064 / 0,161 |

- Le réglage fait **pire que le hasard** sur la partie tenue à part. Pour un arôme tenu à part c'est attendu : les
  19 arômes appris attirent les improvisations de piano. Pour un pianiste tenu à part, cela veut dire que ce qui
  est appris sur 13 pianistes ne se transfère pas au 14e (cf. le plafond du §3).
- L'époque retenue est toujours la 1 (le rappel@10 val baisse ensuite) ; la perte d'entraînement continue de
  baisser : les paires sont apprises par cœur.
- **Régressions** (`evaluer.py`, pli 0) :

| variante | audio→texte @1 / @10 | ρ V / A audio | mol→texte @10 | ρ V/A audio→parfums |
|---|---|---|---|---|
| drop03_p10 | 0,217 / 0,522 | 0,656 / 0,755 | 0,509 | 0,39 / 0,40 |
| témoin | 0,219 / 0,539 | 0,656 / 0,755 | 0,491 | 0,40 / 0,39 |
| pianiste_0 | 0,208 / 0,522 | 0,651 / 0,752 | 0,479 | 0,37 / **0,29** |
| arome_0 | 0,205 / 0,518 | 0,654 / 0,752 | 0,489 | 0,37 / **0,34** |

  Comme pour les pubs : audio → texte et V/A dans le bruit, molécule → texte −2 à −3 points, cohérence d'arousal
  musique ↔ parfums voisins en baisse (0,40 → 0,29–0,34).

## Décision proposée

**Garder `drop03_p10`** (non remplacé ; à Melissa de décider). Le réglage fin sur Mesz n'aide pas et dégrade
l'arousal. Les 280 paires restent un **jeu de test externe** (`tester.py test --modele <dossier>`), avec la matrice
et les corrélations par arôme comme mesures principales plutôt que les rangs par improvisation.

Ce que ça dit du modèle : la branche **texte** connaît les arômes (familles cohérentes avec le panel, ρ 0,5–0,8) ;
la branche **audio** ne distingue presque pas des improvisations de piano seul (V/A quasi constante, familles
surtout au hasard, sauf Woody / Earthy), parce qu'elle a appris sur des musiques variées où le genre et
l'instrumentation dominent. Le lien odeur → musique de l'article passe par des paramètres fins (registre, densité)
que CLAP moyenné sur 10 s ne garde pas bien. Piste : ajouter des descripteurs symboliques ou acoustiques simples
(hauteur, densité, brillance) à côté de CLAP, ou évaluer sur des musiques plus contrastées.

## Limites

- **Rendu synthétique** : un piano échantillonné (Salamander SF2, sans suivi d'amplitude par vélocité ni bruits de
  pédale) n'est pas l'enregistrement original ; le timbre, la salle et la dynamique fine diffèrent. CLAP voit donc
  un piano « propre » et uniforme, ce qui réduit encore les différences entre improvisations.
- **Durées** : 14–111 s ; CLAP en moyenne au plus 6 extraits de 10 s, pas toute la pièce pour les plus longues.
- **Peu de données** : 20 arômes, 14 pianistes ; les corrélations sur n = 20 ont de grands intervalles, et on a
  fait beaucoup de tests sans correction.
- **Textes** : un nom seul (« sensory: cedar ») est pauvre ; Ice Blue et Polo sont des produits, décrits par leur
  nom commercial. Le panel (n = 14) n'est pas le groupe des pianistes.
- **Droits** : données de B. Mesz, usage académique seulement : MIDI, wav et CLAP restent sur deepeirb ; seuls des
  résultats agrégés (par arôme ou globaux) sont rapatriés et poussés sur HF.

## Fichiers

- `code/mesz/` : `rendu.py` (stats, rendu, CLAP, contrôle), `tester.py` (test, plis, cv, coherence), `cv.sh`.
- `resultats/mesz/` : `test.json`, `test.log`, `rangs.csv`, `correlations.csv`, `aromes.csv` (textes, rangs, V/A,
  moyennes du panel et du MIDI par arôme), `coherence.json`, `cv_pianiste.json`, `cv_arome.json`,
  `matrice_modele_final.png` / `.npy`, `modeles_cv/` (configs, pertes, `resultats.json` du témoin, `pianiste_0`,
  `arome_0`, `cv.log`).
- Sur deepeirb seulement : `data/mesz/` (MIDI, `audio/` wav, `clap.npy`, `midi_stats.csv`, `controle.csv`,
  `plis/`, soundfont), poids `resultats/modele/mesz/*`.
