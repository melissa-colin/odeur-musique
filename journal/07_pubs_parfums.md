# Étape 7 : vraies paires faibles parfum ↔ musique (chansons de pubs de parfum)

*20 décembre 2026. Code : `code/pubs/` (`collecte.py`, `relier.py`, `audio.py`, `tester.py`, `cv.sh`) et l'option
`--paires_reelles` / `--lam_reel` de `code/modele/entrainer.py`. Données sur deepeirb : `data/pubs_parfums/`
(audio jamais rapatrié). Résultats : `resultats/pubs_parfums/` (rapatriés, sans audio ni poids), aussi sur le dépôt
HF privé `Melissa0/odeur-musique-suivi`.*

**En bref** : 98 paires réelles (84 parfums, 94 chansons, 37 marques). Sans entraînement, le modèle final classe la
bonne chanson un peu mieux que le hasard (rang médian 42,5 sur 94, hasard 47,5 ; rappel@5 0,06 pour 0,05 ;
permutation p = 0,04), **mais pas mieux que la V/A prédite seule** (rang médian 40,5, p = 0,01). Une fois retirée
la part du cosinus expliquée par la V/A, il ne reste rien de significatif (p = 0,10). Le réglage fin sur ces paires,
en validation croisée par marque, **n'aide pas** (le pli tenu à part est même un peu moins bien classé) et dégrade
la cohérence d'arousal. **Décision proposée : garder `drop03_p10`** ; ces paires servent de jeu de test externe.

## Pourquoi

Jusqu'ici, aucune mesure directe du lien odeur → musique : le modèle n'a jamais vu de paire odeur–musique, et
l'étape 6 l'évaluait par des proxys (V/A, cosinus). Les pubs de parfum fournissent des paires réelles, choisies
par des humains (agences, marques) pour aller avec le parfum. Ce sont des paires **faibles** : la chanson va
avec l'image de la marque, la cible et l'égérie autant qu'avec l'odeur.

## 1. Collecte (`collecte.py`, sur le PC : deepeirb n'atteint pas adbreakanthems.com)

- **adbreakanthems.com/sector/perfume/** : 7 pages, 64 pubs (« Music Title » / « Artist » sur chaque page,
  année de première diffusion). Le robots.txt interdit `/page/` à la racine, pas `/sector/perfume/page/N/`.
- **tvadmusic.co.uk** : API WordPress publique (`wp-json/wp/v2/posts?search=...`, mots perfume, fragrance,
  parfum, eau de, cologne, scent...), « Music: Artiste – Titre » dans le texte ; 113 billets, dont une partie
  hors parfum (lessive, téléphones...) retirée à la main.
- Un seul fil, 1,5 s entre deux requêtes, robots.txt vérifié par `urllib.robotparser`, User-Agent
  `odeur-musique/0.1 (projet de cours ENSEIRB-MATMECA...)`. Sortie : `pubs_brut.csv` (177 lignes).
- **Sources essayées et laissées** : D.S. & Durga (les playlists ne sont que sur Spotify, rien sur les pages
  produits ni dans `products.json`) ; Initio « Sound of Scent » (4 morceaux originaux de Kid Francescoli, un par
  *collection* et non par parfum) ; Jil Sander « Scent and Sound » (pages en 403, titres introuvables) ;
  iSpot.tv (la catégorie parfum redirige ailleurs) ; Tunefind (403, comme prévu).
- **Curation à la main** (`code/pubs/curation.csv`, 112 lignes) : marque et nom du parfum lus dans le titre de la
  pub ; on retire les pubs hors parfum, les coffrets ou collections (Pacollection, Louis Vuitton Les Parfums,
  Ralph Lauren Holiday, Michael Kors Sporty/Sexy/Glam...), les doublons entre les deux sites et les cas où
  l'artiste est douteux.

## 2. Relier aux fiches `unifie/` (`relier.py`, `correspondances.csv`)

- Noms normalisés (minuscules, sans accents ni ponctuation) ; un ID est candidat s'il contient tous les mots de la
  marque (ou d'un alias : YSL, Thierry Mugler, Rabanne...) et tous les mots du nom ; candidats triés par
  nombre de mots en trop (`candidats.txt`). Seuls les parfums qui ont une fiche texte (`texte = True`) comptent.
- **Choix à la main** de la bonne fiche (concentration de la version de la pub : Bleu de Chanel EDT 2010, The Scent
  EDT, Dylan Blue pour Homme...), vérifié sur les textes d'un échantillon (Light Blue, N°5, Valentina, Scandal,
  J'adore, Truth or Dare, La Nuit de L'Homme).
- **Écartés faute de correspondance sûre** : Gucci Guilty (pub pour toute la ligne), L.12.12 Pour Elle (trois
  versions), Azzaro Wanted EDT (absent), et cinq parfums sans fiche texte (Gabrielle, Joy, Gucci Bloom EDP,
  Alien, Y 2017). Mon Guerlain Bloom of Rose et Modern Muse sont pris dans les fiches doevent.
- **Tous les parfums restants sont dans nos données** : on n'a pas eu besoin des notes de la page de la pub.
- Résultat : 103 paires, 89 parfums.

## 3. Audio (`audio.py`, `lance_audio.sh`)

- `ytsearch5:"artiste titre"` avec yt-dlp (env `odeur`, cookies, 2 s entre recherches) ; on garde la vidéo dont le
  titre contient tous les mots du titre de la chanson, un mot de l'artiste (titre ou chaîne), une durée de 1 à 12 min,
  et pas « cover / karaoke / lyrics / slowed... ». Sinon : « doute », écarté.
- 2 doutes automatiques (Deep Purple, concerto de 52 min ; PVT, mauvaise vidéo), 2 rejets à la main après lecture
  de `recherche.csv` (`rejets_manuels.txt` : « All You Need Is Love » de St Vincent → vidéo de Saint-Valentin ;
  Diana Vickers, 62 s), 1 échec de téléchargement (Trentemøller, flux audio illisible par ffmpeg).
- Extrait de 60 s au milieu du morceau (`--download-sections`), puis CLAP exactement comme l'éval
  (`features/audio_clap.py` : jusqu'à 6 extraits de 10 s, moyenne, normalisé). **99 chansons**.
- Paires finales : **98** (84 parfums, 94 chansons), moitié adbreakanthems, moitié tvadmusic.

Exemples de paires : Chanel Coco Mademoiselle ↔ The Zombies « She's Not There » ; Bleu de Chanel ↔ Jimi
Hendrix « All Along The Watchtower » et David Bowie « Starman » ; Black Opium ↔ Wankelmut & Emma Louise « My Head
Is A Jungle », The Weeknd « The Hills » ; Lancôme Idôle ↔ Sia « Unstoppable » ; Dior J'adore ↔ Gossip, London
Grammar, Woodkid ; Prada Luna Rossa Extreme ↔ Wagner « Das Rheingold » ; Tous H2O ↔ duo des fleurs de Lakmé.

## 4. Test du lien odeur → musique, sans entraînement (`tester.py test`)

z(fiche du parfum, branche texte) centré par la moyenne des parfums ; z(audio de la chanson, branche audio) centré
par la moyenne de 20 000 musiques du train (comme `requete.py` / `exporter_demo.py`, recalculées pour chaque modèle).
Rang de la bonne chanson parmi les 94 (les autres bonnes chansons du même parfum ne comptent pas comme
concurrentes) et l'inverse parmi les 84 parfums. Permutation (10 000) : on mélange les chansons entre les paires ;
statistique = cosinus moyen des vraies paires après retrait des moyennes de ligne et de colonne. « V/A seule » :
similarité = − distance entre V/A prédites par c (standardisées par type). « z − V/A » : cosinus après retrait de sa
régression linéaire sur la similarité V/A.

| modèle | similarité | parfum→chanson @1 / @5 | rang médian | centile moyen | chanson→parfum @1 / @5 | rang médian | centile moyen | p (perm.) |
|---|---|---|---|---|---|---|---|---|
| hasard | — | 0,011 / 0,053 | 47,5 | 0,50 | 0,012 / 0,060 | 42,5 | 0,50 | — |
| drop03_p10 (final) | z | 0,031 / 0,061 | 42,5 | 0,450 | 0,010 / 0,071 | 38,0 | 0,453 | 0,042 |
| drop03_p10 | V/A seule | 0,020 / 0,071 | 40,5 | 0,437 | 0,031 / 0,071 | 36,5 | 0,446 | 0,010 |
| drop03_p10 | z − V/A | 0,020 / 0,061 | 44,5 | 0,458 | 0,000 / 0,041 | 40,0 | 0,462 | 0,105 |
| po_l03_g1 | z | 0,020 / 0,061 | 45,0 | 0,444 | 0,000 / 0,092 | 37,0 | 0,442 | 0,019 |
| po_l03_g1 | V/A seule | 0,010 / 0,082 | 38,5 | 0,428 | 0,020 / 0,031 | 36,5 | 0,441 | 0,009 |
| po_l03_g1 | z − V/A | 0,020 / 0,041 | 45,0 | 0,453 | 0,000 / 0,071 | 36,0 | 0,451 | 0,042 |

Spearman entre la V/A prédite du parfum et celle de sa chanson (98 paires) : V 0,27 / A 0,13 (final),
V 0,22 / A 0,17 (`po_l03_g1`).

**Lecture.**

- Il y a un signal, faible : les bonnes chansons sont un peu au-dessus du milieu (centile 0,45 au lieu de 0,50),
  p ≈ 0,02–0,04. Avec 98 paires, le rappel@1/@5 est trop bruité pour conclure (3 paires bien classées premières).
- **La V/A seule fait aussi bien ou mieux** que z, et z sans sa part V/A n'est plus significatif pour le modèle
  final (p = 0,10). Le lien odeur → musique que voit le modèle sur des paires réelles est donc surtout émotionnel,
  comme les proxys de l'étape 6 le laissaient penser. La valence passe mieux que l'arousal.
- `po_l03_g1` (pseudo-paires de l'étape 6) : un peu mieux dans le sens chanson → parfum (centile 0,442 contre
  0,453) et z − V/A reste à p = 0,04, mais l'écart avec le modèle final est dans le bruit d'un jeu de 98 paires.
- Exemples bien classés (rang 1) : Madonna Truth or Dare ↔ Madonna « Girl Gone Wild », Nina Ricci L'Elixir ↔
  Florrie « Sunday Girl », Lancôme Idôle ↔ Sia « Unstoppable ». Très mal classés : Invictus ↔ Kanye West « Power »,
  Gentlemen Only ↔ Clock Opera, The One ↔ Carosone (`exemples_*.csv`).

## 5. Réglage fin en validation croisée (`tester.py plis`, `cv.sh`, `tester.py cv`)

- **Plis** : 5 plis par **marque** (37 marques, 19–20 paires par pli), pour qu'une marque, et une chanson reprise
  par deux parfums d'une même marque (« She's a Rainbow » pour Joy / Joy Intense...), ne soit jamais des deux côtés.
- **Réglage** : depuis `drop03_p10`, mêmes pertes, + InfoNCE CLAP (chanson) ↔ texte (parfum) sur **toutes** les
  ~78 paires du pli d'entraînement à chaque pas (faux négatifs masqués), poids `--lam_reel` 1 ou 5 ;
  lr 1e-4, 5 époques, choix de l'époque par le rappel@10 val audio → texte (qui ne voit pas les paires des pubs).
  Un **témoin** fait le même réglage sans les paires.
- Mesure sur le pli tenu à part, rangs parmi toutes les chansons (94) / tous les parfums (84), regroupés sur les
  5 plis :

| variante | parfum→chanson @1 / @5 | rang médian | centile | chanson→parfum @1 / @5 | rang médian | centile |
|---|---|---|---|---|---|---|
| départ (drop03_p10) | 0,031 / 0,061 | 42,5 | 0,450 | 0,010 / 0,071 | 38,0 | 0,453 |
| témoin (λ = 0) | 0,020 / 0,061 | 42,5 | 0,452 | 0,010 / 0,061 | 39,0 | 0,454 |
| λ_reel = 1 | 0,000 / 0,061 | 44,5 | 0,473 | 0,000 / 0,082 | 38,5 | 0,481 |
| λ_reel = 5 | 0,000 / 0,061 | 44,5 | 0,476 | 0,000 / 0,051 | 38,0 | 0,486 |

- Les paires d'entraînement sont **apprises par cœur** (perte ≈ 0,9 → 0,01) mais **rien ne passe aux marques
  tenues à part** : le centile se rapproche même du hasard (0,45 → 0,47–0,49).
- **Régressions** (pli 0, `evaluer.py`, comparé à `drop03_p10` et au témoin) :

| variante | audio→texte @1 / @10 | ρ V / A audio | mol→texte @10 | ρ V/A audio→parfums |
|---|---|---|---|---|
| drop03_p10 | 0,217 / 0,522 | 0,656 / 0,755 | 0,509 | 0,39 / 0,40 |
| témoin | 0,219 / 0,539 | 0,656 / 0,755 | 0,491 | 0,40 / 0,39 |
| λ_reel = 1 | 0,213 / 0,526 | 0,650 / 0,754 | 0,476 | 0,37 / **0,25** |
| λ_reel = 5 | 0,211 / 0,526 | 0,648 / 0,754 | 0,479 | 0,38 / **0,21** |

  audio → texte et V/A restent dans le bruit ; molécule → texte perd 1–1,5 point ; la cohérence d'**arousal**
  musique ↔ parfums voisins chute (0,40 → 0,21–0,25) : les paires des pubs tirent l'espace vers des associations
  de marque, pas d'émotion.

## Décision proposée

**Garder `drop03_p10`** (non remplacé). Le réglage fin sur les pubs n'est pas utile : il n'améliore pas le pli tenu
à part et casse une partie de la cohérence V/A. Les 98 paires deviennent un **jeu de test externe** du lien
odeur → musique (`tester.py test --modele <dossier>`), à garder pour toute variante future. Le constat principal :
sur des paires réelles, le modèle relie odeur et musique surtout par l'émotion (V/A), pas au-delà.

## Limites

- **Biais marketing** : la chanson est choisie pour l'égérie, la cible (rock pour les parfums masculins, pop pour
  les jeunes), la marque et l'époque, autant que pour l'odeur. Un parfum floral peut avoir une pub rock. La borne
  supérieure atteignable est donc basse, même pour un modèle parfait.
- **Peu de paires** (98) : un rappel@1 de 0,03 correspond à 3 paires ; seules les mesures sur tous les rangs
  (centile, permutation) ont un sens. Deux sites britanniques, pubs 2007–2020 surtout de grandes marques.
- **Correspondances** : version exacte du parfum parfois incertaine (EDT / EDP), choisie à la main ; vidéos YouTube
  vérifiées par le titre et la durée, pas à l'écoute (quelques versions live, remix ou clip).
- **Droits** : l'audio (extraits de 60 s) sert seulement à calculer les vecteurs CLAP sur deepeirb ; il n'est ni
  rapatrié ni partagé. Les CSV ne contiennent que des métadonnées publiques (marque, parfum, titre, artiste, URL).

## Fichiers

- `code/pubs/` : `collecte.py`, `curation.csv`, `relier.py`, `correspondances.csv`, `audio.py`,
  `rejets_manuels.txt`, `lance_audio.sh`, `tester.py`, `cv.sh`.
- `resultats/pubs_parfums/` : `pubs_brut.csv`, `paires.csv`, `recherche.csv` (vidéos choisies), `paires_plis.csv`,
  `test.json`, `test.log`, `exemples_<modèle>.csv`, `cv_l1.json`, `cv_l5.json`, `modeles_cv/` (configs, pertes,
  `resultats.json` du témoin et du pli 0, `cv.log`).
- Sur deepeirb seulement : `data/pubs_parfums/audio/` (wav), `clap.npy`, `plis/*.npz`, poids `resultats/modele/pubs/*`.
