# Journal de travail — projet odeur ↔ musique

Chaque entrée : **date**, **quoi**, **pourquoi**, **comment**, **résultat**. Ce fichier sert de base au PDF final
(`rapport/journal_travail.pdf`).

## Avant le 18 décembre (résumé)

- **9–12 déc. — recensement des datasets** (`slides/datasets.xlsx`) : ~170 datasets d'odeurs, de musique et
  d'émotion, triés en Oui / Peut-être / Non selon leur utilité pour notre pipeline par le texte.
- **11 déc. — téléchargement sur deepeirb** (`/data1/mcolin006/odeur-musique/data/`) et préparation
  (`code/prep/`) : une table musique, une table odeurs, une table d'évaluation, des « fiches » texte de même format
  des deux côtés, valence/arousal humaines ou calculées par le lexique NRC VAD.
- **12 déc. — choix du modèle** (proposé par Melissa) : espace commun multimodal (texte, musique, molécule),
  N décodeurs, et une branche autoencodeur à 23 nombres (21 familles olfactives + valence + arousal) qui contraint
  et interprète l'espace. Les familles et la V/A sont des cibles, jamais dans le texte d'entrée.
- **12 déc. — ajout de tous les datasets d'odeurs utiles** (Pyrfume, doevent, Scento, Luckyscent, Moss, Dejou…) :
  68 410 éléments côté odeurs. Parfumo a demandé le retrait de ses données : projet non publié, on les garde, avec
  une note « droits » par dataset.
- **12–13 déc. — dataset unifié** (`unifie/`, code `code/unifie/`) : un dossier par modalité, même nom de fichier
  `<SOURCE>-<id>` pour un même élément, doublons fusionnés, index avec split train/val/test.
  Incident : le ménage a supprimé des `.wav` d'origine et la reconstruction a ensuite effacé leurs `.opus` ;
  corrigé (`unifie/` fait foi, corbeille au lieu de suppression), audio récupéré.
  MusicCaps partiel (3 545 / 5 252) : cookies YouTube expirés.
- **13 déc. — test sans entraînement** (`code/test_mots/`, `resultats/test_mots/`) : le pont par les mots fait
  mieux que le hasard (corrélation valence 0,50, arousal 0,39 avec les vecteurs centrés), surtout grâce aux mots
  d'émotion, mais reste faible (Diatonic : pas mieux que « toujours Floral »).

## À partir du 18 décembre

(les entrées suivantes sont ajoutées au fur et à mesure ; le détail de chaque étape est dans `journal/0X_*.md`)

- **18 déc., 17 h 30 — plan de fin de projet** (`PLAN_FINAL.md`) : SSH coupé lundi 21/12 14 h → tout rapatrier
  avant. Encodeurs gelés + petits réseaux entraînés (rapide), conda partout, GPU partagés utilisés avec modération.
- **18 déc. — MusicCaps complété** (nouveaux cookies YouTube ; script `code/unifie/musiccaps_dl.sh`, env conda) :
  5 252 extraits avec audio, 268 définitivement retirés de YouTube. Piège : le Drive ne garde pas le droit
  d'exécution des `.sh` → les lancer avec `bash script.sh`.
- **18 déc. — vecteurs gelés** (`journal/01_features.md`) : CLAP, bge, Morgan pour 429 736 musiques, 484 821 textes,
  8 021 molécules, 391 extraits d'éval. **Écart au plan** : `laion/larger_clap_music` est cassé sur Hugging Face
  (vecteurs effondrés : similarité 0,999 entre textes sans rapport, retrouver le texte au niveau du hasard), vérifié
  avec deux versions de transformers ; remplacé par `laion/larger_clap_general` (tests de bon sens réussis : genre
  en zéro-shot 66 % contre 12,5 % au hasard).
- **18 déc., 21 h 40 — chaîne de nuit** (`code/modele/nuit.sh`) : attend les vecteurs, entraîne et évalue le modèle
  de base et 4 ablations, exporte la démo, pousse les résultats sur le dépôt HF privé `Melissa0/odeur-musique-suivi`
  (canal de secours lisible sans SSH ; une session Claude en Remote Control tourne sur deepeirb).
- **19 déc. matin — premiers résultats, modèle sous-entraîné** : la perte de validation monte dès l'époque 2,
  arrêt à l'époque 1 (~30 s). Résultats déjà au-dessus du hasard (rappel@10 0,40 ; V/A ρ 0,49 / 0,68 ; goût
  ρ sweet 0,71) mais Diatonic 0/7. Correction en cours (`journal/03_entrainement.md`).
- **19 déc., 9 h–10 h — entraînement v2** (`journal/03_entrainement.md`) : la remontée de val_nce venait des
  molécules (7 202 seulement, apprises par cœur) et de lots val non mélangés ; + 3 % de doublons JMC entre
  train et val/test (retirés). Arrêt sur le rappel@10 val, patience 5. Base : 37 époques, ~2,5 min ;
  rappel@10 0,52, V/A depuis l'audio ρ 0,65 / 0,74. 7 variantes en ~15 min. Modèle final = `base` (λ = 1).
  Diatonic reste un échec (CLAP ne distingue pas les 14 mélodies), branche molécules surapprend.
- **19 déc., 10 h 15 — rapatriement + démo locale** : `modele_final/` (40 Mo), `demo/vecteurs_odeurs.npz`
  (57 Mo), `resultats/modele/` (sans poids d'ablation ni cache), MD5 vérifiés. `demo.py` tourne sur le PC
  seul (env `dev`, ~35 s). Exemple dans `demo/exemple_sortie.txt`.
- **19 déc. — PDF** `rapport/journal_travail.pdf` (17 pages) : tout le travail, quoi / pourquoi / comment / résultat.
- **19 déc., après-midi — améliorations** (`journal/04_ameliorations.md`) : export de 49 409 musiques pour le
  sens odeur → musique ; familles de la démo affichées relativement à la moyenne ; branche molécules : dropout 0,3
  sur le projecteur molécule (y compris les bits d'entrée) + patience 10 → nouveau modèle final `drop03_p10`
  (audio→texte R@10 0,522, molécule→texte R@10 0,509 vs 0,459, V/A ρ 0,66 / 0,76). Évaluation croisée de
  toutes les modalités (reconstructions, voisins V/A). Constat : avec patience 5, l'arrêt était bruité.
- **19 déc., soir — démo toutes modalités + génération** (`journal/05_demo_toutes_modalites.md`) :
  `code/modele/requete.py` (audio, texte, SMILES ou id → c, voisins de tous types, MusicGen en option),
  `tests_demo.sh` (0 échec sur deepeirb). Corrections : pénalité des musiques « hubs », vote des tags pour le
  prompt, familles relatives à l'odeur moyenne. Exemples écoutables dans `demo/generations/`.
- **19 déc., 18 h 30 — entraînement plus long** (200 époques, patience 15, 2 graines) : val un peu meilleure,
  test identique au bruit près → plateau atteint, `drop03_p10` reste le modèle final.
- **19 déc., soir — piste des paires odeur–musique** : recherche (aucun jeu public de paires assez grand ; seule
  vraie source : Mesz, Gorla & Zarzo 2023, 14 pianistes × 20 odeurs, données non publiques → mail envoyé à
  B. Mesz le 19/12). Pseudo-paires musique→odeur (V/A + texte concordants, 1,2 M paires) et réglage fin
  (`journal/06_pseudo_paires.md`) : pas de régression, accord V/A des voisins meilleur (arousal 0,40 → 0,55),
  mais cosinus odeur→musique, Seeing Scent et Diatonic inchangés → `drop03_p10` reste le modèle final ;
  `po_l03_g1` gardé comme variante « émotion ».
- **20 déc. — piste 2 : pubs de parfums** (`journal/07_pubs_parfums.md`) : 98 vraies paires parfum ↔ musique de
  sa pub (adbreakanthems, tvadmusic ; 84 parfums, 37 marques). Test : lien faible mais significatif
  (rang médian 42,5 / 94, p = 0,04), pas meilleur que la V/A seule. Réglage fin en validation croisée par
  marque : surapprentissage, pas de gain, arousal dégradé → `drop03_p10` reste le modèle final ; les 98 paires
  servent de jeu de test externe. PDF mis à jour (31 pages).
- **20 déc. — données de B. Mesz** (`journal/08_mesz.md`) : 280 improvisations MIDI (14 pianistes × 20 arômes)
  + panel sensoriel, reçues par mail. Rendu piano (Salamander SF2, CC-BY), CLAP, test : le modèle ne retrouve
  pas l'arôme d'une improvisation mieux que le hasard (rang 10,3 / 20, p ≈ 0,14), la V/A seule non plus.
  L'effet de l'article est reproduit sur les MIDI (hauteur vs frais/chaud ρ = −0,63) : le signal existe
  (registre, densité) mais CLAP + notre modèle ne le captent pas ; le style du pianiste domine. Familles
  boisé / terreux depuis l'audio un peu corrélées au panel (ρ 0,53 / 0,45, non corrigé). Réglage fin en
  validation croisée : pire. `drop03_p10` reste le modèle final. Les moyennes par arôme (dérivées des données
  Mesz) ont été retirées du dépôt HF : données non redistribuables.
- **21 déc., 10 h — branche descripteurs musicaux** (`journal/09_descripteurs.md`) : 6 descripteurs librosa
  (registre, hauteur, densité…) bien corrélés au MIDI (hauteur ρ 0,85) ; tête texte → descripteurs en
  leave-one-aroma-out : pas mieux que l'existant (Mesz rang 10,0 / 20, pubs 47,5 / 94) → non intégrée. Une
  improvisation seule est dominée par le style du pianiste ; la correspondance n'existe qu'en moyenne.
- **21 déc., 10 h 40 — règle frais ↔ aigu dans la génération** (`journal/10_generation_hauteur.md`) : score
  frais–chaud prédit depuis le texte (familles c), qui suit la hauteur moyenne des improvisations en LOAO
  (ρ 0,42, p 0,04). Ajout au prompt MusicGen de « very high register, flute, celesta… » (frais) ou « bass
  register, cello, double bass… » (chaud). Musique générée pour les 20 arômes Mesz : hauteur vs frais/chaud du
  panel ρ = −0,52 (p 0,02 ; humains −0,58) ; hors Mesz, frais 22,8 demi-tons plus aigus que chauds (p 0,03),
  contre −6,2 sans règle. Intégrée par défaut dans `requete.py` (`--sans_regle_hauteur` pour comparer) ;
  `tests_demo.sh` 0 échec ; exemples régénérés.
- **21 déc., 10 h — liaison sans SSH vérifiée** : la session Remote Control « deepeirb » exécute les demandes
  et dépose les retours sur le dépôt HF privé (règle permanente ajoutée, à la demande de Melissa, pour
  `hf upload` vers `Melissa0/odeur-musique-suivi` uniquement).
- **21–22 déc., nuit — musique → odeur avec la règle inverse aigu → frais** (`journal/11_musique_vers_odeur.md`),
  fait sur le PC (SSH déjà coupé) : hauteur piptrack réécrite en numpy, score frais de la musique
  = 0,70 × hauteur standardisée (pente calée sur les extraits hors Mesz de l'étape 10), reclassement
  cos − 0,5·|Δfrais|. Mesz niveau arôme : pas de gain avec la standardisation a priori (10,2 → 11,4, hasard
  10,5), 9,35 (p 0,11) en standardisant sur les 20 ; 10 musiques générées : bon côté 0,41 → 0,74 ; Diatonic,
  familles par vote de 10 voisins r 0,49 contre 0,16 pour c (fragile). Intégré à `requete.py` : affichage
  (hauteur, frais prédit, familles par vote) ; reclassement en option `--regle_musique`. Pubs, V/A humaine,
  Mesz par improvisation et 372 extraits : à lancer sur deepeirb (`code/musique_odeur/lance.sh`).
- **21–22 déc. — musique → odeur, règle inverse aigu → frais** (`journal/11_musique_vers_odeur.md`) : hauteur de la
  musique → score frais/chaud, reclassement des odeurs voisines, familles par vote des parfums. Tests sur deepeirb
  (lancés via la session Remote Control, SSH coupé) : pubs dégradées (rang 42,5 → 49 / 94), V/A humaine échangée
  (V 0,40 → 0,31, A 0,29 → 0,39), Mesz pas mieux sauf avec une standardisation non indépendante. La règle reste
  une option (`--regle_musique`). Conclusion du projet : dans ce sens, seule l'émotion passe.
- **22 déc. — test d'écoute humain** (`evaluation_humaine/`) : 10 odeurs × 2 extraits générés (avec / sans la règle
  frais ↔ aigu), page web partagée. Version 1 jugée mauvaise à l'écoute (le prompt reprenait les tags des musiques
  voisines : genres au hasard, voix, foule) → version 2, prompt construit seulement depuis les prédictions du modèle
  (base « instrumental, no vocals, soft ambient piece » + V/A + familles + règle). Hauteur frais − chaud : +18,3
  demi-tons avec la règle, −1,5 sans. Premiers codes (3 personnes) : 80 % de bonnes réponses avec la règle contre
  43 % sans. Les deux versions de prompt sont gardées dans `final/code/demo.py` (`--prompt propre|voisins`).
- **22 déc. — retour au plan initial : décodeurs génératifs** (`journal/12`, `journal/13`). Constat de Melissa : les
  décodeurs actuels ne reconstruisent que les vecteurs des encodeurs, et la génération passe par un prompt texte
  écrit à la main, donc l'espace commun ne pilote pas vraiment la génération. On ajoute donc un décodeur génératif
  par modalité, en gelant notre modèle et les modèles génératifs, et en n'entraînant qu'un adaptateur :
  z → entrée de MusicGen (musique), z → préfixe d'un petit modèle de langage (texte), z → SMILES caractère par
  caractère (molécule). Comparaison prévue pour la musique : adaptateur z, prompt construit, et nom de l'odeur donné
  brut à MusicGen (ce dernier répond à la question « à quoi sert le modèle ? »).
- **22 déc. — modèle v2, de bout en bout** (`journal/14_modele_v2.md`, code `code/v2/`). Décidé avec Melissa :
  **plus rien de gelé** et **un seul tronc commun**. Entrée (audio, texte ou molécule) → son encodeur affiné →
  petite couche d'entrée par modalité (tailles différentes : 512 / 768 / graphe) → **tronc partagé** → z (512) →
  branchés directement sur z : décodeur musique (MusicGen affiné légèrement) → audio, décodeur texte (petit LM
  affiné légèrement) → texte, décodeur molécule → SMILES, et la branche z → c → z'. L'empreinte de Morgan,
  qui n'est pas un réseau, est remplacée par un petit réseau sur le graphe de la molécule.
  Pertes : reconstruction dans sa modalité, reconstruction croisée sur les vraies paires, contrastive, familles,
  V/A, λ‖z − z'‖². Même split qu'en v1 pour que les comparaisons tiennent.
  Conséquence acceptée : plus de vecteurs précalculés, l'audio est relu à chaque pas, l'entraînement passe de
  3 min à plusieurs jours sur deepeirb. Le modèle v1 (`drop03_p10`) reste la référence de comparaison, et tous
  les résultats actuels des slides viennent de lui.
