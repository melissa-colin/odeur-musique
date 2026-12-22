### Téléchargements encore en cours (relancer les scripts quand ils sont finis)

- **MTG-Jamendo** : 18 486 lignes construites depuis `autotagging_moodtheme.tsv` (+ tags genre/instrument de
  `mtg-jamendo-dataset/data/autotagging.tsv`), chemin attendu `musique/mtg_jamendo/audio/<PATH>` après
  décompression des .tar. `audio_present=False` partout pour l'instant ; `duration_s` vient du TSV (piste entière).
  Relancer `python build_music.py mtg_jamendo && python embed.py music`.
- **MusicCaps** : 3 448 wav / 5 521 lignes (178 vidéos dans `manquants.txt`). `.part/.mp4/.m4a` ignorés.
- **JamendoMaxCaps** : seuls les parquet complets de `data/` sont indexés (2 022 / 2 272 au moment du calcul) ;
  `final_caption30sec.jsonl` n'est pas encore arrivé (il vient après `data/` dans l'ordre de téléchargement), donc
  aucune légende Qwen2-Audio : `caption_kind=none`, fiche = tags Jamendo (genres, instruments, vartags,
  vocal/instrumental, tempo). `build_jmc_index.py` est incrémental et lira les légendes quand le fichier sera là.
  46 pistes stockées deux fois (lignes consécutives d'un même parquet) : on garde la première.
  Durées prises dans les métadonnées JSONL (892 pistes sans durée).
- **WikiMuTe** : 8 832 fichiers audio distincts dans `all.csv` (lignes regroupées par fichier, aspects et
  phrases fusionnés), 8 455 présents. 2 fichiers `.ogv` (vidéo) signalés par la colonne `video`.

### Données manquantes ou ambiguës

- **CAL500** : l'archive audio ne contenait pas les annotations. J'ai récupéré `CAL500_noAudioFeatures.tar.gz`
  (même serveur UCSD) dans `musique/cal500/noAudioFeatures/` (vocab, hard/softAnnotations). 502 chansons
  annotées, 500 mp3 (manquent `crosby_stills_and_nash-guinnevere`, `radiohead-karma_police`).
  Tags = annotations « hard » (≥ 80 % d'accord) ; émotions = `Emotion-*` avec soft ≥ 0,5 et > `NOT-Emotion-*`.
- **EMID** : l'audio est bien dans les parquet HF (`audio_path = parquet::ligne`) mais 731 clips ont des octets
  vides → `audio_present=False`. Les lettres A–M (colonne `genre`) ne sont pas documentées dans le dépôt :
  l'étiquette `emid_category` est déduite des données (sentiment le plus sur-représenté). La colonne `emotion`
  (11 nombres) n'est pas documentée → non utilisée (pas de V/A annotée, `va_source=lexique`). Mots d'émotion =
  sentiments de `feeling` cités par ≥ 25 % des auditeurs (sinon le premier).
- **MagnaTagATune** : 3 mp3 vides (connus). Légendes LP-MusicCaps-MTT (`caption_summary`, générées) jointes par
  `track_id = clip_id` pour 21 639 clips ; 4 221 clips sans tag ni légende ont une fiche VIDE (à filtrer).
- **MERP** : V/A statiques = moyenne temporelle puis moyenne sur auditeurs des notes BRUTES ([-1,1]) restreintes aux
  couples (auditeur, morceau) conservés dans `annotations_filtered` (les valeurs filtrées sont re-normalisées
  min-max par auditeur, ce qui efface le niveau absolu). Pas de tags ni de texte.
- **PMEmo** : 767 morceaux annotés (794 refrains). Commentaires : seuls les commentaires SoundCloud (anglais) sont
  utilisés pour extraire des mots d'émotion (mot présent dans ≥ 2 commentaires, 5 max ; colonne
  `emotion_from`) — très bruité (souvent « love ») ; NetEase (chinois) ignoré. Chemins dans `comments_path`.
- **Emotify** : 400 extraits ; `track id` 1–100 classical, 101–200 rock, 201–300 electronic, 301–400 pop (vérifié
  sur data.csv) → fichier `<genre>/<id - décalage>.mp3`. Mots d'émotion = GEMS-9 cochés par ≥ 50 % des auditeurs,
  sinon le(s) plus voté(s) ; proportions dans `emotion_scores`.
- **Soundtracks** : Set 2 (110) + les extraits du Set 1 non repris dans le Set 2 (colonne `link`) = 368. Échelles
  1–9 → (x−1)/8, arousal = `energy`. Émotions = échelles discrètes ≥ 5 (sinon la plus haute). Set « 1min » ignoré.
- **DEAM** : V/A statiques moyennes 1–9 → (x−1)/8. Tags = genre des métadonnées (les labels last.fm 2014, très
  bruités, ne sont pas utilisés).
- **MERGE** : `MERGE_Audio_Complete` (3 554) ; V/A déjà dans [0,1] ; émotions = `MoodsAll` AllMusic ; tags =
  genres + styles + thèmes ; paroles (`lyrics_path`) via la correspondance Audio_Song ↔ Lyric_Song du Bimodal.
- **4Q** : pas de V/A numérique (seulement le quadrant, colonne `quadrant`) → V/A lexique.
- **MIREX-like** : catégorie d'humeur = ligne i de `categories.txt` pour `i.mp3` (vérifié avec le .bat fourni).
- **emotify_plus** : téléchargement en échec (403), non utilisé. **MOODO** et **LP-MusicCaps-MSD** présents mais non
  demandés (pas d'audio MSD).

### Recouvrements entre sources (à gérer avant tout découpage train/val)

- song_describer ⊂ MTG-Jamendo : 299 pistes communes avec le sous-ensemble mood/theme, 206 avec JamendoMaxCaps ;
  MTG-Jamendo ∩ JamendoMaxCaps : 8 376 pistes (mêmes identifiants Jamendo).
- 4Q ∩ MERGE : 893 / 900 (mêmes identifiants AllMusic, colonne `allmusic_id`) ; MIREX-like vient aussi d'AllMusic.
- MERP contient 4 morceaux DEAM (`deam_*`) ; MOODO reprend des extraits DEAM.
- Éval : sonic_seasoning `tasty-musicgen` = les 100 clips de crosscultural_taste (notes agrégées identiques à
  1e-16 près) ; sonic_seasoning `annotated-corpus` Guedes2023 = les clips de taste_affect.

### Odeurs

- Parfumo : **21 accords** distincts seulement (pas 22) — liste dans `parfumo_accords.json` ; la valeur
  « Main Accords » (10 lignes) est un artefact de scraping, retirée. 17 200 parfums sans accord ni note écartés,
  44 URL en double retirées. Pas de texte descriptif dans le CSV (`text` vide).
- **Fuite des familles (v2)** : les accords (= cible) ne sont plus dans `descriptors`/`fiche` des parfums, seulement
  dans `accords22`/`accords_vec`. 31 153 parfums ont une fiche (notes), 10 928 n'ont que des accords → fiche vide,
  `fiche_vide=True` (cible seulement). Fuite résiduelle « douce » : certaines NOTES Parfumo portent un nom de famille
  (« woody notes », « green notes », « citrus notes »… dans 4 770 fiches ; un mot d'accord apparaît dans au moins une
  note de 6 914 fiches) ; ce sont de vraies notes, gardées.
- **Molécules multi-sources (v2)** : une ligne par CID (`mol:<CID>`), les anciens id `goodscents:<CAS>` et
  `leffingwell:<CID>` n'existent plus. GoodScents passe par `stimuli.csv` (CAS → CID ; 4 626 stimulus → 4 561 CID).
  Leffingwell : 35 id négatifs (pas de CID PubChem) gardés tels quels (`mol:-…`). Mots par source :
  arctander_1960 (`behavior_1_sparse` Labels + description libre `behavior_2` dans `text`, stimulus → `new_CID`),
  aromadb (`Filtered Descriptors`), flavordb (`Odor Percepts` seulement : 525 CID sur 25 595, les goûts et les
  modificateurs ne sont pas pris ; contient des mots peu informatifs : odorless, peculiar, reminiscent…), flavornet,
  ifra_2019 (3 descripteurs), sigma_2014 (69 produits identifiés par CAS seulement, sans CID → écartés),
  sharma_2021a (`Decriptors`, sans `Modifiers` qui sont des mots d'intensité), dravnieks_1985, keller_2016.
  Ignorés : superscent et fragrancedb (listes de molécules, aucun mot), sisson_2024 (28 paires de molécules
  seulement, pas de mot par molécule), nat_geo_1986 (non demandé ; `behavior.csv` est un pointeur git-lfs vide).
- **Dravnieks** : « percent applicability » (0–100, moyenne panel), concentration `high` si elle existe ; seuil
  **≥ 20** = ~5 % des couples (stimulus, descripteur), ~4,6 mots par molécule, 3 stimulus sans mot (≥ 25 en laisse
  24, ≥ 15 donne ~7,3 mots). 16 stimulus sans CID (non résolus par Pyrfume) écartés. Libellés
  multiples découpés (« SHARP, PUNGENT, ACID » → 3 mots ; parenthèses, « etc. » et « other than citrus » retirés).
- **Keller 2016** : concentration la plus forte de chaque molécule (87,6 % des essais « I smell something » contre
  62,5 % à la faible) ; seuls ces essais comptent. Descripteurs (20, échelle 0–100, non coché = 0) : seuil
  **moyenne ≥ 10** = ~10 % des couples, ~2,2 mots/molécule, 31 molécules sans mot (≥ 15 en laisse 182 sans mot).
  Agrément = moyenne de « HOW PLEASANT » / 100, intensité = « HOW STRONG » / 100 (colonne `intensity_human`).
  2 stimulus ont un CAS au lieu du CID dans `stimuli.csv` (corrigés via `molecules.csv` : 8038, 1549778). La réponse
  libre « THE ODOR IS: » n'est pas utilisée.
- **Valence humaine** (`valence_human`, [0,1], moyenne des sources disponibles) : keller_2016 (480), snitz_2019
  (Pleasant 1–100 → (x−1)/99, bornée ; SmellSpace + groupe contrôle ; mélanges exclus ; Musk/Galaxolide = même CID
  91497 moyennés ; NE = solvant IPM gardé), ma_2021 (PA/PB = composants notés seuls, 0–10 ; mélanges PAB ignorés),
  arshamian_2022 (rangs 1 = plus agréable … 10 entre 10 odeurs → (10 − rang moyen)/9, échelle RELATIVE à ces 10
  odeurs ; behavior_1 + labo Mainland). 515 molécules au total ; les sources ne concordent pas toujours (ex. hexanal
  keller 0,20 / ma 0,51) : détail dans `valence_human_by_source`. Quand elle existe, `valence` = valence humaine et
  `va_source=annot` ; l'arousal reste lexique. ATTENTION : la fiche contient alors la valence humaine (format
  imposé « valence x, arousal y ») ; si la valence sert de cible, retirer cette partie de la fiche en entrée.
- Les descripteurs d'odeur sont surtout sensoriels : peu de fiches odeur ont une partie « emotion »
  (154 Parfumo, 756 molécules sur 8 022 en v2, contre 7 GoodScents en v1 : textes Arctander et sources ajoutées) ;
  hors valence humaine, la V/A odeur vient du lexique NRC sur les descripteurs. Côté musique, la V/A
  lexique est calculée de la même façon (moyenne NRC des termes de la fiche) : les deux restent comparables.
- GEOS n'existe pas sous forme de fichier dans `vocab/` : la liste de mots est saisie à la main dans `common.py`
  (à vérifier contre Chrea et al. 2009).

### Odeurs v3 (12/12/2026) : sources parfum ajoutées, fusion, `fiche_entree`

- **Entrée texte = `fiche_entree`** : fiche SANS valence/arousal (et sans familles, qui n'ont jamais été dans les
  fiches) ; les embeddings `emb_text_odeurs.npy` sont calculés dessus. `fiche` (format v2 avec V/A) est gardée pour
  compatibilité. Vérifié : 0 `fiche_entree` contient « valence x / arousal y », 0 contient un libellé de famille
  doevent/Scento exact. Fuite résiduelle « douce » : notes ou descriptions qui contiennent un mot de famille
  (« woody notes », « a fresh floral… ») et mots Scento `character` (floral, woody, fresh…), proches des familles.
- **perfume-dataset (junyeong-nero)** re-téléchargé dans `odeurs/perfume_moods/data/` : 42 095 lignes (42 079 URL),
  toutes parfumo.com = export du CSV Parfumo TidyTuesday. 42 079 URL ⊂ les 59 281 du CSV, aucune en plus ; notes /
  accords identiques au CSV sauf ~30 lignes. `description` = gabarit généré (« X by Y, released in Z. Main accords
  include … », donc contient les accords = cible : NON utilisée), `reviews` vide partout, **aucune humeur par
  parfum**. Rattaché par URL : 42 070 parfums Parfumo (9 URL correspondent à des lignes Parfumo écartées, sans accord
  ni note). Humeurs : règles `config/mood_rules.json` appliquées comme `src/normalize/moods.py` (accords ∪ notes ∪
  termes de la description gabarit, scores additionnés plafonnés à 0,99) → `humeurs_regles` (JSON) et
  `emotion_words` ; 41 747 parfums ont ≥ 1 humeur. Comme elles dépendent des accords (cible), elles sont listées dans
  `emotion_words_hors_entree` et retirées de `fiche_entree` (elles restent dans `fiche`).
- **Fusion des parfums** : clé = (marque, nom) normalisés (ASCII, minuscules, ponctuation retirée, concentration
  finale retirée : eau de parfum/toilette/cologne, extrait, parfum, edp…, mots de marque parfums/perfumes/paris/…
  retirés, ~30 alias de marques vérifiés à la main contre Parfumo : rabanne → paco rabanne, by kilian → kilian,
  bulgari → bvlgari…) ; variantes essayées : nom sans la marque en tête, nom sans année finale. Parfumo garde une
  ligne par URL ; à clé égale (concentrations distinctes chez Parfumo), les autres sources sont rattachées au parfum
  Parfumo le plus noté. EDT/EDP d'un même parfum dans une autre source sont donc fusionnés. perfume_occasion n'a pas
  de marque : rattaché par nom seul si toutes les entités de ce nom ont la même marque (10 noms ambigus laissés à
  part). Spot-checks corrects, quelques erreurs possibles (éditions/flankers homonymes).
  Résultat : 59 623 parfums ; recoupements (hors perfume_dataset, qui est 100 % Parfumo) : 10 248 parfums dans ≥ 2
  sources ; parfumo∩doevent 9 110, parfumo∩luckyscent 936, parfumo∩scento 639, doevent∩luckyscent 976,
  doevent∩scento 915, scento∩luckyscent 221, occasion∩(parfumo 38, doevent 44, scento 28, luckyscent 18).
  Doublons internes fusionnés : doevent 960 (71 exacts + variantes de concentration), luckyscent 39, scento 28.
  17 542 parfums absents de Parfumo. Détail : `fusion_parfums.json`.
- **doevent_perfume** : notes = `ingredients`, texte = `description` (54 vides) ; cibles `famille_doevent` (7),
  `sousfamille_doevent` (15), `fragrances_doevent` (libellé roue des parfums, contient la famille : hors fiche).
- **Scento** : notes = `notes`, texte = `description`, `character` → `emotion_words` (dans `fiche_entree`),
  `famille_scento` = [family, secondary_family] (14 classes), `saisons_scento`, `moments_scento`. Les 420 matières
  premières → lignes `type=matiere` (texte = `smell`, descripteur = nom, cible `famille_matiere_scento`, 17 classes).
- **kaggle_luckyscent** : notes + description (latin-1 ; 80 sans notes).
- **perfume_occasion** : 100 textes originaux seulement (1 243 augmentés synthétiques ignorés), colonne `occasion`.
- **Moss 2016** (200) et **Dejou 2026** (145) : `type=odeur_nommee`, texte = nom de l'odeur ; Pleas. 1–7 →
  (x−1)/6, Hedonicity 1–9 (Dravnieks et al. 1984, observé 1,25–8,53) → (x−1)/8 dans `valence_human` ; Moss Int.
  1–7 → `intensity_human`. Pas de rapprochement entre les deux listes ni avec les molécules.
- **Lexiques** : `vocab/reymore/*.csv` sont des pages HTML de connexion OSF (aucune donnée) — à re-télécharger.

### Évaluation

- **diatonic_scent_imagery** : Exp. 2 = votes famille (Fresh/Floral/Woody/Oriental) et sous-famille pour 7 mélodies
  (125 sujets). Exp. 1 n'a pas de vote de famille : cibles = moyennes des 15 échelles bipolaires, textes libres
  (`target_texts`) et mots codés de la question ouverte (`target_words`, `target_themes`) ; on ajoute 14 lignes
  `exp1_fragrance_ref` (sans audio) avec les mêmes mesures pour les 14 familles de parfum, pour comparer
  mélodie ↔ famille par profils. « Lorian » = Locrian (coquille des en-têtes).
- **seeing_scent_in_sound** : descriptions d'odeur et d'image libres par extrait (249 sujets). Les thèmes codés du
  script R dépendent de fichiers absents de l'archive (`Codes Cleaning/*.csv`) → non reproduits ; les tâches de
  regroupement (`Grouping_k`, `Q_k_Group`) ne sont pas extraites.
- **taste_affect** : % de sujets associant chaque goût + moyennes émotion / V/A perçues (P) et ressenties (F),
  gardées BRUTES (`*_raw`) : l'échelle n'est pas documentée dans les fichiers (max observé 6,38, compatible avec
  1–7, à vérifier dans Guedes et al. 2023).
- **crosscultural_taste** : l'audio n'est pas dans l'archive Zenodo ; on pointe vers les wav de sonic_seasoning.
  Notes par cohorte (JP/ES/IT…, z-scores) dans `target_by_cohort_z`.
