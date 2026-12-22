# 05 — Démo toutes modalités (requête → c, voisins, musique générée)

## Quoi

`code/modele/requete.py` est un seul point d'entrée pour interroger l'espace commun z, quelle que soit la modalité :

| entrée | encodeur gelé | branche du modèle | centrage de la requête |
|---|---|---|---|
| `--audio fichier` | CLAP (`clap_audio` de `demo.py`) | audio | `moy_audio` |
| `--texte "..."` | bge-base-en-v1.5 | texte | `moy_parfum` par défaut (`--centre` : matiere, odeur, texte_musique, texte_molecule) |
| `--smiles "..."` | Morgan rayon 2, 2048 bits (RDKit) | mol | `moy_molecule` |
| `--id XXX` | z déjà stocké (déjà centré) | — | — |

Pour toute entrée, il affiche :
- **c** : valence et arousal, puis les 6 familles en tête. Si `modele_final/calibration_c.npz` existe, les familles sont relatives : (logit − moyenne) / écart-type sur 5 000 musiques du test. Sinon, ce sont les valeurs brutes ;
- **les k voisins de chaque type** : parfums, molécules, matières premières, odeurs nommées (`vecteurs_odeurs.npz`) et musiques avec leur légende (`musiques.npz`) ;
- `--decoder` : la sortie des décodeurs. On donne le cosinus (ou le Tanimoto pour Morgan) entre l'entrée et sa reconstruction. On compare les bits Morgan reconstruits (seuil 0,5) à 22 molécules connues (vanilline, limonène, linalol…) par Tanimoto. On cherche aussi les fiches matière / odeur les plus proches du vecteur bge reconstruit : les 765 fiches courtes sont réencodées une fois, avec un cache dans `~/.cache/odeur_demo_bge_noms.npy` ;
- `--generer` : génération MusicGen depuis les musiques voisines (`--duree`, `--nom`, `--prompt` pour forcer le prompt).

`odeur_vers_musique.py`, prévu au départ, n'a pas été gardé : `requete.py --texte ... --generer` fait la même chose.

## Pourquoi / comment

- **Texte** : on utilise bge par `transformers` (pooling CLS puis normalisation L2), car `sentence_transformers` n'est pas dans l'env local. C'est la configuration de pooling publiée avec le modèle (`1_Pooling/config.json` : `pooling_mode_cls_token`), donc le même vecteur que `texte_bge.py`. Il n'y a pas d'instruction de requête, comme à l'entraînement. Les fiches d'odeurs commencent par `sensory:`, on ajoute donc ce préfixe à la requête. bge est un modèle anglais : un petit dictionnaire `FR_EN` traduit les mots d'odeur français courants (vanille → vanilla, fumée → smoke…). C'est rudimentaire : il vaut mieux écrire en anglais.
- **Centrage** : on suit la règle d'`exporter_demo.py`. On calcule z_centré = normalize(z − moy_<type de la requête>), puis le produit scalaire avec les z stockés, qui sont déjà centrés par type. Cela retire les « hubs » (journal 02 et 04). Pour un texte d'odeur libre, on centre avec `moy_parfum` par défaut, parce qu'une liste de notes ressemble à une fiche de parfum.
- **Audio** : on veut réutiliser `clap_audio()` de `demo.py` sans le modifier. Or `demo.py` lance argparse et le calcul au niveau du module, donc un simple `import demo` exécuterait la démo. `requete.py` lit donc `demo.py` avec `ast` et n'exécute que ses imports et la fonction `clap_audio`. Il suffirait d'ajouter un `if __name__ == "__main__":` dans `demo.py` pour pouvoir faire un import normal.
- **`--id`** : pour une odeur, z et c viennent de `vecteurs_odeurs.npz` (c est stocké après sigmoid ; on reprend le logit pour la calibration). Pour une musique, `musiques.npz` ne stocke que le z centré : on ne peut alors donner ni c ni les décodeurs.
- **Prompt MusicGen** (volontairement simple) : on prend les tags de la légende de la musique la plus proche, c'est-à-dire la partie avant « ; » sans le préfixe `sensory:`. On retire ce qui parle de voix et de qualité d'enregistrement (« low quality », « vocal »…) : MusicGen-small chante mal et on ne veut pas lui demander une mauvaise qualité. On garde 8 tags au plus, puis on ajoute des mots d'ambiance tirés de c : arousal < 0,4 → « calm, slow », > 0,6 → « energetic » ; valence < 0,4 → « dark, melancholic », > 0,6 → « bright, warm ». Les légendes voisines décrivent déjà de la musique dans le vocabulaire de MusicCaps, sur lequel MusicGen est à l'aise. Les mots V/A ajoutent l'information propre à l'odeur.
- **MusicGen** : `facebook/musicgen-small` avec `MusicgenForConditionalGeneration` et `AutoProcessor` (API vérifiée dans la doc transformers). On utilise `do_sample=True` et `guidance_scale=3`. `max_new_tokens = durée × frame_rate` (50 Hz, donc 500 jetons pour 10 s). Le modèle tourne en fp16 sur GPU et en fp32 sur CPU. Le wav (32 kHz, int16, scipy) est écrit dans `<dossier de vecteurs_odeurs.npz>/generations/<nom>.wav`.
- **Chemins** : `requete.py` trouve tout seul `modele_final/` et `demo/` (PC) ou `resultats/modele_final/` et `resultats/demo/` (deepeirb). Le GPU est choisi par `choisir_gpu()` : la carte qui a le plus de mémoire libre.

## Tests

`code/modele/tests_demo.sh` lance 2 audios (`demo/exemples/`), 3 textes (« rose et vanille, doux », « fumée, cuir, bois brûlé », « agrumes frais, menthe »), 3 SMILES (vanilline, limonène, linalol), 2 ids (`MATIERE-vanilla`, `MUSICCAPS--0Gj8-vB1q4`) et une génération de 5 s. Il vérifie que tout tourne. Il vérifie aussi le bon sens des voisins par mots-clés : vanilline → vanille / gourmand, limonène → agrumes, etc. Le code de retour est le nombre d'échecs.

```
HF_HOME=/data1/mcolin006/odeur-musique/hf_cache \
PY="nice -n 19 /data1/mcolin006/conda/bin/conda run --no-capture-output -n odeur python -u" bash tests_demo.sh
```

## Résultats

- **MusicGen-small sur le GPU du PC (RTX A500, 4 Go)**, prompt fixe « calm ambient piano with soft strings », 500 jetons (9,9 s d'audio) : **7,2 s en fp16** (1,3 Go de pic), 13,6 s en fp32 (2,7 Go). Le premier chargement, avec le téléchargement, prend environ 40 s. Le fp16 ne donne ni NaN ni saturation.
- **Fichiers de la démo** : `musiques.npz` contient 49 409 musiques (MTT 15 000, JMC 12 000, WikiMute 8 453, MusicCaps 5 251, MTG 4 000, MERGE 2 000, EMID, DEAM 1 000 chacun, Song Describer 705), avec des z déjà centrés par `moy_audio`. `vecteurs_odeurs.npz` contient maintenant les moyennes `moy_*` par type.
- **Pas encore testé** : `requete.py` lui-même, c'est-à-dire les voisins, le prompt, les décodeurs, la génération depuis les voisins et `tests_demo.sh`. Le calcul local a été arrêté à la demande de Melissa, et l'accès SSH à deepeirb n'était pas autorisé pour cet agent. Seule la syntaxe a été vérifiée (`py_compile`, `bash -n`). La pertinence des voisins et des prompts reste donc à juger au premier lancement.

## Limites connues

- La traduction français → anglais est un petit dictionnaire ; une phrase française complexe sera mal encodée par bge.
- Le prompt ne reprend qu'une seule légende voisine. Si elle est pauvre (MTT : quelques tags), la musique générée sera générique.
- Les familles « relatives » sont calibrées sur des musiques. Pour une requête odeur (texte, SMILES), elles se lisent comme « plus Floral qu'une musique moyenne », ce qui est moins naturel.
- `--decoder` côté Morgan : on ne compare qu'à 22 molécules connues, car les empreintes des 8 021 molécules ne sont pas dans les fichiers de la démo.

## Tests sur deepeirb et corrections (19 déc., soir)

- **Premier passage de `tests_demo.sh`** sur deepeirb (env `odeur`, transformers 5.27) : 0 échec. Les 4 modalités
  d'entrée (audio, texte, SMILES, id) tournent ; le bon sens est vérifié (vanilline → vanille/gourmand,
  limonène → agrumes, linalol → floral/lavande, « fumée, cuir » → cuir, fumée, braises). MusicGen : ~6,5 s pour
  10 s d'audio sur une carte.
- **Problème 1 : voisins musique d'une odeur = bruit** (effets sonores, bébé qui pleure, tutoriels). Cause :
  certaines musiques sont proches de tout (« hubs »), et le cosinus odeur↔musique est faible (~0,3).
  Correction : score = cosinus − popularité de la musique (moyenne de ses 10 odeurs les plus proches parmi 2 000
  tirées au hasard, idée de CSLS ; calculé une fois, `musiques_hubs.npy`), et on écarte les extraits dont la
  légende indique que ce n'est pas de la musique (tutoriel, parole, bruitage). Option `--sans_hubs` pour comparer.
- **Problème 2 : prompt MusicGen pris sur une seule légende**, donc bruité. Correction : vote des tags sur les
  20 musiques voisines, + « bright/dark » et « energetic/calm » d'après la V/A prédite.
- **Problème 3 : familles relatives illisibles pour une odeur** (Chypre +8,2 pour le limonène) : la calibration
  venait des musiques. Correction : requête odeur → comparée à l'odeur moyenne (c de toutes les odeurs de la
  démo) ; requête audio → à la musique moyenne (`calibration_c.npz`).
- **Résultat** (prompts obtenus) :
  - « agrumes frais, menthe » → percussion, high pitched, cymbals, shrill, bright, calm ;
  - « fumée, cuir, bois brûlé » → rock, metal, heavy, loud, dark, calm ;
  - « rose et vanille, doux » → lounge, soft, ambient, filmscore, bright, calm ;
  - vanilline (SMILES) → electronic, piano, house, strings, bright, calm.
  Les wav sont dans `demo/generations/`. Les contrastes (clair/aigu pour les agrumes, sombre/lourd pour la fumée,
  doux pour la rose-vanille) sont cohérents ; la liaison odeur → musique reste faible (le modèle n'a jamais vu de
  paires odeur–musique : elle passe uniquement par l'espace commun appris avec le texte).
- Après corrections, `tests_demo.sh` : 0 échec.

## Mise à jour avec le modèle final `drop03_p10` (19 déc., ~18 h 30)

- Le modèle final a changé (`journal/04_ameliorations.md`) et `musiques.npz` a été réexporté : le cache des
  hubs est maintenant recalculé automatiquement s'il est plus ancien que `musiques.npz`.
- Les tags du prompt sont limités à 3 mots (genres, instruments) pour éviter des phrases entières.
- `tests_demo.sh` avec le nouveau modèle : **0 échec**, tous les tests de bon sens OK.
- Nouveaux prompts (wav dans `demo/generations/`, anciens dans `avant_04/` sur deepeirb) :
  - agrumes, menthe → shrill, droning, reverberating sounds, vibrations, healing, therapeutic, bright, calm ;
  - fumée, cuir, bois brûlé → live performance, metal, distorted, guitar solo, punk, dark, calm ;
  - rose et vanille, doux → corporate, guitar, strings, soft, jazz, lounge, bright, calm ;
  - vanilline (SMILES) → piano, strings, classical, ambient, filmscore, pop, bright, calm.
- Commande de test sur deepeirb : `cd code/modele && HF_HOME=/data1/mcolin006/odeur-musique/hf_cache
  PY='nice -n 19 /data1/mcolin006/conda/bin/conda run --no-capture-output -n odeur python -u' bash tests_demo.sh`
  (attention : sans `PY`, le script cherche `conda` dans le PATH et échoue).
