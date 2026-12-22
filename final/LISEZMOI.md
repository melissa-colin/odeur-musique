# Odeurs ↔ musique : version finale du code

Un espace commun `z` pour l'audio (CLAP), le texte (bge) et les molécules (empreinte de Morgan). Trois encodeurs
gelés, et des petits réseaux entraînés : projecteurs vers `z`, décodeurs, et la branche interprétable
`z → c → z'` (`c` = 21 familles olfactives + valence + arousal). Le modèle final est `drop03_p10` (λ = 1,
dropout molécule 0,3, patience 10). Le code de développement complet, avec les variantes abandonnées, reste
dans `../code/`.

## Fichiers

| fichier | rôle |
|---|---|
| `code/features.py` | vecteurs gelés : CLAP (audio), bge (texte), Morgan (molécules) → `.npy` |
| `code/donnees.py` | chargement des vecteurs et des cibles (familles, V/A), split, retrait des doublons audio val/test |
| `code/modele.py` | le modèle : projecteurs, décodeurs, branche `c` |
| `code/entrainer.py` | entraînement (modèle final par défaut ; ablations : `--lam`, `--sans_va`, `--sans_molecules`, `--dropout_mol`, `--patience`, `--graine`) |
| `code/evaluer.py` | évaluations : audio ↔ texte, molécule ↔ texte, V/A, goût, Diatonic, Seeing Scent, pubs, Mesz |
| `code/exporter.py` | fichiers de la démo (`demo/`) |
| `code/demo.py` | démo : audio, texte, SMILES ou id → `c`, voisins (odeurs et musiques), musique générée en option |
| `modele.pt`, `config.json` | poids et configuration du modèle final |
| `demo/` | vecteurs des odeurs et des musiques, hubs, calibration de `c`, 2 audios d'exemple |

## Commandes, dans l'ordre

Les étapes 1 à 4 tournent sur **deepeirb** : données dans `/data1/mcolin006/odeur-musique/`, env conda `odeur`
(copier `final/` dans ce dossier). Depuis `final/code/` :

```bash
export HF_HOME=/data1/mcolin006/odeur-musique/hf_cache
PY="nice -n 19 /data1/mcolin006/conda/bin/conda run --no-capture-output -n odeur python -u"

# 1. vecteurs gelés -> features/
$PY features.py texte
$PY features.py molecule
$PY features.py audio
$PY features.py eval
$PY features.py dossier ../../data/pubs_parfums/audio ../../data/pubs_parfums/clap   # chansons des pubs
$PY features.py dossier ../../data/mesz/audio ../../data/mesz/clap                   # improvisations de Mesz
# 2. entraînement -> resultats/modele/<nom>/ (modele.pt, config.json, pertes.csv)
$PY entrainer.py --sortie ../../resultats/modele/drop03_p10
$PY entrainer.py --lam 0 --sortie ../../resultats/modele/lam0          # exemple d'ablation
# 3. évaluation -> resultats/modele/drop03_p10/resultats.json
$PY evaluer.py --modele ../../resultats/modele/drop03_p10
# 4. fichiers de la démo -> resultats/demo/ (à copier dans final/demo/, avec modele.pt et config.json dans final/)
$PY exporter.py --modele ../../resultats/modele/drop03_p10 --sortie ../../resultats/demo
```

Les audios des pubs (téléchargés depuis YouTube) et des improvisations de Mesz (MIDI rendus en piano) sont préparés
par le code de développement (`../code/pubs/audio.py`, `../code/mesz/rendu.py`). Mesz : données à usage académique,
qui restent sur deepeirb.

### 5. Démo

Elle tourne sur deepeirb ou **sur le PC** avec conda (torch, transformers, numpy, scipy, ffmpeg ; CPU suffisant).
RDKit est nécessaire seulement pour `--smiles`. Depuis `final/code/` :

```bash
conda run -n dev python demo.py --audio ../demo/exemples/DEAM-10.mp3
conda run -n dev python demo.py --texte "rose et vanille, doux"
conda run -n dev python demo.py --smiles "O=Cc1ccc(O)c(OC)c1"        # env avec RDKit
conda run -n dev python demo.py --id MATIERE-vanilla
conda run -n dev python demo.py --texte "agrumes frais, menthe" --generer   # MusicGen -> demo/generations/
conda run -n dev python demo.py --audio ../demo/exemples/DEAM-10.mp3 --regle_musique
```

Avec `--generer`, la règle frais → aigu, chaud → grave est appliquée par défaut au prompt (`--sans_regle_hauteur`
pour l'enlever). `--regle_musique` reclasse les odeurs voisines d'un audio par la règle inverse.
`--prompt propre` (défaut provisoire) construit le prompt depuis `c` seulement (V/A, familles marquées) ; `--prompt voisins`
reprend les tags des musiques voisines. `--prompt_seul` affiche le prompt sans générer ; `--graine` fixe le tirage.
Les modèles pré-entraînés (CLAP, bge, MusicGen) sont téléchargés depuis Hugging Face au premier lancement.
