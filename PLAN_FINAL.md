# Plan de fin de projet (18 → 21 décembre 2026)

Contrainte : plus d'accès à **aucune machine de l'école par SSH** (ni `enseirb`, ni `deepeirb`) **lundi 21 décembre à 14 h**.
Après, tout doit fonctionner sur le PC seul (code, démo, documents), sans aucune dépendance à ces machines. Tout ce qui est nécessaire (code, poids,
résultats, petits fichiers pour la démo) doit être rapatrié sur le PC avant lundi 12 h. Le dataset brut reste
sur deepeirb.

Règles pour tout le travail :
- code **minimaliste, style étudiant** : simple, lisible, pas de sur-ingénierie, pas d'abstraction inutile ;
- Python **uniquement via conda** (`conda run -n <env> …`) : env `odeur` sur deepeirb
  (`/data1/mcolin006/conda`), env `dev` en local. Pas de venv/uv/pip hors conda ;
- GPU de deepeirb **partagés** : une seule carte, mémoire raisonnable (< 15 Go), `nice -n 19` pour le CPU ;
- **ne rien supprimer** dans `data/` ni `unifie/` ;
- chaque étape est notée dans `projet/JOURNAL_TRAVAIL.md` : **quoi, pourquoi, comment, résultat** (servira au PDF).

## Le modèle (plan de Melissa, slides partie 6)

```
audio  -> CLAP (gelé) ------> projecteur A ┐
texte  -> bge-base (gelé) --> projecteur T ├-> z (512) -> décodeurs A / T / M (reconstruisent les vecteurs d'entrée)
molécule -> empreinte Morgan -> projecteur M ┘      |
                                                     └-> AE interprétable : z -> c (21 familles + V + A) -> z'
```
Pertes : contrastive (InfoNCE) sur les vraies paires (audio↔texte de la musique, molécule↔texte de la molécule),
reconstruction propre, reconstruction croisée sur les paires, supervision de c (familles Parfumo pour les parfums,
V/A humaines ou lexique), λ·‖z − z'‖.

## Étapes
1. **Vecteurs gelés** (`code/features/`) → `/data1/mcolin006/odeur-musique/features/`
   - `audio_clap.npy` (+ `_ids.txt`) : CLAP `laion/larger_clap_general` (prévu : `larger_clap_music`, cassé sur HF, cf. journal), 1 extrait de 10 s par élément musique
     (JMC : dans la tranche de la 1re légende ; sinon le milieu) ;
   - `eval_audio_clap.npy` (+ ids) : éléments d'éval, moyenne de plusieurs extraits de 10 s ;
   - `texte_bge.npy` (+ ids) : `BAAI/bge-base-en-v1.5` normalisé sur `unifie/texte/<ID>.txt` (musique et odeurs) ;
   - `molecule_morgan.npy` (+ ids) : empreinte de Morgan (RDKit, rayon 2, 2048 bits) depuis `unifie/molecule/`.
2. **Modèle + entraînement** (`code/modele/`) : chargement des vecteurs et des cibles (`unifie/index.csv`,
   `valence_arousal/`, `familles/`), split de `index.csv`, entraînement, sauvegarde des poids (petits MLP).
3. **Évaluation** : retrouver le texte depuis l'audio (test), V/A prédites vs humaines, Diatonic (familles votées),
   Seeing Scent (textes libres), goût (Taste & Affect, Sonic Seasoning), + ablations (λ, V/A, molécules).
4. **Rapatriement** en local : `projet/code/`, `projet/modele_final/` (poids + config), `projet/resultats/`,
   `projet/demo/` (vecteurs des odeurs pour la recherche de voisins), et un script de démo
   « fichier audio → odeurs » qui tourne sur le PC.
5. **Document PDF** `projet/rapport/journal_travail.pdf` qui retrace tout (quoi / pourquoi / comment / résultats).
