#!/bin/bash
# Tests de requete.py : chaque modalité d'entrée sur des exemples connus, puis vérifications de bon sens.
# Depuis code/modele/ :
#   deepeirb : HF_HOME=/data1/mcolin006/odeur-musique/hf_cache \
#              PY="nice -n 19 /data1/mcolin006/conda/bin/conda run --no-capture-output -n odeur python -u" bash tests_demo.sh
#   PC       : bash tests_demo.sh      (PY par défaut : conda run --no-capture-output -n odeur python -u)
# Les sorties vont dans $SORTIES (défaut : sorties_tests/). Code de retour = nombre d'échecs.
cd "$(dirname "$0")"
PY=${PY:-"conda run --no-capture-output -n odeur python -u"}
SORTIES=${SORTIES:-sorties_tests}
mkdir -p "$SORTIES"
# exemples audio : projet/demo/exemples (PC) ou resultats/demo/exemples (deepeirb)
EX=../../demo/exemples
[ -d "$EX" ] || EX=../../resultats/demo/exemples
echecs=0

lance() {  # lance <nom> <arguments de requete.py...>
    nom=$1; shift
    echo "--- $nom : requete.py $*"
    if $PY requete.py "$@" > "$SORTIES/$nom.txt" 2>&1; then
        echo "    ok"
    else
        echo "    ERREUR (voir $SORTIES/$nom.txt)"; tail -5 "$SORTIES/$nom.txt"; echecs=$((echecs + 1))
    fi
}

verifie() {  # verifie <nom> <motif grep -iE> <description> : bon sens, cherché dans les voisins affichés
    # seulement les voisins (pas le titre, qui contient la requête), sans la partie --decoder
    if sed -n '/les plus proches/,/^décodeurs/p' "$SORTIES/$1.txt" | grep -iqE "$2"; then echo "    sens ok : $1 -> $3"
    else echo "    SENS DOUTEUX : $1, pas de « $3 » dans les voisins"; echecs=$((echecs + 1)); fi
}

# audio
for f in DEAM-10.mp3 MUSICCAPS--0Gj8-vB1q4.opus; do
    if [ -f "$EX/$f" ]; then lance "audio_${f%%.*}" --audio "$EX/$f" --decoder
    else echo "--- audio $f : absent de $EX (copier projet/demo/exemples), test sauté"; fi
done

# texte (anglais et français : quelques mots français sont traduits)
lance texte_rose_vanille --texte "rose et vanille, doux" --decoder
lance texte_fumee_cuir   --texte "fumée, cuir, bois brûlé" --decoder
lance texte_agrumes      --texte "agrumes frais, menthe" --decoder
verifie texte_rose_vanille "vanill|rose" "vanille / rose"
verifie texte_fumee_cuir   "smok|leather|birch|tar|burnt" "fumé / cuir"
verifie texte_agrumes      "citrus|lemon|bergamot|orange|mint|lime" "agrumes / menthe"

# SMILES
lance smiles_vanilline --smiles "O=Cc1ccc(O)c(OC)c1" --decoder
lance smiles_limonene  --smiles "CC1=CCC(CC1)C(=C)C" --decoder
lance smiles_linalol   --smiles "CC(C)=CCCC(C)(O)C=C" --decoder
verifie smiles_vanilline "vanill|gourmand|sweet|creamy|balsam" "vanille / gourmand"
verifie smiles_limonene  "citrus|lemon|orange|bergamot|fresh" "agrumes"
verifie smiles_linalol   "floral|lavender|linalo|bergamot|fresh" "floral / lavande"

# ids (une odeur et une musique)
lance id_vanille --id MATIERE-vanilla
lance id_musique --id MUSICCAPS--0Gj8-vB1q4
verifie id_vanille "vanill|gourmand|sweet" "vanille"

# génération (courte) depuis une odeur
lance generer_agrumes --texte "agrumes frais, menthe" --generer --duree 5 --nom test_agrumes

echo "=== $echecs échec(s) ; sorties dans $SORTIES/"
exit $echecs
