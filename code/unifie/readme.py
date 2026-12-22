"""Génère unifie/README.md (format, conventions, comptes, vérification) à partir des index et de
.cache/stats.json / .cache/verif.json."""
from __future__ import annotations

import json
import time

import pandas as pd

from commun import (CACHE, DROITS, NIVEAUX_DROITS, OUT, PREFIXE_EVAL, PREFIXE_MUSIQUE, PRIORITE_EVAL,
                    PRIORITE_MUSIQUE)

NOM_ODEUR = {"PARFUM": "parfums (Parfumo, perfume-dataset, Scento, Luckyscent, doevent, perfume_occasion, fusionnés)",
             "MOL": "molécules (CID PubChem ; GoodScents, Leffingwell, 11 jeux Pyrfume, Keller…)",
             "MATIERE": "matières premières Scento", "ODEUR": "odeurs nommées (Moss 2016, Dejou 2026)"}


def tableau(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        out.append("| " + " | ".join("" if pd.isna(x) else str(x) for x in r) + " |")
    return "\n".join(out)


def go(x) -> str:
    return f"{x / 1e9:,.1f} Go".replace(",", " ")


def main():
    idx = pd.read_csv(OUT / "index.csv", keep_default_na=False, dtype=str)
    ide = pd.read_csv(OUT / "eval/index.csv", keep_default_na=False, dtype=str)
    st = json.loads((CACHE / "stats.json").read_text())
    ve = json.loads((CACHE / "verif.json").read_text()) if (CACHE / "verif.json").exists() else None
    for c in ["audio", "texte", "legendes", "molecule", "valence_arousal", "familles"]:
        idx[c] = idx[c].str.lower() == "true"
    idx["prefixe"] = idx.id.str.split("-").str[0]
    idx["duree"] = pd.to_numeric(idx.duree_s, errors="coerce")
    par_src = idx.groupby(["cote", "prefixe"]).agg(
        elements=("id", "size"), audio=("audio", "sum"), heures=("duree", lambda s: round(s.sum() / 3600, 1)),
        texte=("texte", "sum"), legendes=("legendes", "sum"), molecule=("molecule", "sum"),
        valence_arousal=("valence_arousal", "sum"), familles=("familles", "sum"),
        avec_alias=("alias", lambda s: int((s != "").sum()))).reset_index()
    # membres (toutes sources, y compris absorbés comme alias)
    memb = idx.alias.str.split("|").explode()
    memb = pd.concat([idx.id, memb[memb != ""]]).str.split("-").str[0].value_counts()
    origine = idx.groupby(["cote", "origine_va"]).size().reset_index(name="elements")
    drt = idx.groupby(["cote", "droits"]).size().reset_index(name="elements")
    spl = idx.groupby(["cote", "split"]).size().unstack(fill_value=0).reset_index()
    fus = pd.DataFrame(st["fusions"]) if st["fusions"] else pd.DataFrame(columns=["cote", "sources", "membres_absorbes"])
    ev = ide.copy()
    ev["prefixe"] = ev.id.str.split("-").str[0]
    ev_t = ev.groupby("prefixe").agg(elements=("id", "size"), audio=("audio", lambda s: int((s == "True").sum())),
                                     avec_alias=("alias", lambda s: int((s != "").sum()))).reset_index()

    L = []
    w = L.append
    w("# Dataset unifié musique ↔ odeur (projet IA musicale, ENSEIRB)\n")
    w(f"Généré par `code/unifie/build.py` le {time.strftime('%Y-%m-%d %H:%M')} à partir de `data/derived/` "
      "(music.parquet, odeurs.parquet, eval.parquet) et des fichiers bruts de `data/`. Usage interne, non publié : "
      "voir la colonne `droits` avant toute diffusion.\n")
    w("## Structure\n")
    w("```\nunifie/\n"
      "  index.csv              une ligne par élément (musique et odeurs, entraînement)\n"
      "  audio/<ID>.<ext>       audio d'origine (lien physique vers data/ ; mp3 extraits des parquet ; .wav -> .opus)\n"
      "  texte/<ID>.txt         fiche d'entrée en anglais, SANS familles NI valence/arousal\n"
      "  legendes/<ID>.jsonl    légendes horodatées (JamendoMaxCaps, tranches de 30 s) : {\"debut\",\"fin\",\"texte\"}\n"
      "  molecule/<ID>.smi      SMILES (une ligne)\n"
      "  valence_arousal/<ID>.json  {\"valence\",\"arousal\",\"origine\":\"humaine\"|\"lexique\",\"source\"}\n"
      "  familles/<ID>.json     {\"parfumo\":[accords], \"doevent\":{\"famille\",\"sous_famille\",\"libelle_roue\"}, \"scento\":{\"famille\",\"famille_secondaire\"}}\n"
      "  eval/index.csv, eval/audio/<ID>.<ext>, eval/cibles/<ID>.json   évaluation (JAMAIS mélangée au reste)\n"
      "  NETTOYAGE.md           fichiers bruts supprimables une fois le dataset validé\n"
      "  .corbeille/<date>/     audios retirés par une reconstruction (jamais supprimés automatiquement)\n"
      "  .cache/                caches de construction (manifestes audio + sha1, statistiques) : ne pas toucher\n```\n")
    w("**Règle** : même nom de fichier (`<ID>`) dans chaque dossier ; un fichier absent = la donnée n'existe pas "
      "pour cet élément (les booléens de `index.csv` le disent aussi). Tout est en UTF-8.\n")
    w("### index.csv\n")
    w("`id, cote (musique|odeur), sources (codes séparés par |), alias (IDs des doublons fusionnés, |), audio, ext_audio, "
      "texte, legendes, molecule, valence_arousal, familles (booléens), duree_s (audio), origine_va "
      "(humaine | valence_humaine = valence humaine + arousal lexique ou absent | lexique | vide), droits, split`.\n")
    w("- **split** : train/val/test 90/5/5, tirage déterministe sur sha1(ID) (`commun.split_de`) ; un élément "
      "fusionné n'a qu'un ID, ses alias restent donc ensemble. Les IDs sont stables d'un lancement à l'autre, le split aussi.\n"
      "- **droits** : statut des slides (publiable / non commercial / en partie / à vérifier / à retirer), le plus "
      "restrictif des sources de l'élément. Sources absentes de la table (PERFUME_OCCASION) : « à vérifier ».\n"
      "- `eval/index.csv` : `id, sources, alias, audio, ext_audio, cibles, duree_s, droits, sous_ensembles` ; "
      "`eval/cibles/<ID>.json` = `{<ID membre>: {dataset, subset, stimulus, …, target_*}}` (réponses humaines, "
      "une entrée par membre fusionné ; les colonnes JSON de eval.parquet sont décodées).\n")
    w("### Lire le dataset\n")
    w("```python\nimport json, pandas as pd\nU = '/data1/mcolin006/odeur-musique/unifie'\n"
      "idx = pd.read_csv(f'{U}/index.csv', keep_default_na=False)\n"
      "tr = idx[(idx.split == 'train') & (idx.cote == 'musique') & idx.audio & idx.texte]\n"
      "r = tr.iloc[0]\naudio = f\"{U}/audio/{r.id}{r.ext_audio}\"\ntexte = open(f'{U}/texte/{r.id}.txt').read()\n"
      "va = json.load(open(f'{U}/valence_arousal/{r.id}.json')) if r.valence_arousal else None\n```\n")

    w("## Préfixes d'ID\n")
    w("ID = `<PREFIXE>-<id d'origine>` en ASCII `[A-Za-z0-9_-]` (autres caractères -> `_`, collisions -> `_2`, `_3`…).\n")
    rows = [(p, "musique", s, DROITS.get(p, "à vérifier")) for s, p in PREFIXE_MUSIQUE.items()]
    rows += [(p, "odeur", NOM_ODEUR[p], "selon les sources (colonne droits)") for p in NOM_ODEUR]
    rows += [(p, "éval", s, DROITS.get(p, "à vérifier")) for s, p in PREFIXE_EVAL.items()]
    w(tableau(pd.DataFrame(rows, columns=["préfixe", "côté", "source", "droits"])) + "\n")
    w("Identifiants locaux : MTG/JMC/SONGDESC = identifiant de piste Jamendo (même nombre pour la même piste) ; "
      "MTT = clip_id ; 4Q = identifiant AllMusic ; EMID/WIKIMUTE = nom de fichier sans extension ; "
      "PARFUM = slug Parfumo si le parfum y est, sinon `<source>_<marque_nom>` (doevent_, luckyscent_, scento_, "
      "occasion_) ; MOL = CID PubChem (`neg<n>` = id Leffingwell négatif, sans CID) ; ODEUR = `moss_…` / `dejou_…`.\n")

    w("## Contenu des modalités\n")
    w("- **audio** : format d'origine, sans réencodage. Fichiers existants = **liens physiques** (`os.link`) vers "
      "`data/` (aucune place en plus). JamendoMaxCaps et EMID : octets mp3 des parquet écrits tels quels. Seuls les "
      "`.wav` (MusicCaps, MERP, quelques WikiMuTe, Sonic Seasoning / Cross-cultural) sont convertis en Opus 96 kb/s "
      "(libopus, même nombre de canaux ; Opus n'accepte que 8/12/16/24/48 kHz : un wav à 44,1 kHz est rééchantillonné "
      "à 48 kHz). Extensions mises en minuscules (`.OGG` -> `.ogg`). WikiMuTe contient 2 `.ogv` (vidéo avec piste son).\n"
      "- **texte** : côté musique = `fiche` de music.parquet dont on retire « valence x, arousal y » ; Song Describer : "
      "toutes ses légendes humaines ; JamendoMaxCaps : fiche refaite avec les règles de `code/prep` (tags Jamendo + "
      "PREMIÈRE légende de 30 s résumée à ≤ 40 mots, mots d'émotion extraits) ; côté odeurs = `fiche_entree` "
      "(sans familles ni V/A ; pas de fichier quand `fiche_vide`). Élément fusionné : parties `sensory` des membres "
      "jointes par « ; », mots d'émotion réunis.\n"
      "- **legendes** : JamendoMaxCaps uniquement (`final_caption30sec.jsonl`, légendes Qwen2-Audio GÉNÉRÉES, triées "
      "par début).\n"
      "- **valence_arousal** : humaine si annotée (`va_source=annot` côté musique ; `valence_human` côté odeurs, dont "
      "l'arousal reste lexique : `origine_arousal`), sinon lexique NRC-VAD v2.1 (moyenne des termes de la fiche, "
      "[0,1]). Élément fusionné : V/A humaine du membre le plus prioritaire, sinon lexique recalculé sur le texte fusionné.\n"
      "- **familles** : seulement les classifications présentes (accords Parfumo, famille / sous-famille / libellé de "
      "roue doevent, famille Scento (+ secondaire) ; matières : famille Scento).\n"
      "- **molecule** : SMILES des molécules (MOL).\n")

    w("## Doublons\n")
    w("Un doublon = UN élément : un seul audio, annotations fusionnées, autres IDs dans `alias`.\n\n"
      "1. **Recoupements connus** (clé commune) : 4Q ⊂ MERGE (identifiant AllMusic), MERP `deam_<n>` = DEAM `<n>`, "
      "MTG-Jamendo ∩ JamendoMaxCaps ∩ Song Describer (identifiant de piste Jamendo). Éval : CROSSCULT = SONICSEAS "
      "`tasty-musicgen` (mêmes clips), TASTEAFFECT `<n>` = SONICSEAS `annotated-corpus_Guedes2023_Taste_Affect_<n>`. "
      "Côté parfums, la fusion est déjà faite dans odeurs.parquet (cf. data/derived/README.md).\n"
      "2. **Doublons exacts d'audio** : même sha1 des octets d'origine (wav avant conversion), sur tous les fichiers "
      "(train entre eux, éval entre eux).\n"
      "3. **Éval jamais fusionnée avec le train** : un élément d'entraînement dont un audio a le sha1 d'un audio "
      "d'éval est RETIRÉ du train (liste ci-dessous).\n\n"
      "**Priorité** (le premier membre AVEC audio donne l'ID, l'audio et la V/A humaine) :\n\n"
      f"- musique : {' > '.join(PRIORITE_MUSIQUE)}\n- éval : {' > '.join(PRIORITE_EVAL)}\n\n"
      "Raisons : V/A humaine d'abord ; JMC avant SONGDESC car l'audio JMC est la piste entière, alignée avec les "
      "légendes horodatées (Song Describer = extrait de 2 min, ses légendes restent dans le texte) ; MTG en dernier "
      "pour que les IDs existants ne changent pas quand l'audio MTG-Jamendo arrivera. Un membre dont un membre "
      "plus prioritaire du même groupe connu a déjà un audio n'est pas copié du tout.\n")
    w(f"Liens créés par sha1 identique (hors recoupements connus) : {st['liens_sha1']}. "
      f"Audios non copiés car doublons connus : {st['audio_ignore_domines']}.\n")
    w("Membres absorbés comme alias, par combinaison de sources :\n")
    w(tableau(fus) + "\n")
    r = st["retires_train_car_eval"]
    w(f"Éléments retirés du train car leur audio est dans l'éval : {len(r)}" +
      ("".join(f"\n- {', '.join(x['train'])} (= {', '.join(x['eval'])})" for x in r[:50]) if r else "") + "\n")
    sa = st["sans_audio"]
    w("Membres musique ÉCARTÉS faute d'audio lisible (aucun membre du groupe n'a d'audio) : " +
      (", ".join(f"{k} {v}" for k, v in sorted(sa.items())) or "aucun") +
      ". MTG-Jamendo : l'audio n'est pas encore décompressé (voir plus bas) ; ses pistes déjà dans JamendoMaxCaps "
      "ou Song Describer sont présentes en alias.\n")

    w("## Comptes\n")
    if ve:
        w("Fichiers par dossier : " + ", ".join(f"`{k}/` {v}" for k, v in ve["comptes"].items()) + "\n")
    w("Par préfixe de l'ID (= source canonique) :\n")
    w(tableau(par_src) + "\n")
    w("Membres par source (canoniques + alias) : " + ", ".join(f"{k} {v}" for k, v in memb.items()) + "\n")
    w("Origine de la V/A :\n\n" + tableau(origine) + "\n")
    w("Droits :\n\n" + tableau(drt) + "\n")
    w("Split :\n\n" + tableau(spl) + "\n")
    w("Évaluation :\n\n" + tableau(ev_t) + "\n")

    if ve:
        p = ve["place"]
        w("## Place occupée\n")
        w(f"- audio propre à unifie/ (mp3 extraits des parquet, opus) : {go(p['octets_propres'])}\n"
          f"- audio en liens physiques ({p['n_liens']} fichiers) : {go(p['octets_partages'])} — partagés avec data/, "
          "aucune place en plus tant que l'original existe (et l'original ne libère rien tant que le lien existe)\n"
          f"- textes, JSON, index : {go(p['octets_metadonnees_sur_disque'])} sur disque\n")
        w("## Vérification (`verifie.py`)\n")
        w("- Cohérence index ↔ fichiers : " + "; ".join(
            f"{k} {v['presents']}/{v['attendus']} (manquants {v['manquants']}, en trop {v['en_trop']})"
            for k, v in ve["coherence"].items()) + "\n")
        d = ve["durees"]
        w(f"- Durées lues dans les métadonnées (mutagen) : {d['verifiees']} audios (échantillon + {d['sans_duree_dans_index']} "
          f"sans durée connue) ; {d['n_illisibles']} illisibles ; {d['n_ecarts']} écarts > max(2 s, 5 %) avec duree_s.\n")
        f = ve["fuites"]
        w(f"- Fuites dans les {f['textes']} textes d'entrée : « valence/arousal » {f['valence_arousal']} ; libellé de "
          f"famille exact de l'élément (libellé de roue / sous-famille doevent, famille Scento en plusieurs mots, liste "
          f"d'accords) {f['libelle_famille_exact']} ; marqueur « family:/accords: » {f['marqueur_famille']}. Fuite "
          f"« douce » connue (un mot de famille de l'élément apparaît dans ses notes/description, ex. « woody notes ») : "
          f"{f['fuite_douce_mot_de_famille']} textes ; mots les plus fréquents {f['mots_doux_frequents']}.\n")
        w(f"- Textes où des cibles ont été masquées à l'écriture (mot « valence/arousal » d'une description -> "
          f"« excitement »/supprimé, libellé exact de famille en plusieurs mots retiré) : {len(st.get('textes_masques', []))} "
          f"(ex. {', '.join(st.get('textes_masques', [])[:5])}). Le marqueur « accord: » restant vient de descriptions "
          "naturelles (« … accord: Amber »), pas d'un champ cible.\n")
        w("- Problèmes : " + ("; ".join(ve["problemes"]) if ve["problemes"] else "aucun") + "\n")

    w("## Relancer / ajouter MTG-Jamendo\n")
    w("Code : `code/unifie/` (copie de référence en local, `rsync -a` vers le serveur). Tout est relançable : l'audio "
      "déjà traité (manifeste `.cache/audio/<SOURCE>.parquet` : origine, taille:mtime, sha1) n'est pas refait, les "
      "textes ne sont réécrits que s'ils changent, les fichiers texte/json d'unifie/ qui ne correspondent plus à rien "
      "sont supprimés, les AUDIOS en trop sont déplacés dans `.corbeille/<date>/` (jamais supprimés ; rien n'est "
      "jamais touché dans data/).\n\n"
      "**Règle « unifie/ fait foi »** : les fichiers bruts de data/ peuvent être supprimés après extraction "
      "(NETTOYAGE.md). Un membre dont l'audio d'origine n'existe plus reste avec audio si son fichier est dans "
      "`audio/`, `eval/audio/` ou `.corbeille/` (il y est alors restauré) : sha1 et durée viennent du manifeste, "
      "sans ré-extraction ; un fichier présent mais absent du manifeste est « adopté » (sha1 calculé sur le fichier "
      "d'unifie/). L'index JamendoMaxCaps et ses légendes viennent des caches de `.cache/` quand les parquet / le "
      "jsonl ont disparu. Un audio d'origine encore en cours d'écriture (modifié il y a moins de 2 min) est ignoré "
      "jusqu'au lancement suivant. (Bug corrigé le 13/12 : avant, la reconstruction après nettoyage effaçait ces "
      "audios ; MusicCaps, MERP et Sonic Seasoning ont dû être re-téléchargés.)\n\n"
      "Quand les archives MTG-Jamendo sont décompressées dans `data/musique/mtg_jamendo/audio/<NN>/<id>.mp3` :\n\n"
      "```bash\ncd /data1/mcolin006/odeur-musique/code/unifie\n"
      "nice -n 19 ../../venv/bin/python build.py --sources mtg_jamendo\npython nettoyage.py\n```\n"
      "Seules les pistes MTG absentes de JMC/Song Describer sont liées (les autres restent des alias) ; les nouveaux "
      "doublons sha1 deviennent des alias des éléments existants (MTG est dernier en priorité, les IDs ne changent pas).\n")
    w("## Limites connues\n")
    w("- Légendes JamendoMaxCaps et MTT (LP-MusicCaps) GÉNÉRÉES automatiquement ; V/A lexique = dérivée du texte "
      "(cible peu informative, à ne pas confondre avec la V/A humaine : filtrer sur `origine_va`).\n"
      "- Fuite douce côté parfums (noms de notes contenant un mot de famille), gardée car ce sont de vraies notes.\n"
      "- JMC : `duree_s` vient des métadonnées Jamendo (sinon lue dans le mp3).\n"
      "- Détails des sources, échelles et choix : `data/derived/README.md`.\n")
    (OUT / "README.md").write_text("\n".join(L), encoding="utf-8")
    print("[readme] écrit", OUT / "README.md")


if __name__ == "__main__":
    main()
