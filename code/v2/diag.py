"""Diagnostic des « nan » : charge un lot et dit où ça casse. Sur deepeirb, depuis code/v2/ :
  nice -n 19 /data1/mcolin006/conda/bin/conda run --no-capture-output -n odeur python -u diag.py
Chaque section est indépendante : si l'une plante, les suivantes tournent quand même.
"""
import traceback
import torch
import numpy as np

import donnees
import modele
import features

dev = "cuda" if torch.cuda.is_available() else "cpu"


def section(titre, f):
    print(f"\n=== {titre}")
    try:
        f()
    except Exception:
        print("  PLANTE :")
        traceback.print_exc()


def verif(nom, t):
    t = t.detach().float()
    mauvais = (~torch.isfinite(t)).any(-1)
    print(f"  {nom:22s} {tuple(t.shape)}  lignes non finies : {mauvais.sum().item()}/{len(t)}"
          + (f"  -> {torch.nonzero(mauvais).flatten().tolist()}" if mauvais.any() else "  ok"))


D = donnees.tables()
vocab = donnees.vocabulaire_smiles(D)
lots = donnees.Lots(D, "train", vocab, n_mus=4, n_mol=4, n_parf=4, n_mush=2)
b = lots[0]
sur = lambda e: {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in e.items()}


def tailles():
    for k in ["mus", "mus_txt", "mol", "mol_txt", "parf_txt"]:
        e = b[k]
        n = len(e["ids"]) if "ids" in e else (len(e["mels"]) if "mels" in e else e.get("n"))
        print(f"  {k:9s} n={n}")
    print(f"  parf_fam {np.shape(b['parf_fam'])}")
    for k in ["mus_txt", "mol_txt", "parf_txt"]:
        print(f"  {k:9s} ids={tuple(b[k]['ids'].shape)} masque_somme={b[k]['masque'].sum(1).tolist()} "
              f"fiches={[len(j) for j in b[k]['fiches']]}")
    m = b["mol"]
    print(f"  mol  atomes={tuple(m['atomes'].shape)} aretes={tuple(m['aretes'].shape)} "
          f"lot={m['lot'].tolist()} n={m['n']} smiles={[len(s) for s in m['smiles']]}")
    # une molécule sans atome ou un texte sans jeton réel casse tout en aval
    vide = [k for k in range(m["n"]) if (m["lot"] == k).sum() == 0]
    print(f"  molécules sans atome : {vide or 'aucune'}")
    for k in ["mus_txt", "mol_txt", "parf_txt"]:
        z = (b[k]["masque"].sum(1) == 0).nonzero().flatten().tolist()
        print(f"  {k:9s} textes à masque vide : {z or 'aucun'}")


def bge_seul():
    from transformers import AutoModel
    enc = AutoModel.from_pretrained(features.BGE).to(dev).eval()
    for k in ["mus_txt", "mol_txt", "parf_txt"]:
        e = sur(b[k])
        with torch.no_grad():
            verif(f"bge/{k} fp32", enc(input_ids=e["ids"], attention_mask=e["masque"]).last_hidden_state[:, 0])
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev != "cpu")):
            verif(f"bge/{k} bf16", enc(input_ids=e["ids"], attention_mask=e["masque"]).last_hidden_state[:, 0])
    del enc


def gnn_seul():
    g = modele.ReseauMolecule().to(dev).eval()
    e = sur(b["mol"])
    with torch.no_grad():
        verif("gnn fp32", g(e["atomes"], e["liaisons"], e["aretes"], e["lot"], e["n"]))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev != "cpu")):
        verif("gnn bf16", g(e["atomes"], e["liaisons"], e["aretes"], e["lot"], e["n"]))


def clap_seul():
    from transformers import ClapModel
    c = ClapModel.from_pretrained(features.CLAP).to(dev).eval()
    e = sur(b["mus"])
    with torch.no_grad():
        x = c.get_audio_features(input_features=e["mels"], is_longer=e["longer"])
        verif("clap fp32", x if torch.is_tensor(x) else x.pooler_output)
    del c


def modele_entier():
    cfg = {"vocab_smiles": vocab, "n_c": 23, "couches": 4, "k_prefixe": 8, "L_musique": 8, "lm": "distilgpt2"}
    mod = modele.construire(cfg, device=dev, device_musicgen=dev).eval()
    for m, k in [("audio", "mus"), ("texte", "mus_txt"), ("texte", "mol_txt"),
                 ("texte", "parf_txt"), ("mol", "mol")]:
        e = sur(b[k])
        with torch.no_grad():
            verif(f"brut {m}/{k}", mod.brut(m, e))
            verif(f"  z  {m}/{k}", mod.encoder(m, e))
    mauvais = [n for n, p in mod.named_parameters() if not torch.isfinite(p).all()]
    print(f"  poids non finis : {mauvais or 'aucun'}")


section("tailles et entrées du lot", tailles)
section("bge seul", bge_seul)
section("réseau de graphe seul", gnn_seul)
section("CLAP seul", clap_seul)
section("modèle entier", modele_entier)
