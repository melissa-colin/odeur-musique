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


def pertes_une_a_une():
    """Rejoue pertes() d'entrainer.py dans les conditions de l'entraînement : lot entier, mode train,
    autocast bfloat16. Affiche la finitude de chaque z, de chaque cible et de chaque perte."""
    import torch.nn.functional as F
    gros = donnees.Lots(D, "train", vocab, n_mus=24, n_mol=8, n_parf=16, n_mush=8)[0]
    cfg = {"vocab_smiles": vocab, "n_c": 23, "couches": 4, "k_prefixe": 8, "L_musique": 8, "lm": "distilgpt2"}
    mod = modele.construire(cfg, device=dev, device_musicgen=dev)
    mod.train()
    mg = mod.dec_musique.musicgen

    print("  cibles du lot :")
    for nom in ["parf_fam", "mus_va", "mol_va", "parf_va"]:
        a = np.asarray(gros[nom], np.float32)
        print(f"    {nom:9s} {a.shape} nan={int(np.isnan(a).sum())} min={np.nanmin(a):.3f} max={np.nanmax(a):.3f}")

    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev != "cpu")):
        z = {}
        for nom, m, k in [("z_a", "audio", "mus"), ("z_tm", "texte", "mus_txt"), ("z_m", "mol", "mol"),
                          ("z_tl", "texte", "mol_txt"), ("z_p", "texte", "parf_txt")]:
            z[nom] = mod.encoder(m, sur(gros[k]))
            verif(nom, z[nom])

        codes = modele.codes_encodec(mg, gros["mus"]["y32"].to(dev))[:, :500]
        print(f"    codes EnCodec {tuple(codes.shape)} min={int(codes.min())} max={int(codes.max())}")

        L = {}
        L["nce_mus"] = modele.infonce(z["z_a"], z["z_tm"], mod.log_inv_temp)
        L["nce_mol"] = modele.infonce(z["z_m"], z["z_tl"], mod.log_inv_temp)
        L["rec_mus"] = mod.dec_musique.perte_musicgen(z["z_a"], codes)
        for nom, zz, k in [("txt_mus", "z_tm", "mus_txt"), ("txt_mol", "z_tl", "mol_txt"),
                           ("txt_parf", "z_p", "parf_txt")]:
            L[f"rec_{nom}"] = mod.dec_texte.perte_texte(z[zz], gros[k]["fiches"])
        L["rec_mol"] = mod.dec_molecule.perte_smiles(z["z_m"], gros["mol"]["smiles"])
        L["croise_mus"] = mod.dec_musique.perte_musicgen(z["z_tm"], codes)
        L["croise_mol"] = mod.dec_molecule.perte_smiles(z["z_tl"], gros["mol"]["smiles"])
        L["fam"] = F.binary_cross_entropy_with_logits(
            mod.c(z["z_p"])[:, :21], torch.from_numpy(gros["parf_fam"]).to(dev))

        zc = torch.cat([z["z_a"], z["z_tm"], z["z_m"], z["z_tl"], z["z_p"]])
        va, w = [], []
        for nom, liste in [("mus", 2), ("mol", 2), ("parf", 1)]:
            a, b2 = donnees.poids_va(gros[f"{nom}_va"], gros[f"{nom}_vah"])
            va.append(torch.from_numpy(a).to(dev).repeat(liste, 1))
            w.append(torch.from_numpy(b2).to(dev).repeat(liste, 1))
        va, w = torch.cat(va), torch.cat(w)
        print(f"    va {tuple(va.shape)} finie={bool(torch.isfinite(va).all())} ; "
              f"w somme={float(w.sum()):.1f} finie={bool(torch.isfinite(w).all())} ; zc {tuple(zc.shape)}")
        c = mod.c(zc)
        verif("c(zc)", c)
        L["va"] = (w * (torch.sigmoid(c[:, 21:]) - va) ** 2).sum() / w.sum().clamp(min=1)
        L["ae"] = ((zc - mod.z_prime(c)) ** 2).sum(-1).mean()

    print("  pertes :")
    for k, v in L.items():
        f = float(v)
        print(f"    {k:12s} {f:.4f}" + ("" if np.isfinite(f) else "   <-- NON FINIE"))


section("tailles et entrées du lot", tailles)
section("bge seul", bge_seul)
section("réseau de graphe seul", gnn_seul)
section("CLAP seul", clap_seul)
section("modèle entier", modele_entier)

section("pertes, lot entier en mode train sous bfloat16", pertes_une_a_une)
