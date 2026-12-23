"""Diagnostic des « nan » : charge un lot et dit où ça casse. Sur deepeirb, depuis code/v2/ :
  nice -n 19 /data1/mcolin006/conda/bin/conda run --no-capture-output -n odeur python -u diag.py
Chaque section est indépendante : si l'une plante, les suivantes tournent quand même.
"""
import argparse
import traceback
import torch
import numpy as np

import donnees
import modele
import features

p = argparse.ArgumentParser()
p.add_argument("--sections", default="tout", help="clés séparées par des virgules : lot, bge, gnn, clap, modele, pertes, pas")
p.add_argument("--gpu_musicgen", type=int, default=-1, help="carte de MusicGen, comme entrainer.py (-1 = la même)")
p.add_argument("--pas", type=int, default=5, help="nombre de pas d'optimisation à faire")
p.add_argument("--anomalie", type=int, default=-1,
               help="à partir de ce pas, detect_anomaly : dit quelle opération du passage avant a produit le nan")
p.add_argument("--terme", type=int, default=-1,
               help="à partir de ce pas, backward perte par perte : dit quelle perte porte le gradient non fini")
args = p.parse_args()
choisies = args.sections.split(",")

torch.manual_seed(0)
np.random.seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
dev_mg = f"cuda:{args.gpu_musicgen}" if args.gpu_musicgen >= 0 and torch.cuda.is_available() else dev


def section(cle, titre, f):
    if args.sections != "tout" and cle not in choisies:
        return
    print(f"\n=== {titre}")
    try:
        f()
    except Exception:
        print("  PLANTE :")
        traceback.print_exc()
    if dev != "cpu":
        torch.cuda.empty_cache()  # les sections se suivent : on rend la mémoire du modèle précédent


def verif(nom, t):
    t = t.detach().float()
    mauvais = (~torch.isfinite(t)).any(-1)
    print(f"  {nom:22s} {tuple(t.shape)}  lignes non finies : {mauvais.sum().item()}/{len(t)}"
          + (f"  -> {torch.nonzero(mauvais).flatten().tolist()}" if mauvais.any() else "  ok"))


def par_branche(noms):
    """Compte les paramètres par branche plutôt que d'en lister les premiers : named_parameters est trié, donc
    les cinq premiers tombent toujours dans bge et ne disent rien de l'origine du nan."""
    gros = ("clap.", "bge.", "dec_texte.", "dec_musique.", "dec_molecule.", "musicgen.")
    c = {}
    for n in noms:
        b = ".".join(n.split(".")[:2]) if n.startswith(gros) else n.split(".")[0]
        c[b] = c.get(b, 0) + 1
    return " ".join(f"{k}={v}" for k, v in sorted(c.items(), key=lambda x: -x[1]))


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


section("lot", "tailles et entrées du lot", tailles)
section("bge", "bge seul", bge_seul)
section("gnn", "réseau de graphe seul", gnn_seul)
section("clap", "CLAP seul", clap_seul)
section("modele", "modèle entier", modele_entier)

section("pertes", "pertes, lot entier en mode train sous bfloat16", pertes_une_a_une)


def pas_optimisation():
    """Le cœur du diagnostic : quelques vrais pas (avant, arrière, optimiseur) sur de vrais lots successifs,
    avec les pertes affichées pas par pas (le journal d'entrainer.py ne montre que des moyennes glissantes, où
    un seul nan contamine les 50 pas suivants) et les paramètres dont le gradient ou la valeur devient non fini."""
    import torch.nn.functional as F
    cfg = {"vocab_smiles": vocab, "n_c": 23, "couches": 4, "k_prefixe": 8, "L_musique": 8, "lm": "distilgpt2"}
    mod = modele.construire(cfg, device=dev, device_musicgen=dev_mg)
    mod.train()
    mg = mod.dec_musique.musicgen
    noms_enc = ("clap.", "bge.", "dec_texte.lm.")
    nommes = [(n, p) for n, p in mod.named_parameters() if p.requires_grad]
    nommes += [("musicgen." + n, p) for n, p in mg.named_parameters() if p.requires_grad]
    groupes = [{"params": [p for n, p in nommes if n.startswith(noms_enc)], "lr": 2e-5},
               {"params": [p for n, p in nommes if not n.startswith(noms_enc) and not n.startswith("musicgen.")],
                "lr": 1e-4},
               {"params": [p for n, p in nommes if n.startswith("musicgen.")], "lr": 2e-5}]
    opt = torch.optim.AdamW(groupes, lr=1e-4, weight_decay=0.01)
    params = [p for _, p in nommes]

    # mêmes lots que l'entraînement réel (graine 0, époque 1) : si le nan dépend des données, il faut le
    # même tirage pour retomber sur le lot fautif
    gros = donnees.Lots(D, "train", vocab, n_mus=24, n_mol=8, n_parf=16, n_mush=8, graine=0, epoque=1)

    def pertes(b, poids_croise):
        L = {}
        z_a = mod.encoder("audio", sur(b["mus"]))
        z_tm = mod.encoder("texte", sur(b["mus_txt"]))
        z_m = mod.encoder("mol", sur(b["mol"]))
        z_tl = mod.encoder("texte", sur(b["mol_txt"]))
        z_p = mod.encoder("texte", sur(b["parf_txt"]))
        for n, z in [("z_a", z_a), ("z_tm", z_tm), ("z_m", z_m), ("z_tl", z_tl), ("z_p", z_p)]:
            if not torch.isfinite(z).all():
                print(f"      {n} NON FINI en sortie d'encodeur")
        codes = modele.codes_encodec(mg, modele.vers(b["mus"]["y32"], dev_mg))[:, :500]
        L["nce_mus"] = modele.infonce(z_a, z_tm, mod.log_inv_temp)
        L["nce_mol"] = modele.infonce(z_m, z_tl, mod.log_inv_temp)
        L["rec_mus"] = modele.vers(mod.dec_musique.perte_musicgen(modele.vers(z_a, dev_mg), codes), dev)
        L["rec_txt"] = (mod.dec_texte.perte_texte(z_tm, b["mus_txt"]["fiches"])
                        + mod.dec_texte.perte_texte(z_tl, b["mol_txt"]["fiches"])
                        + mod.dec_texte.perte_texte(z_p, b["parf_txt"]["fiches"])) / 3
        L["rec_mol"] = mod.dec_molecule.perte_smiles(z_m, b["mol"]["smiles"])
        L["croise"] = (modele.vers(mod.dec_musique.perte_musicgen(modele.vers(z_tm, dev_mg), codes), dev)
                       + mod.dec_texte.perte_texte(z_a, b["mus_txt"]["fiches"])
                       + mod.dec_molecule.perte_smiles(z_tl, b["mol"]["smiles"])
                       + mod.dec_texte.perte_texte(z_m, b["mol_txt"]["fiches"])) / 4
        L["fam"] = F.binary_cross_entropy_with_logits(mod.c(z_p)[:, :21],
                                                      torch.from_numpy(b["parf_fam"]).to(dev))
        z = torch.cat([z_a, z_tm, z_m, z_tl, z_p])
        va, w = [], []
        for nom, k in [("mus", 2), ("mol", 2), ("parf", 1)]:
            a, bb = donnees.poids_va(b[f"{nom}_va"], b[f"{nom}_vah"])
            va.append(torch.from_numpy(a).to(dev).repeat(k, 1))
            w.append(torch.from_numpy(bb).to(dev).repeat(k, 1))
        va, w = torch.cat(va), torch.cat(w)
        c = mod.c(z)
        L["va"] = (w * (torch.sigmoid(c[:, 21:]) - va) ** 2).sum() / w.sum().clamp(min=1)
        L["ae"] = ((z - mod.z_prime(c)) ** 2).sum(-1).mean()
        L["total"] = (L["nce_mus"] + L["nce_mol"] + L["fam"] + L["va"] + L["ae"]
                      + L["rec_mus"] + L["rec_txt"] + L["rec_mol"] + poids_croise * L["croise"])
        return L

    for pas in range(args.pas):
        b = gros[pas]
        poids_croise = min(1.0, pas / 2000)
        print(f"\n  --- pas {pas} (poids croisé {poids_croise})")
        anomalie = 0 <= args.anomalie <= pas
        terme = 0 <= args.terme <= pas
        with torch.autograd.set_detect_anomaly(anomalie):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev != "cpu")):
                L = pertes(b, poids_croise)
            print("    " + "  ".join(f"{k}={float(v):.3f}" for k, v in L.items()))
            mauvaises = [k for k, v in L.items() if not np.isfinite(float(v))]
            if mauvaises:
                print(f"    PERTES NON FINIES : {mauvaises}")
            if terme:  # une perte à la fois : celle qui salit les gradients se désigne toute seule
                for k in [k for k in L if k != "total"]:
                    opt.zero_grad(set_to_none=True)
                    L[k].backward(retain_graph=True)
                    sales = [n for n, p in nommes if p.grad is not None and not torch.isfinite(p.grad).all()]
                    print(f"      {k:9s} -> {len(sales)} gradients non finis"
                          + (f"  [{par_branche(sales)}]" if sales else ""))
            opt.zero_grad(set_to_none=True)
            L["total"].backward()
        sans = [n for n, p in nommes if p.grad is None]
        nonfini = [n for n, p in nommes if p.grad is not None and not torch.isfinite(p.grad).all()]
        norme = torch.tensor(modele.ecreter(params, 1.0))
        print(f"    log_inv_temp={float(mod.log_inv_temp):.3f}  norme du gradient={float(norme):.4g}")
        print(f"    sans gradient : {len(sans)}/{len(nommes)}" + (f"  ex. {sans[:3]}" if sans else ""))
        print(f"    gradient non fini : {len(nonfini)}" + (f"  [{par_branche(nonfini)}]" if nonfini else "  aucun"))
        opt.step()
        casse = [n for n, p in nommes if not torch.isfinite(p).all()]
        print(f"    poids non finis après le pas : {len(casse)}" + (f"  [{par_branche(casse)}]" if casse else "  aucun"))
        if mauvaises or nonfini or casse:
            print("    -> première casse détectée ici, on s'arrête")
            break


section("pas", "vrais pas d'optimisation", pas_optimisation)
