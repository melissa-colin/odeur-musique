"""Tableau comparatif (markdown) des variantes évaluées : python comparer.py base wd05 drop05 ..."""
import sys
import json
import donnees

R = f"{donnees.RACINE}/resultats/modele"
print("| variante | époque | rappel@10 val | rappel@1 / @10 test | ρ V / A audio | mol→texte @1 / @10 (hasard @10) "
      "| NCE mol train / val | texte→mol AUC | mol→texte cos centré | audio→texte cos centré | voisins V/A audio→parfums |")
print("|---" * 11 + "|")
for v in sys.argv[1:]:
    r = json.load(open(f"{R}/{v}/resultats.json"))
    cfg = json.load(open(f"{R}/{v}/config.json"))
    a, g = r["a_retrouver_texte"], r.get("g_modalites", {})
    va = r.get("b_va", {}).get("tout", {})
    mt = g.get("mol_texte", {})
    rec = g.get("reconstruction", {})
    vv = g.get("voisins_va", {}).get("audio->parfums", {})
    f = lambda x, n=3: "—" if x is None else f"{x:.{n}f}"
    print(f"| {v} | {cfg['meilleure_epoque']} | {cfg['meilleure_rappel10_val']:.3f} | {a['rappel@1']:.3f} / {a['rappel@10']:.3f} "
          f"| {va.get('rho_V_audio', '—')} / {va.get('rho_A_audio', '—')} "
          f"| {f(mt.get('rappel@1'))} / {f(mt.get('rappel@10'))} ({f(mt.get('hasard_rappel@10'))}) "
          f"| {f(g.get('nce_mol_train'), 2)} / {f(g.get('nce_mol_val'), 2)} "
          f"| {f(rec.get('texte->mol (AUC / F1 bits)', [None])[0])} | {f(rec.get('mol->texte (cos)', [None, None])[1])} "
          f"| {f(rec.get('audio->texte (cos)', [None, None])[1])} | {vv.get('V', '—')} / {vv.get('A', '—')} |")

# lien odeur <-> musique et jeux humains (Diatonic, Seeing Scent, goût : jamais utilisés pour régler)
print("\n| variante | po rappel@10 val | cos top-5 odeur→musique (tout / parfum) | ρ V/A parfum→musiques | ρ V/A audio→parfums "
      "| Diatonic top-1 / r centré | Seeing Scent top-1 / p / par texte | goût top-1 TA / SS / CC |")
print("|---" * 8 + "|")
for v in sys.argv[1:]:
    r = json.load(open(f"{R}/{v}/resultats.json"))
    cfg = json.load(open(f"{R}/{v}/config.json"))
    h = r.get("h_odeur_musique", {})
    c = h.get("cos_top5", {})
    hp = h.get("rho_va_parfum_vers_musique", {})
    vv = r.get("g_modalites", {}).get("voisins_va", {}).get("audio->parfums", {})
    dc = r["c_diatonic"]["c (branche interprétable)"]
    ss = r["d_seeing_scent"]
    g = r["e_gout"]
    print(f"| {v} | {cfg.get('meilleure_po_rappel10_val', '—')} | {c.get('tout', '—')} / {c.get('parfum', '—')} "
          f"| {hp.get('V', '—')} / {hp.get('A', '—')} | {vv.get('V', '—')} / {vv.get('A', '—')} "
          f"| {dc['top1']}/7 / {dc.get('r_centre', '—')} | {ss['top1_lignes_centre']}/7 / {ss['p_permutation']:.3f} / {ss['par_texte_bon_mode']:.3f} "
          f"| {' / '.join(str(g.get(d, {}).get('top1', '—')) for d in ['taste_affect', 'sonic_seasoning', 'crosscultural_taste'])} |")
