"""Étape 10, tâche 3 (partie GPU) : génère des extraits MusicGen avec et sans règle de hauteur.

Pour chaque requête odeur (20 arômes Mesz « sensory: <nom anglais> » + requêtes hors Mesz), on exécute requete.py
tel quel (runpy, sans --generer) pour obtenir ses voisins musique, c et le prompt de base ; puis 3 variantes :
  sans   : prompt de la démo sans règle (= --sans_regle_hauteur)
  regle  : + mots_hauteur(score) de requete.py (« high-pitched, bright, light, airy » / « low-pitched, deep, warm, dark »)
  forte  : formulation plus forte (registre + instruments), pour le cas où « regle » n'aurait pas d'effet
3 extraits de 8 s par variante (une graine fixe par requête, la même pour les 3 variantes ; lot de 3).
Le panel Mesz n'est PAS lu ici (il sert seulement à l'évaluation, dans analyse.py).

Sur deepeirb, depuis code/generation/ : conda run -n odeur python -u generer.py
  -> resultats/generation_hauteur/wav/*.wav, requetes.json
"""
import os
import io
import sys
import json
import runpy
import contextlib
import numpy as np
import torch

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{ICI}/../modele")
B = os.path.abspath(f"{ICI}/../..")
SORTIE = f"{B}/resultats/generation_hauteur"
os.makedirs(f"{SORTIE}/wav", exist_ok=True)
DUREE, N = 8, 3
MUSICGEN = "facebook/musicgen-small"
# « regle » : 1re formulation (celle de requete.py au 1er passage ; requete.py utilise maintenant FORTE)
SIMPLE = {"frais": "high-pitched, bright, light, airy", "chaud": "low-pitched, deep, warm, dark"}
# « registre » : intermédiaire, mots de registre sans instruments (ajouté après le 1er passage)
REGISTRE = {"frais": "very high register, high-pitched, bright, airy", "chaud": "bass register, low-pitched, deep, dark"}
FORTE = {"frais": "very high register, flute, celesta, glockenspiel, high-pitched, bright, airy",
         "chaud": "bass register, cello, double bass, low-pitched, deep, dark"}

# 20 arômes Mesz (noms anglais de 08_mesz.md, même ordre que mesz/tester.py)
MESZ = ["orange blossom", "cinnamon", "cedar", "vanilla", "rosemary", "benzoin", "sandalwood",
        "Williams Ice Blue aftershave", "mint", "lemon", "jasmine", "lavender", "neroli", "orange", "smoke",
        "green leaves", "Ralph Lauren Polo eau de toilette", "chocolate", "peach", "plum"]
# hors Mesz : classe attendue fixée a priori (pas par le score)
HORS = [("agrumes frais, menthe", "frais"), ("ocean breeze", "frais"), ("lemon zest, green grass", "frais"),
        ("sea salt, cucumber, fresh", "frais"), ("eucalyptus, cold mint, ice", "frais"),
        ("fumée, cuir, bois brûlé", "chaud"), ("oud, ambre", "chaud"), ("incense, myrrh, dark resin", "chaud"),
        ("tobacco, leather, smoke", "chaud"), ("cinnamon, honey, warm amber", "chaud"),
        ("rose et vanille, doux", "neutre")]


def via_requete(texte):
    """Exécute requete.py --texte <texte> (sans génération) et renvoie ses variables globales."""
    sys.argv = ["requete.py", "--texte", texte]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        g = runpy.run_path(f"{ICI}/../modele/requete.py")
    return g, buf.getvalue()


def main():
    requetes = [{"id": f"mesz_{i:02d}", "texte": f"sensory: {n}", "groupe": "mesz", "attendu": None}
                for i, n in enumerate(MESZ)]
    requetes += [{"id": f"hors_{i:02d}", "texte": t, "groupe": "hors", "attendu": a} for i, (t, a) in enumerate(HORS)]
    logs = []
    for r in requetes:
        g, sortie = via_requete(r["texte"])
        logs.append(f"===== {r['texte']}\n{sortie}")
        q = np.clip(g["V"]["c"].astype(np.float32), 1e-4, 1 - 1e-4)
        s = g["score_frais"](g["logit_c"], np.log(q / (1 - q)), g["fam"])
        base = g["faire_prompt"](g["legendes"], g["c"][21], g["c"][22])
        m1, m2, m3 = g["mots_hauteur"](s, SIMPLE), g["mots_hauteur"](s, FORTE), g["mots_hauteur"](s, REGISTRE)
        r.update({"score": round(s, 3), "prompts": {"sans": base, "regle": f"{base}, {m1}" if m1 else base,
                                                     "forte": f"{base}, {m2}" if m2 else base,
                                                     "registre": f"{base}, {m3}" if m3 else base}})
        print(r["id"], r["texte"], f"{s:+.2f}", "|", r["prompts"]["regle"], flush=True)
    open(f"{SORTIE}/requetes.log", "w").write("\n".join(logs))
    json.dump(requetes, open(f"{SORTIE}/requetes.json", "w"), indent=1, ensure_ascii=False)

    from transformers import AutoProcessor, MusicgenForConditionalGeneration
    import scipy.io.wavfile
    device = "cuda" if torch.cuda.is_available() else "cpu"  # CUDA_VISIBLE_DEVICES fixé par requete.py (1 carte)
    proc = AutoProcessor.from_pretrained(MUSICGEN)
    mg = MusicgenForConditionalGeneration.from_pretrained(
        MUSICGEN, dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
    sr = mg.config.audio_encoder.sampling_rate
    for k, r in enumerate(requetes):
        for var, prompt in r["prompts"].items():
            if os.path.exists(f"{SORTIE}/wav/{r['id']}_{var}_{N - 1}.wav"):  # déjà généré (passage précédent)
                continue
            torch.manual_seed(1000 + k)
            entree = proc(text=[prompt] * N, padding=True, return_tensors="pt").to(device)
            with torch.no_grad():
                audio = mg.generate(**entree, do_sample=True, guidance_scale=3,
                                    max_new_tokens=int(DUREE * mg.config.audio_encoder.frame_rate))
            for j in range(N):
                a = audio[j, 0].float().cpu().numpy()
                scipy.io.wavfile.write(f"{SORTIE}/wav/{r['id']}_{var}_{j}.wav", sr,
                                       (np.clip(a, -1, 1) * 32767).astype(np.int16))
        print("généré", r["id"], flush=True)
    print("FINI")


if __name__ == "__main__":
    main()
