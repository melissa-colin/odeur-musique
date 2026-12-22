# Vérification des vecteurs gelés (dimensions, NaN, ids) + 5 tests de bon sens. Sur CPU.
#   python verifie.py
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np
import pandas as pd
import torch
from transformers import ClapModel, ClapProcessor
from audio_clap import MODELE
torch.set_num_threads(8)

U = '/data1/mcolin006/odeur-musique/unifie'
F = '/data1/mcolin006/odeur-musique/features'
idx = pd.read_csv(f'{U}/index.csv', keep_default_na=False, dtype=str)
ev = pd.read_csv(f'{U}/eval/index.csv', keep_default_na=False, dtype=str)
tous = set(idx.id)


def charge(nom):
    X = np.load(f'{F}/{nom}.npy')
    ids = open(f'{F}/{nom}_ids.txt').read().split()
    return X, ids


mus = idx[(idx.cote == 'musique') & (idx.audio == 'True')]
attendus = {'audio_clap': set(mus.id), 'eval_audio_clap': set(ev[ev.audio == 'True'].id),
            'texte_bge': set(idx[idx.texte == 'True'].id), 'molecule_morgan': set(idx[idx.molecule == 'True'].id)}

ok = True  # le script sort avec le code 1 si un contrôle bloquant échoue (pas de fichier PRET)
print('== Fichiers ==')
for nom, dim, ref in [('audio_clap', 512, tous), ('eval_audio_clap', 512, set(ev.id)),
                      ('texte_bge', 768, tous), ('molecule_morgan', 2048, tous)]:
    X, ids = charge(nom)
    Xf = X.astype(np.float32)
    normes = np.linalg.norm(Xf, axis=1)
    manquants = attendus[nom] - set(ids)
    # tolérance : quelques audios illisibles (< 0,1 %)
    ok &= (X.shape[1] == dim and len(ids) == len(X) and not np.isnan(Xf).any() and len(set(ids)) == len(ids)
           and not set(ids) - ref and len(manquants) <= 0.001 * len(attendus[nom]))
    print(f'{nom}: {X.shape} {X.dtype} | dim ok {X.shape[1] == dim} | n = ids {len(ids) == len(X)} | '
          f'NaN {np.isnan(Xf).sum()} | ids uniques {len(set(ids)) == len(ids)} | '
          f'ids absents de l\'index {len(set(ids) - ref)} | attendus {len(attendus[nom])}, manquants {len(manquants)} '
          f'{sorted(manquants)[:6]} | norme min/max {normes.min():.3f}/{normes.max():.3f}')

A, ida = charge('audio_clap')
A = A.astype(np.float32)
pos = {i: k for k, i in enumerate(ida)}
model = ClapModel.from_pretrained(MODELE).eval()
proc = ClapProcessor.from_pretrained(MODELE)


def clap_texte(textes):
    inp = proc.tokenizer(textes, padding=True, truncation=True, max_length=77, return_tensors='pt')
    with torch.no_grad():
        e = model.get_text_features(**inp)
        if not torch.is_tensor(e):
            e = e.pooler_output
    return torch.nn.functional.normalize(e, dim=-1).numpy()


def texte(i):
    return open(f'{U}/texte/{i}.txt').read()


print('\n== Test 1 : « rock guitar » vs « classical piano » sur 2 extraits connus ==')
# un morceau dont la fiche parle de rock + guitare, un dont la fiche parle de classique + piano
rng = np.random.default_rng(0)
cand = mus[mus.texte == 'True'].sample(20000, random_state=0)
rock = next(i for i in cand.id if i in pos and 'rock' in texte(i).lower() and 'guitar' in texte(i).lower()
            and 'classical' not in texte(i).lower())
piano = next(i for i in cand.id if i in pos and 'classical' in texte(i).lower() and 'piano' in texte(i).lower()
             and 'rock' not in texte(i).lower())
T = clap_texte(['rock guitar', 'classical piano'])
for i in [rock, piano]:
    s = A[pos[i]] @ T.T
    print(f'{i}: sim(rock guitar) = {s[0]:.3f}, sim(classical piano) = {s[1]:.3f}  ->',
          'OK' if (s[0] > s[1]) == (i == rock) else 'RATÉ')

print('\n== Test 2 : retrouver le texte depuis l\'audio (CLAP audio ↔ CLAP texte de la fiche, 500 morceaux) ==')
ech = [i for i in cand.id if i in pos][:500]
Tt = clap_texte([texte(i)[:1000] for i in ech])
S = A[[pos[i] for i in ech]] @ Tt.T
rang = (S > np.diag(S)[:, None]).sum(1)
print(f'R@1 = {np.mean(rang < 1):.3f}, R@10 = {np.mean(rang < 10):.3f} (hasard : 0.002 / 0.020), '
      f'rang médian {np.median(rang):.0f} / 500')
ok &= np.mean(rang < 10) > 0.06  # au moins 3 fois le hasard, sinon les vecteurs audio sont suspects

print('\n== Test 3 : zéro-shot genre sur 300 morceaux dont la fiche nomme un seul genre ==')
genres = ['rock', 'classical', 'jazz', 'electronic', 'hip hop', 'pop', 'metal', 'reggae']
Tg = clap_texte([f'{g} music' for g in genres])
ok = n = 0
for i in cand.id:
    if i not in pos:
        continue
    t = texte(i).lower()
    g = [x for x in genres if x in t]
    if len(g) != 1:
        continue
    n += 1
    ok += genres[int(np.argmax(A[pos[i]] @ Tg.T))] == g[0]
    if n == 300:
        break
print(f'précision {ok / n:.3f} sur {n} (hasard ~ {1 / len(genres):.3f})')

print('\n== Test 4 : bge, le plus proche voisin reste du même côté (musique / odeur) ==')
B, idb = charge('texte_bge')
cote = dict(zip(idx.id, idx.cote))
sel = rng.choice(len(B), 2000, replace=False)
Bs = B[sel].astype(np.float32)
S = Bs @ Bs.T
np.fill_diagonal(S, -1)
c = np.array([cote[idb[k]] for k in sel])
print(f'voisin du même côté : {np.mean(c[S.argmax(1)] == c):.3f} '
      f'(proportion musique dans l\'échantillon {np.mean(c == "musique"):.2f})')
print(f'sim. moyenne même côté {S[c[:, None] == c[None]].mean():.3f}, côtés différents {S[c[:, None] != c[None]].mean():.3f}')

print('\n== Test 5 : Morgan, Tanimoto vanilline / éthylvanilline / limonène ==')
M, idm = charge('molecule_morgan')
pm = {i: k for k, i in enumerate(idm)}
print('bits allumés par molécule : moyenne', M.sum(1).mean().round(1), ', min', M.sum(1).min())


def tani(a, b):
    a, b = M[pm[a]].astype(bool), M[pm[b]].astype(bool)
    return (a & b).sum() / (a | b).sum()


van, eth, lim = 'MOL-1183', 'MOL-8467', 'MOL-22311'
if all(x in pm for x in [van, eth, lim]):
    print(f'vanilline–éthylvanilline {tani(van, eth):.3f} > vanilline–limonène {tani(van, lim):.3f} ?',
          tani(van, eth) > tani(van, lim))
else:
    print('molécules absentes :', [x for x in [van, eth, lim] if x not in pm])

print('\nBILAN :', 'tout est bon' if ok else 'ÉCHEC (voir ci-dessus)')
sys.exit(0 if ok else 1)
