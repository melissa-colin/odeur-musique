# Vecteurs audio CLAP (laion/larger_clap_general), gelés.
#   python audio_clap.py eval    -> features/eval_audio_clap.npy (moyenne de <= 6 extraits de 10 s)
#   python audio_clap.py train   -> features/audio_parts/part_XXX.npy (1 extrait de 10 s), reprenable
#   python audio_clap.py concat  -> features/audio_clap.npy + audio_clap_ids.txt
# Options : --jmc N (garde un sous-ensemble aléatoire fixe de N éléments JMC), --test N (N premiers éléments)
import os, sys, json, time, math, subprocess, argparse
for v in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ[v] = '1'  # 1 fil par processus : la machine est partagée
import numpy as np
import pandas as pd
from multiprocessing import Pool

U = '/data1/mcolin006/odeur-musique/unifie'
F = '/data1/mcolin006/odeur-musique/features'
MODELE = 'laion/larger_clap_general'  # larger_clap_music est cassé sur HF (vecteurs effondrés), cf. journal
SR = 48000
DUREE = 10
TRANCHE = 20000      # éléments par fichier de audio_parts/
NB_PROC = 16         # processus de décodage (machine partagée)
LOT = 64             # taille de lot GPU
PARTS = f'{F}/audio_parts'


def decode(chemin, debut):
    """10 s d'audio à partir de `debut`, mono 48 kHz float32 (ffmpeg par pipe)."""
    cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-threads', '1', '-ss', str(debut), '-t', str(DUREE), '-i', chemin,
           '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-']
    out = subprocess.run(cmd, capture_output=True).stdout
    return np.frombuffer(out, dtype=np.float32)


def debut_extrait(r):
    """JMC : début de la tranche de la 1re légende ; sinon milieu du morceau ; durée inconnue : 0."""
    if r['id'].startswith('JMC-') and r['legendes'] == 'True':
        with open(f"{U}/legendes/{r['id']}.jsonl") as f:
            return float(json.loads(f.readline())['debut'])
    try:
        d = float(r['duree_s'])
    except ValueError:
        return 0.0
    return max(0.0, d / 2 - DUREE / 2)


# extracteur de caractéristiques (mel) chargé une fois par processus de décodage
fe = None
def init_worker():
    global fe
    os.nice(19)
    import torch
    torch.set_num_threads(1)
    from transformers import ClapFeatureExtractor
    fe = ClapFeatureExtractor.from_pretrained(MODELE)


def mel(x):
    inp = fe(x, sampling_rate=SR, return_tensors='np')
    return inp['input_features'][0], inp['is_longer'][0]


def prepare_train(r):
    try:
        x = decode(f"{U}/audio/{r['id']}{r['ext_audio']}", debut_extrait(r))
        if len(x) < SR:  # moins d'1 s : on relit depuis le début
            x = decode(f"{U}/audio/{r['id']}{r['ext_audio']}", 0)
        if len(x) < SR // 2:
            return r['id'], None
        return r['id'], mel(x)
    except Exception:
        return r['id'], None


def prepare_eval(r):
    """Jusqu'à 6 extraits de 10 s répartis sur le morceau."""
    chemin = f"{U}/eval/audio/{r['id']}{r['ext_audio']}"
    try:
        d = float(r['duree_s'])
    except ValueError:
        d = DUREE
    n = min(6, max(1, math.ceil(d / DUREE)))
    debuts = np.linspace(0, max(0.0, d - DUREE), n)
    res = []
    for deb in debuts:
        x = decode(chemin, float(deb))
        if len(x) >= SR // 2:
            res.append(mel(x))
    return r['id'], res


def choisir_gpu():
    """La carte qui a le plus de mémoire libre."""
    out = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True).stdout
    libres = [(int(l.split(',')[1]), l.split(',')[0].strip()) for l in out.strip().split('\n')]
    libre, idx = max(libres)
    print(f'GPU {idx} ({libre} Mo libres)', flush=True)
    os.environ['CUDA_VISIBLE_DEVICES'] = idx


def charge_modele():
    choisir_gpu()
    import torch
    from transformers import ClapModel
    model = ClapModel.from_pretrained(MODELE).cuda().eval().half()
    return model


def embed(model, feats):
    """feats = liste de (input_features, is_longer) -> vecteurs audio normalisés (numpy float32)."""
    import torch
    x = torch.tensor(np.stack([f[0] for f in feats])).cuda().half()
    lg = torch.tensor(np.stack([f[1] for f in feats])).cuda()
    with torch.no_grad():
        e = model.get_audio_features(input_features=x, is_longer=lg)
        if not torch.is_tensor(e):  # transformers v5 : sortie avec pooler_output
            e = e.pooler_output
    e = torch.nn.functional.normalize(e.float(), dim=-1)
    return e.cpu().numpy()


def lance_eval():
    ev = pd.read_csv(f'{U}/eval/index.csv', keep_default_na=False, dtype=str)
    ev = ev[ev.audio == 'True']
    lignes = ev.to_dict('records')
    ids, vecs = [], []
    with Pool(NB_PROC, initializer=init_worker) as pool:  # pool créé avant CUDA
        model = charge_modele()
        for i, (id_, res) in enumerate(pool.imap(prepare_eval, lignes)):
            if not res:
                print('échec', id_, flush=True)
                continue
            e = embed(model, res).mean(0)
            vecs.append(e / np.linalg.norm(e))
            ids.append(id_)
    np.save(f'{F}/eval_audio_clap.npy', np.array(vecs, dtype=np.float16))
    open(f'{F}/eval_audio_clap_ids.txt', 'w').write('\n'.join(ids) + '\n')
    print(f'éval : {len(ids)} / {len(lignes)} éléments', flush=True)


def liste_train(jmc, test):
    idx = pd.read_csv(f'{U}/index.csv', keep_default_na=False, dtype=str)
    idx = idx[(idx.cote == 'musique') & (idx.audio == 'True')]
    # ordre fixe : non-JMC d'abord (jeux complets, triés par id), puis JMC dans l'ordre des inodes
    # (= ordre d'écriture sur le disque dur : beaucoup moins de déplacements de la tête de lecture).
    # --jmc N : sous-ensemble aléatoire fixe (graine 0) de N éléments JMC, lui aussi dans l'ordre des inodes.
    est_jmc = idx.id.str.startswith('JMC-')
    autres = idx[~est_jmc].sort_values('id')
    jmc_tout = idx[est_jmc]
    if jmc:
        jmc_tout = jmc_tout.sort_values('id').sample(n=jmc, random_state=0)
    inode = {e.name: e.inode() for e in os.scandir(f'{U}/audio') if e.name.startswith('JMC-')}
    jmc_tout = jmc_tout.assign(ino=[inode[i + e] for i, e in zip(jmc_tout.id, jmc_tout.ext_audio)])
    jmc_tout = jmc_tout.sort_values('ino')
    lignes = autres.to_dict('records') + jmc_tout.to_dict('records')
    return lignes[:test] if test else lignes


def lance_train(jmc, test):
    global PARTS
    lignes = liste_train(jmc, test)
    if test:
        PARTS = f'{F}/audio_parts_test'
    os.makedirs(PARTS, exist_ok=True)
    tranches = [lignes[i:i + TRANCHE] for i in range(0, len(lignes), TRANCHE)]
    a_faire = [k for k in range(len(tranches)) if not os.path.exists(f'{PARTS}/part_{k:03d}.npy')]
    print(f'{len(lignes)} éléments, {len(tranches)} tranches, {len(a_faire)} à faire', flush=True)
    if not a_faire:
        return
    n_total = sum(len(tranches[k]) for k in a_faire)
    t0, n_fait = time.time(), 0
    with Pool(NB_PROC, initializer=init_worker) as pool:  # pool créé avant CUDA
        model = charge_modele()
        for k in a_faire:
            ids, vecs, lot, echecs = [], [], [], []
            for id_, f in pool.imap(prepare_train, tranches[k], chunksize=8):
                n_fait += 1
                if f is None:
                    echecs.append(id_)
                    continue
                lot.append((id_, f))
                if len(lot) == LOT:
                    vecs.append(embed(model, [f for _, f in lot])); ids += [i for i, _ in lot]; lot = []
                if n_fait % 2000 == 0:
                    dt = time.time() - t0
                    debit = n_fait / dt
                    fin = time.strftime('%a %d %H:%M', time.localtime(time.time() + (n_total - n_fait) / debit))
                    print(f'{time.strftime("%H:%M:%S")} {n_fait}/{n_total}  {debit:.1f} él./s  fin estimée {fin}',
                          flush=True)
            if lot:
                vecs.append(embed(model, [f for _, f in lot])); ids += [i for i, _ in lot]
            open(f'{PARTS}/part_{k:03d}_ids.txt', 'w').write('\n'.join(ids) + '\n')
            open(f'{PARTS}/part_{k:03d}_echecs.txt', 'w').write('\n'.join(echecs) + '\n' if echecs else '')
            np.save(f'{PARTS}/part_{k:03d}.npy', np.concatenate(vecs).astype(np.float16))  # en dernier
            print(f'tranche {k} écrite : {len(ids)} vecteurs, {len(echecs)} échecs', flush=True)
    print('fini', flush=True)


def sauve(nom, X, ids):
    """Écriture atomique de F/nom.npy + F/nom_ids.txt : fichiers .tmp puis renommage (le .npy en dernier)."""
    with open(f'{F}/{nom}.npy.tmp', 'wb') as f:
        np.save(f, X)
    open(f'{F}/{nom}_ids.txt.tmp', 'w').write('\n'.join(ids) + '\n')
    os.replace(f'{F}/{nom}_ids.txt.tmp', f'{F}/{nom}_ids.txt')
    os.replace(f'{F}/{nom}.npy.tmp', f'{F}/{nom}.npy')


def concat():
    k, vecs, ids = 0, [], []
    while os.path.exists(f'{PARTS}/part_{k:03d}.npy'):
        vecs.append(np.load(f'{PARTS}/part_{k:03d}.npy'))
        ids += open(f'{PARTS}/part_{k:03d}_ids.txt').read().split()
        k += 1
    X = np.concatenate(vecs)
    assert len(X) == len(ids)
    sauve('audio_clap', X, ids)
    print(f'{k} tranches -> audio_clap.npy {X.shape}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('quoi', choices=['eval', 'train', 'concat'])
    p.add_argument('--jmc', type=int, default=0)
    p.add_argument('--test', type=int, default=0)
    a = p.parse_args()
    if a.quoi == 'eval':
        lance_eval()
    elif a.quoi == 'train':
        lance_train(a.jmc, a.test)
    else:
        concat()
