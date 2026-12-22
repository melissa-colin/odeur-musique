# Vecteurs texte gelés : BAAI/bge-base-en-v1.5 (normalisés) sur unifie/texte/<ID>.txt (musique et odeurs).
#   python texte_bge.py   -> features/texte_bge.npy (float16, N x 768) + texte_bge_ids.txt
import os, subprocess
import numpy as np
import pandas as pd

U = '/data1/mcolin006/odeur-musique/unifie'
F = '/data1/mcolin006/odeur-musique/features'

# la carte qui a le plus de mémoire libre
out = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'],
                     capture_output=True, text=True).stdout
libre, gpu = max((int(l.split(',')[1]), l.split(',')[0].strip()) for l in out.strip().split('\n'))
os.environ['CUDA_VISIBLE_DEVICES'] = gpu
print(f'GPU {gpu} ({libre} Mo libres)', flush=True)

from sentence_transformers import SentenceTransformer

idx = pd.read_csv(f'{U}/index.csv', keep_default_na=False, dtype=str)
ids = list(idx[idx.texte == 'True'].id)
# lecture dans l'ordre des inodes (disque dur partagé : beaucoup plus rapide que l'ordre alphabétique)
inode = {e.name[:-4]: e.inode() for e in os.scandir(f'{U}/texte')}
textes = {}
for k, i in enumerate(sorted(ids, key=lambda i: inode[i])):
    textes[i] = open(f'{U}/texte/{i}.txt', encoding='utf-8').read().strip()
    if k % 50000 == 0:
        print('lu', k, flush=True)
textes = [textes[i] for i in ids]
print(len(ids), 'textes', flush=True)

model = SentenceTransformer('BAAI/bge-base-en-v1.5', device='cuda')
model.half()
model.max_seq_length = 512
# trier par longueur accélère (moins de padding) ; on remet dans l'ordre ensuite
ordre = np.argsort([len(t) for t in textes])
X = model.encode([textes[i] for i in ordre], batch_size=128, normalize_embeddings=True,
                 show_progress_bar=True, convert_to_numpy=True)
E = np.zeros_like(X)
E[ordre] = X
# écriture atomique : fichiers .tmp puis renommage (le .npy en dernier)
with open(f'{F}/texte_bge.npy.tmp', 'wb') as f:
    np.save(f, E.astype(np.float16))
open(f'{F}/texte_bge_ids.txt.tmp', 'w').write('\n'.join(ids) + '\n')
os.replace(f'{F}/texte_bge_ids.txt.tmp', f'{F}/texte_bge_ids.txt')
os.replace(f'{F}/texte_bge.npy.tmp', f'{F}/texte_bge.npy')
print('texte_bge.npy', E.shape, flush=True)
