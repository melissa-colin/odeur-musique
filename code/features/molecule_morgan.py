# Empreinte de Morgan (RDKit, rayon 2, 2048 bits) pour chaque unifie/molecule/<ID>.smi
#   python molecule_morgan.py -> features/molecule_morgan.npy (uint8, N x 2048) + ids ; SMILES invalides notés
import os
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog('rdApp.*')
U = '/data1/mcolin006/odeur-musique/unifie'
F = '/data1/mcolin006/odeur-musique/features'

gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
ids, fps, invalides = [], [], []
for nom in sorted(os.listdir(f'{U}/molecule')):
    id_ = nom[:-4]
    smi = open(f'{U}/molecule/{nom}').read().strip()
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        invalides.append(f'{id_}\t{smi}')
        continue
    ids.append(id_)
    fps.append(gen.GetFingerprintAsNumPy(mol).astype(np.uint8))

np.save(f'{F}/molecule_morgan.npy', np.array(fps, dtype=np.uint8))
open(f'{F}/molecule_morgan_ids.txt', 'w').write('\n'.join(ids) + '\n')
open(f'{F}/molecule_invalides.tsv', 'w').write('\n'.join(invalides) + '\n' if invalides else '')
print(f'{len(ids)} molécules, {len(invalides)} SMILES invalides')
