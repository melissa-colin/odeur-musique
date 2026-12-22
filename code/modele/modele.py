"""Le modèle : 3 projecteurs -> z (512, normalisé) -> 3 décodeurs, et la branche interprétable z -> c -> z'."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

DIMS = {"audio": 512, "texte": 768, "mol": 2048}  # CLAP, bge-base, Morgan


def mlp(d_in, d_out, h=1024, p=0.1):
    """MLP à 2 couches."""
    return nn.Sequential(nn.Linear(d_in, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, d_out))


class Modele(nn.Module):
    def __init__(self, modalites=("audio", "texte", "mol"), n_c=23, dz=512, dropout_mol=0.1):
        super().__init__()
        self.n_c = n_c  # 21 familles (+ valence + arousal)
        self.drop_bits = dropout_mol if dropout_mol != 0.1 else 0  # dropout_mol > 0.1 : aussi sur les bits de Morgan
        self.proj = nn.ModuleDict({m: mlp(DIMS[m], dz, p=dropout_mol if m == "mol" else 0.1) for m in modalites})
        self.dec = nn.ModuleDict({m: mlp(dz, DIMS[m]) for m in modalites})
        self.vers_c = mlp(dz, n_c, 256)
        self.depuis_c = mlp(n_c, dz, 256)
        self.log_inv_temp = nn.Parameter(torch.tensor(math.log(1 / 0.07)))  # température apprise (CLIP)

    def encoder(self, m, x):
        """Vecteur gelé de la modalité m -> z sur la sphère unité."""
        if m == "mol" and self.drop_bits:  # (entraînement seulement : augmentation des empreintes)
            x = F.dropout(x, self.drop_bits, self.training)
        return F.normalize(self.proj[m](x), dim=-1)

    def decoder(self, m, z):
        return self.dec[m](z)

    def c(self, z):
        """Logits des 23 nombres interprétables ; sigmoid(c) = familles en [0,1], V et A en [0,1]."""
        return self.vers_c(z)

    def z_prime(self, c_logits):
        """Redécode z depuis les probabilités de c (le seul passage par c)."""
        return F.normalize(self.depuis_c(torch.sigmoid(c_logits)), dim=-1)


def choisir_gpu():
    """Une seule carte : celle qui a le plus de mémoire libre (GPU partagés). CPU si pas de GPU."""
    import os, subprocess
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True).stdout.split()
            os.environ["CUDA_VISIBLE_DEVICES"] = str(max(range(len(out)), key=lambda i: int(out[i])))
        except (FileNotFoundError, ValueError):
            pass
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def charger_modele(dossier, device="cpu"):
    """Recrée le modèle depuis <dossier>/config.json et <dossier>/modele.pt."""
    import json
    cfg = json.load(open(f"{dossier}/config.json"))
    mod = Modele(cfg["modalites"], cfg["n_c"], dropout_mol=cfg.get("dropout_mol", 0.1))
    mod.load_state_dict(torch.load(f"{dossier}/modele.pt", map_location=device))
    return mod.to(device).eval(), cfg
