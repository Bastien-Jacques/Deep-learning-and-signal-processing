"""Entraînement des réseaux (CNN, DS-CNN). À écrire en phase 2 (Quentin).

Signature figée par le contrat (voir CONTRAT.md) :

    checkpoint_path = train(cfg)

cfg est un dictionnaire, par exemple :
    {
        "run": "dscnn_w64_s0",     # nom unique, sert aux noms de fichiers
        "model": "dscnn",          # "cnn" ou "dscnn"
        "width": 64,               # nombre de canaux (DS-CNN)
        "seed": 0,
        "time_shift": True,        # augmentation : décalage temporel
        "add_noise": True,         # augmentation : bruit de fond
        "epochs": 30,
        "batch_size": 128,
        "lr": 1e-3,
    }

La fonction :
- entraîne le modèle sur le train, en gardant le meilleur checkpoint selon la
  précision de validation ;
- sauvegarde ce checkpoint dans checkpoints/<run>.pt ;
- écrit les prédictions de validation dans preds/<run>_val.npz
  (common.save_predictions, plongements compris) ;
- renvoie le chemin du checkpoint.
"""


def train(cfg):
    raise NotImplementedError("train.py : à écrire en phase 2")
