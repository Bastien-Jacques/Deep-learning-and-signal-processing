"""Outils communs : graines, prédictions au format du contrat, results.csv.

Voir CONTRAT.md pour la description des formats.
"""

import csv
import os
import random

import numpy as np
import torch

import config


# Colonnes de results.csv (une ligne par appel à evaluate.py)
RESULTS_COLUMNS = [
    "run",            # nom unique du run, ex. "dscnn_w64_s0"
    "model",          # svm, cnn, dscnn...
    "size",           # largeur ou variante ("w64", "small"...), "-" si sans objet
    "seed",
    "augment",        # description de l'augmentation : "none", "shift", "shift+noise"
    "split",          # val ou test
    "n_params",
    "macs",           # multiplications-accumulations par clip
    "size_kb",        # taille du modèle sauvegardé
    "latency_ms",     # latence CPU moyenne par clip
    "accuracy",
    "f1_macro",
    "train_time_s",
    "notes",
]


def set_seed(seed):
    """Fixe toutes les graines (python, numpy, torch)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def count_parameters(model):
    """Nombre de paramètres entraînables d'un modèle PyTorch."""
    total = 0
    for p in model.parameters():
        if p.requires_grad:
            total += p.numel()
    return total


def preds_path(run, split):
    """Chemin standard d'un fichier de prédictions : preds/<run>_<split>.npz."""
    return os.path.join(config.PREDS_DIR, run + "_" + split + ".npz")


def save_predictions(run, split, clip_ids, y_true, y_pred, scores, embeddings=None):
    """Sauvegarde les prédictions d'un modèle sur un split.

    clip_ids   : liste de N identifiants (colonne clip_id de splits.csv)
    y_true     : [N] vraies classes (indices dans config.CLASSES)
    y_pred     : [N] classes prédites
    scores     : [N, 12] logits ou probabilités
    embeddings : [N, D] plongements de l'avant-dernière couche (réseaux seulement)
    """
    os.makedirs(config.PREDS_DIR, exist_ok=True)
    path = preds_path(run, split)
    if embeddings is None:
        embeddings = np.zeros((len(y_true), 0), dtype=np.float32)
    np.savez(path,
             clip_ids=np.array(clip_ids),
             y_true=np.asarray(y_true),
             y_pred=np.asarray(y_pred),
             scores=np.asarray(scores, dtype=np.float32),
             embeddings=np.asarray(embeddings, dtype=np.float32))
    return path


def load_predictions(path):
    """Recharge un fichier de prédictions sous forme de dictionnaire."""
    data = np.load(path)
    preds = {}
    for key in data.files:
        preds[key] = data[key]
    return preds


def append_result(row):
    """Ajoute une ligne (dictionnaire) à results.csv ; les colonnes absentes restent vides."""
    for key in row:
        if key not in RESULTS_COLUMNS:
            raise ValueError("Colonne inconnue dans results.csv : " + key)
    write_header = not os.path.exists(config.RESULTS_CSV)
    with open(config.RESULTS_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULTS_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
