"""Module de données partagé : lecture des clips, augmentation, log-mel, Dataset PyTorch.

Tout le monde lit les clips à partir de splits.csv (voir make_splits.py).

Utilisation typique :
    from data import KeywordDataset, get_norm_stats
    mean, std = get_norm_stats()
    train_set = KeywordDataset("train", augment=True, mean=mean, std=std)
    x, y, i = train_set[0]      # x : [1, 40, 101], y : indice de classe, i : indice de la ligne

Pour la baseline classique (formes d'onde brutes) :
    from data import load_waveforms
    waves, labels, clip_ids = load_waveforms("train")   # waves : [N, 16000] float32
"""

import os

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio
from torch.utils.data import Dataset

import config


# ---------------------------------------------------------------------------
# Lecture des clips
# ---------------------------------------------------------------------------

def load_splits(split=None):
    """Charge splits.csv, éventuellement restreint à un split (train, val ou test)."""
    df = pd.read_csv(config.SPLITS_CSV, keep_default_na=False)
    if split is not None:
        df = df[df["split"] == split].reset_index(drop=True)
    return df


def fix_length(wave):
    """Coupe ou complète par des zéros pour obtenir exactement 1 s."""
    if len(wave) >= config.CLIP_SAMPLES:
        return wave[:config.CLIP_SAMPLES]
    out = np.zeros(config.CLIP_SAMPLES, dtype=np.float32)
    out[:len(wave)] = wave
    return out


def read_wav(relative_path):
    """Lit un .wav (chemin relatif à DATA_DIR) et renvoie un signal float32 dans [-1, 1]."""
    wave, sr = sf.read(os.path.join(config.DATA_DIR, relative_path), dtype="float32")
    if sr != config.SAMPLE_RATE:
        raise ValueError("Fréquence inattendue " + str(sr) + " pour " + relative_path)
    return wave


def load_clip(row):
    """Renvoie la forme d'onde d'une ligne de splits.csv (1 s, float32).

    Pour un silence généré, on découpe l'extrait de bruit décrit dans la ligne.
    """
    if row["path"] == "":
        noise = read_wav(os.path.join(config.NOISE_DIR, row["noise_file"]))
        start = int(row["offset"])
        wave = noise[start:start + config.CLIP_SAMPLES] * float(row["volume"])
    else:
        wave = read_wav(row["path"])
    return fix_length(wave)


def load_waveforms(split):
    """Charge toutes les formes d'onde d'un split, avec un cache .npy (int16) sur disque.

    Renvoie (waves [N, 16000] float32, labels [N] int, clip_ids liste de str),
    dans l'ordre des lignes de splits.csv.
    """
    df = load_splits(split)
    cache_file = os.path.join(config.CACHE_DIR, "waves_" + split + ".npy")

    if os.path.exists(cache_file):
        waves_int16 = np.load(cache_file)
    else:
        print("Lecture des", len(df), "clips de", split, "(une seule fois, ensuite en cache)...")
        waves_int16 = np.zeros((len(df), config.CLIP_SAMPLES), dtype=np.int16)
        for i in range(len(df)):
            wave = load_clip(df.iloc[i])
            wave = np.clip(wave, -1.0, 1.0)
            waves_int16[i] = np.round(wave * 32767).astype(np.int16)
        os.makedirs(config.CACHE_DIR, exist_ok=True)
        np.save(cache_file, waves_int16)

    if len(waves_int16) != len(df):
        raise ValueError("Le cache " + cache_file + " ne correspond plus à splits.csv : supprimez-le.")

    waves = waves_int16.astype(np.float32) / 32767
    labels = df["label_idx"].values
    clip_ids = list(df["clip_id"])
    return waves, labels, clip_ids


def load_background_noises():
    """Charge les fichiers de _background_noise_ en entier (liste de signaux float32)."""
    noise_dir = os.path.join(config.DATA_DIR, config.NOISE_DIR)
    noises = []
    for filename in sorted(os.listdir(noise_dir)):
        if filename.endswith(".wav"):
            noises.append(read_wav(os.path.join(config.NOISE_DIR, filename)))
    return noises


# ---------------------------------------------------------------------------
# Augmentation (forme d'onde, train seulement)
# ---------------------------------------------------------------------------

def random_time_shift(wave):
    """Décale le signal de +/- TIME_SHIFT_MS, la partie qui sort est remplacée par des zéros."""
    max_shift = int(config.SAMPLE_RATE * config.TIME_SHIFT_MS / 1000)
    shift = np.random.randint(-max_shift, max_shift + 1)
    out = np.zeros_like(wave)
    if shift > 0:
        out[shift:] = wave[:-shift]
    elif shift < 0:
        out[:shift] = wave[-shift:]
    else:
        out[:] = wave
    return out


def random_background_noise(wave, noises):
    """Avec probabilité NOISE_PROB, ajoute un extrait de bruit de fond de volume aléatoire."""
    if np.random.rand() >= config.NOISE_PROB:
        return wave
    noise = noises[np.random.randint(len(noises))]
    start = np.random.randint(0, len(noise) - config.CLIP_SAMPLES)
    volume = np.random.uniform(0, config.NOISE_MAX_VOLUME)
    out = wave + volume * noise[start:start + config.CLIP_SAMPLES]
    return np.clip(out, -1.0, 1.0)


# ---------------------------------------------------------------------------
# Log-mel
# ---------------------------------------------------------------------------

class LogMel:
    """Forme d'onde [16000] -> log-mel [40, 101]."""

    def __init__(self):
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=config.SAMPLE_RATE,
            n_fft=config.N_FFT,
            win_length=config.WIN_LENGTH,
            hop_length=config.HOP_LENGTH,
            n_mels=config.N_MELS,
        )

    def __call__(self, wave):
        if not torch.is_tensor(wave):
            wave = torch.from_numpy(wave)
        return torch.log(self.mel(wave) + 1e-6)


# ---------------------------------------------------------------------------
# Dataset PyTorch
# ---------------------------------------------------------------------------

class KeywordDataset(Dataset):
    """Clips d'un split sous forme de log-mel normalisés.

    split       : "train", "val" ou "test"
    augment     : active l'augmentation (à n'utiliser qu'en train)
    time_shift  : décalage temporel aléatoire (si augment=True)
    add_noise   : ajout de bruit de fond (si augment=True)
    mean, std   : statistiques de normalisation par bande mel (voir get_norm_stats),
                  None pour ne pas normaliser

    Chaque élément est (x, y, i) avec x de forme [1, 40, 101], y l'indice de
    classe et i l'indice de la ligne dans le split (pour retrouver le clip_id).
    """

    def __init__(self, split, augment=False, time_shift=True, add_noise=True,
                 mean=None, std=None):
        self.split = split
        self.augment = augment
        self.time_shift = time_shift
        self.add_noise = add_noise
        self.waves, self.labels, self.clip_ids = load_waveforms(split)
        self.logmel = LogMel()

        if mean is None:
            self.mean = None
            self.std = None
        else:
            self.mean = torch.as_tensor(mean, dtype=torch.float32).reshape(-1, 1)
            self.std = torch.as_tensor(std, dtype=torch.float32).reshape(-1, 1)

        if augment and add_noise:
            self.noises = load_background_noises()
        else:
            self.noises = None

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        wave = self.waves[i]
        if self.augment:
            if self.time_shift:
                wave = random_time_shift(wave)
            if self.add_noise:
                wave = random_background_noise(wave, self.noises)

        x = self.logmel(wave.astype(np.float32))
        if self.mean is not None:
            x = (x - self.mean) / self.std
        x = x.unsqueeze(0)          # canal pour Conv2d : [1, 40, 101]
        y = int(self.labels[i])
        return x, y, i


# ---------------------------------------------------------------------------
# Normalisation (calculée sur le train seulement, sans augmentation)
# ---------------------------------------------------------------------------

def compute_norm_stats():
    """Moyenne et écart-type de chaque bande mel sur tout le train (sans augmentation)."""
    train_set = KeywordDataset("train", augment=False)
    total = torch.zeros(config.N_MELS, dtype=torch.float64)
    total_sq = torch.zeros(config.N_MELS, dtype=torch.float64)
    n_frames = 0
    for i in range(len(train_set)):
        x, _, _ = train_set[i]
        x = x[0].double()                    # [40, 101]
        total += x.sum(dim=1)
        total_sq += (x ** 2).sum(dim=1)
        n_frames += x.shape[1]
    mean = total / n_frames
    std = torch.sqrt(total_sq / n_frames - mean ** 2)
    return mean.float().numpy(), std.float().numpy()


def get_norm_stats():
    """Charge les statistiques depuis cache/norm_stats.npz, ou les calcule la première fois."""
    cache_file = os.path.join(config.CACHE_DIR, "norm_stats.npz")
    if os.path.exists(cache_file):
        stats = np.load(cache_file)
        return stats["mean"], stats["std"]
    print("Calcul des statistiques de normalisation sur le train...")
    mean, std = compute_norm_stats()
    os.makedirs(config.CACHE_DIR, exist_ok=True)
    np.savez(cache_file, mean=mean, std=std)
    return mean, std
