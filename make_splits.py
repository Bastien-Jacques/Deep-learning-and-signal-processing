"""Construit splits.csv, la liste commune des clips utilisés dans le projet.

Une ligne par clip, avec les colonnes :
    clip_id     identifiant unique du clip
    path        chemin du .wav relatif à DATA_DIR (vide pour un silence généré)
    word        mot prononcé (nom du dossier d'origine)
    label       classe parmi les 12 (10 mots, "silence", "unknown")
    label_idx   indice de la classe dans config.CLASSES
    split       train, val ou test
    speaker     identifiant du locuteur (vide pour un silence)
    noise_file  pour un silence généré : fichier de bruit utilisé
    offset      pour un silence généré : premier échantillon de l'extrait
    volume      pour un silence généré : gain appliqué au bruit

Règles :
- train et val viennent de speech_commands_v0.02, val = validation_list.txt ;
  les clips de testing_list.txt ne sont pas utilisés (on prend le test officiel) ;
- test = archive speech_commands_test_set_v0.02 (4 890 clips, déjà équilibrée) ;
- en train et en val, on garde tous les clips des 10 mots, puis on tire autant
  de clips "unknown" et de silences que la moyenne des 10 mots, pour que chaque
  classe pèse environ 1/12 comme dans le test officiel ;
- tous les tirages utilisent la graine config.SPLITS_SEED.

Usage : python make_splits.py
"""

import os

import numpy as np
import pandas as pd
import soundfile as sf

import config


def read_list(filename):
    """Lit validation_list.txt ou testing_list.txt et renvoie un ensemble de chemins."""
    path = os.path.join(config.DATA_DIR, config.TRAIN_ARCHIVE_DIR, filename)
    with open(path) as f:
        lines = f.read().split("\n")
    paths = set()
    for line in lines:
        line = line.strip()
        if line != "":
            paths.add(line)
    return paths


def speaker_from_filename(filename):
    """Les fichiers s'appellent <locuteur>_nohash_<n>.wav."""
    return filename.split("_nohash_")[0]


def word_to_label(word):
    if word in config.KEYWORDS:
        return word
    return config.UNKNOWN


def list_train_val_clips():
    """Liste tous les clips de l'archive principale qui vont en train ou en val."""
    archive = os.path.join(config.DATA_DIR, config.TRAIN_ARCHIVE_DIR)
    val_paths = read_list("validation_list.txt")
    test_paths = read_list("testing_list.txt")

    rows = []
    for word in sorted(os.listdir(archive)):
        word_dir = os.path.join(archive, word)
        if not os.path.isdir(word_dir) or word == "_background_noise_":
            continue
        for filename in sorted(os.listdir(word_dir)):
            if not filename.endswith(".wav"):
                continue
            relative = word + "/" + filename      # format des listes officielles
            if relative in test_paths:
                continue
            if relative in val_paths:
                split = "val"
            else:
                split = "train"
            path = config.TRAIN_ARCHIVE_DIR + "/" + relative
            rows.append({
                "clip_id": path,
                "path": path,
                "word": word,
                "label": word_to_label(word),
                "split": split,
                "speaker": speaker_from_filename(filename),
            })
    return pd.DataFrame(rows)


def list_test_clips():
    """Le test officiel est rangé en un dossier par classe (_silence_, _unknown_, yes, ...)."""
    archive = os.path.join(config.DATA_DIR, config.TEST_ARCHIVE_DIR)
    rows = []
    for folder in sorted(os.listdir(archive)):
        folder_dir = os.path.join(archive, folder)
        if not os.path.isdir(folder_dir):
            continue
        if folder == "_silence_":
            label = config.SILENCE
            speaker = ""
        elif folder == "_unknown_":
            label = config.UNKNOWN
        else:
            label = folder
        for filename in sorted(os.listdir(folder_dir)):
            if not filename.endswith(".wav"):
                continue
            if folder != "_silence_":
                speaker = speaker_from_filename(filename)
            path = config.TEST_ARCHIVE_DIR + "/" + folder + "/" + filename
            rows.append({
                "clip_id": path,
                "path": path,
                "word": folder,
                "label": label,
                "split": "test",
                "speaker": speaker,
            })
    return pd.DataFrame(rows)


def make_silences(n, split, rng):
    """Tire n extraits d'une seconde dans les fichiers de bruit de fond."""
    noise_dir = os.path.join(config.DATA_DIR, config.NOISE_DIR)
    noise_files = []
    noise_lengths = []
    for filename in sorted(os.listdir(noise_dir)):
        if filename.endswith(".wav"):
            noise_files.append(filename)
            noise_lengths.append(sf.info(os.path.join(noise_dir, filename)).frames)

    rows = []
    for i in range(n):
        k = rng.integers(len(noise_files))
        offset = rng.integers(0, noise_lengths[k] - config.CLIP_SAMPLES)
        volume = rng.uniform(0, 1)
        rows.append({
            "clip_id": "silence_" + split + "_" + str(i).zfill(4),
            "path": "",
            "word": "_silence_",
            "label": config.SILENCE,
            "split": split,
            "speaker": "",
            "noise_file": noise_files[k],
            "offset": int(offset),
            "volume": round(float(volume), 4),
        })
    return pd.DataFrame(rows)


def balance_split(df, split, rng):
    """Garde les 10 mots, sous-échantillonne unknown et ajoute des silences."""
    part = df[df["split"] == split]
    keywords = part[part["label"] != config.UNKNOWN]
    unknowns = part[part["label"] == config.UNKNOWN]

    n_per_class = int(round(len(keywords) / len(config.KEYWORDS)))
    print(split, ":", len(keywords), "clips de mots-clés,", n_per_class, "par classe en moyenne")

    chosen = rng.choice(len(unknowns), size=n_per_class, replace=False)
    unknowns = unknowns.iloc[np.sort(chosen)]

    silences = make_silences(n_per_class, split, rng)
    return pd.concat([keywords, unknowns, silences], ignore_index=True)


def main():
    rng = np.random.default_rng(config.SPLITS_SEED)

    train_val = list_train_val_clips()
    train = balance_split(train_val, "train", rng)
    val = balance_split(train_val, "val", rng)
    test = list_test_clips()

    splits = pd.concat([train, val, test], ignore_index=True)

    splits["label_idx"] = [config.CLASSES.index(label) for label in splits["label"]]
    # colonnes propres aux silences générés : valeurs neutres pour les autres clips
    splits["noise_file"] = splits["noise_file"].fillna("")
    splits["offset"] = splits["offset"].fillna(-1).astype(int)
    splits["volume"] = splits["volume"].fillna(0.0)

    columns = ["clip_id", "path", "word", "label", "label_idx", "split",
               "speaker", "noise_file", "offset", "volume"]
    splits = splits[columns]
    splits.to_csv(config.SPLITS_CSV, index=False)

    print()
    print("splits.csv écrit :", len(splits), "lignes")
    print(pd.crosstab(splits["label"], splits["split"]).loc[config.CLASSES])


if __name__ == "__main__":
    main()
