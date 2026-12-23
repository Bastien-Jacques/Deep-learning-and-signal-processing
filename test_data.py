"""Vérifications minimales du module de données.

Usage : python test_data.py
"""

from torch.utils.data import DataLoader

import config
from data import KeywordDataset, get_norm_stats, load_splits


def check_splits():
    df = load_splits()
    print("Lignes par split :")
    print(df["split"].value_counts())

    # un locuteur ne doit pas être à la fois en train et en validation
    train_speakers = set(df[df["split"] == "train"]["speaker"]) - {""}
    val_speakers = set(df[df["split"] == "val"]["speaker"]) - {""}
    test_speakers = set(df[df["split"] == "test"]["speaker"]) - {""}
    common = train_speakers & val_speakers
    assert len(common) == 0, str(len(common)) + " locuteurs communs entre train et val"
    print("OK : aucun locuteur commun entre train et val")
    print("(info) locuteurs du test aussi présents en train :", len(train_speakers & test_speakers))

    # identifiants uniques et classes valides
    assert df["clip_id"].is_unique, "clip_id en double"
    for label in df["label"].unique():
        assert label in config.CLASSES, "classe inconnue : " + label
    assert len(df[df["split"] == "test"]) == 4890, "le test officiel doit compter 4 890 clips"
    print("OK : clip_id uniques, 12 classes, 4 890 clips de test")


def check_batches():
    mean, std = get_norm_stats()
    train_set = KeywordDataset("train", augment=True, mean=mean, std=std)
    val_set = KeywordDataset("val", augment=False, mean=mean, std=std)

    loader = DataLoader(train_set, batch_size=128, shuffle=True)
    x, y, i = next(iter(loader))
    assert list(x.shape) == [128, 1, config.N_MELS, config.N_FRAMES], str(x.shape)
    assert list(y.shape) == [128]
    print("OK : lot de train de forme", list(x.shape))
    print("     moyenne", round(x.mean().item(), 3), "écart-type", round(x.std().item(), 3),
          "(proches de 0 et 1 attendus)")

    x, y, i = val_set[0]
    assert list(x.shape) == [1, config.N_MELS, config.N_FRAMES]
    print("OK : un clip de validation de forme", list(x.shape))


if __name__ == "__main__":
    check_splits()
    check_batches()
