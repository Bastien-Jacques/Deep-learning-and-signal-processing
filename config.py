"""Constantes partagées par tout le projet (chemins, classes, prétraitement)."""

import os

# ---------------------------------------------------------------------------
# Chemins
# ---------------------------------------------------------------------------
# Racine du dépôt
REPO_DIR = os.path.dirname(os.path.abspath(__file__))

# Dossier qui contient les deux archives décompressées :
#   DATA_DIR/speech_commands_v0.02/            (train + validation)
#   DATA_DIR/speech_commands_test_set_v0.02/   (test officiel à 12 classes)
# Par défaut on le cherche à côté du dépôt (../data). Sur Colab, définir la
# variable d'environnement KWS_DATA_DIR avant d'importer ce module.
DATA_DIR = os.environ.get("KWS_DATA_DIR", os.path.join(REPO_DIR, "..", "data"))

TRAIN_ARCHIVE_DIR = "speech_commands_v0.02"
TEST_ARCHIVE_DIR = "speech_commands_test_set_v0.02"
NOISE_DIR = os.path.join(TRAIN_ARCHIVE_DIR, "_background_noise_")

SPLITS_CSV = os.path.join(REPO_DIR, "splits.csv")
RESULTS_CSV = os.path.join(REPO_DIR, "results.csv")
PREDS_DIR = os.path.join(REPO_DIR, "preds")
CHECKPOINTS_DIR = os.path.join(REPO_DIR, "checkpoints")
CACHE_DIR = os.path.join(REPO_DIR, "cache")

# ---------------------------------------------------------------------------
# Classes : tâche standard à 12 classes
# ---------------------------------------------------------------------------
KEYWORDS = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]
SILENCE = "silence"
UNKNOWN = "unknown"
CLASSES = KEYWORDS + [SILENCE, UNKNOWN]
N_CLASSES = len(CLASSES)

# Les 5 mots ajoutés dans la v2 (utiles pour le bonus few-shot)
NEW_WORDS_V2 = ["backward", "follow", "forward", "learn", "visual"]

# ---------------------------------------------------------------------------
# Signal et log-mel
# ---------------------------------------------------------------------------
SAMPLE_RATE = 16000
CLIP_SAMPLES = 16000      # 1 seconde
N_MELS = 40
WIN_LENGTH = 480          # 30 ms
HOP_LENGTH = 160          # 10 ms
N_FFT = 512               # plus petite puissance de 2 >= WIN_LENGTH
N_FRAMES = 101            # 1 + 16000 // 160 (avec center=True)

# ---------------------------------------------------------------------------
# Augmentation (train seulement)
# ---------------------------------------------------------------------------
TIME_SHIFT_MS = 100       # décalage aléatoire de +/- 100 ms
NOISE_PROB = 0.8          # probabilité d'ajouter du bruit de fond
NOISE_MAX_VOLUME = 0.1    # volume du bruit tiré entre 0 et 0.1

# ---------------------------------------------------------------------------
# Graine utilisée pour construire splits.csv
# ---------------------------------------------------------------------------
SPLITS_SEED = 0
