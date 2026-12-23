# Contrat commun (étape 0)

Ce fichier fixe les formats partagés. On ne le modifie pas sans prévenir l'autre.

## Fichiers du dépôt

| Fichier | Rôle | Responsable |
| --- | --- | --- |
| `config.py` | chemins, 12 classes, paramètres du log-mel et de l'augmentation | Q+B |
| `make_splits.py` → `splits.csv` | liste commune des clips (versionnée dans Git) | Q+B |
| `data.py` | lecture des clips, augmentation, log-mel, `KeywordDataset` | Q |
| `common.py` | graines, sauvegarde des prédictions, `results.csv` | Q+B |
| `train.py` | entraînement des réseaux (phase 2) | Q |
| `evaluate.py` | métriques et ligne de `results.csv` (phase 2) | B |
| `test_data.py` | vérifications des splits et des lots | Q |

## `splits.csv`

Une ligne par clip : `clip_id, path, word, label, label_idx, split, speaker, noise_file, offset, volume`.

- train et val : `speech_commands_v0.02`, val = `validation_list.txt`. Les clips de `testing_list.txt` ne sont pas utilisés.
- test : archive officielle `speech_commands_test_set_v0.02` (4 890 clips).
- Train et val sont équilibrés : tous les clips des 10 mots, puis autant de clips `unknown` (tirés au hasard) et de silences que la moyenne des 10 mots, soit environ 1/12 par classe comme dans le test.
- Un silence généré n'a pas de `path` : c'est l'extrait `noise_file[offset : offset + 16000] × volume`, avec un volume tiré entre 0 et 1, comme dans le tutoriel TensorFlow.
- Graine : `config.SPLITS_SEED = 0`.

| split | clips | par classe |
| --- | --- | --- |
| train | 36 923 | ≈ 3 080 |
| val | 4 443 | ≈ 370 |
| test | 4 890 | ≈ 408 |

Aucun locuteur n'est commun entre train, val et test.

## Prétraitement (`data.py`)

- 16 kHz, 1 s (zéros ajoutés à la fin si le clip est plus court).
- Log-mel : 40 bandes, fenêtre 480 points (30 ms), pas 160 (10 ms), `n_fft = 512`, soit une entrée `[1, 40, 101]`.
- Normalisation par bande mel, avec la moyenne et l'écart-type calculés sur le train sans augmentation (`get_norm_stats()`, mis en cache dans `cache/norm_stats.npz`).
- Augmentation, en train seulement : décalage de ±100 ms (`time_shift`) et bruit de fond avec probabilité 0,8 et un volume entre 0 et 0,1 (`add_noise`). Chacune se désactive séparément, pour l'ablation.
- Pour la baseline classique, `load_waveforms(split)` renvoie les formes d'onde brutes `[N, 16000]`.

## Prédictions : `preds/<run>_<split>.npz`

Écrit avec `common.save_predictions(run, split, clip_ids, y_true, y_pred, scores, embeddings=None)`.

| Clé | Forme | Contenu |
| --- | --- | --- |
| `clip_ids` | [N] | `clip_id` de `splits.csv` |
| `y_true` | [N] | vraie classe (indice dans `config.CLASSES`) |
| `y_pred` | [N] | classe prédite |
| `scores` | [N, 12] | logits ou probabilités |
| `embeddings` | [N, D] | avant-dernière couche (D = 0 pour le SVM) |

## `results.csv`

Une ligne par appel à `evaluate`. Les colonnes sont dans `common.RESULTS_COLUMNS` :

`run, model, size, seed, augment, split, n_params, macs, size_kb, latency_ms, accuracy, f1_macro, train_time_s, notes`

Les figures se tracent uniquement depuis ce fichier.

## Signatures

- `train(cfg) -> checkpoint_path` : voir l'en-tête de `train.py`.
- `evaluate(preds_file, model_info) -> metrics` : voir l'en-tête de `evaluate.py`.
- SVM : pipeline scikit-learn sauvegardé avec `joblib`. Il prend un tableau de formes d'onde `[N, 16000]` et renvoie les classes, ce qui permet de l'utiliser dans l'étude de robustesse au bruit.

## Règles

- Le test officiel ne sert qu'une fois, à la fin.
- 3 graines par modèle final, résultats en moyenne ± écart-type.
- On travaille tous les deux sur `main` : `git pull --rebase` avant chaque `git push`.
- Un notebook de travail par personne (`explo_quentin.ipynb`, `explo_bastien.ipynb`) pour éviter les conflits dans les `.ipynb`.
- On prévient l'autre avant de modifier un fichier du contrat (`config.py`, `common.py`, `make_splits.py`, `splits.csv`).
