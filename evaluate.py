"""Évaluation d'un fichier de prédictions. À écrire en phase 2 (Bastien).

Signature figée par le contrat (voir CONTRAT.md) :

    metrics = evaluate(preds_file, model_info)

preds_file : chemin d'un fichier preds/<run>_<split>.npz (common.save_predictions)
model_info : dictionnaire qui décrit le modèle, avec les clés de
             common.RESULTS_COLUMNS qui ne se calculent pas à partir des
             prédictions, par exemple :
    {
        "run": "dscnn_w64_s0", "model": "dscnn", "size": "w64", "seed": 0,
        "augment": "shift+noise", "split": "val", "n_params": 23756,
        "macs": 2.7e6, "size_kb": 98, "latency_ms": 0.4, "train_time_s": 812,
    }

La fonction calcule au moins la précision top-1 et le F1 macro, ajoute une
ligne à results.csv (common.append_result) et renvoie les métriques dans un
dictionnaire (matrice de confusion comprise).
"""


def evaluate(preds_file, model_info):
    raise NotImplementedError("evaluate.py : à écrire en phase 2")
