from hashlib import sha256
import numpy as np
from sklearn.metrics import classification_report, log_loss, confusion_matrix
from config import SAMPLE, DATA, REPORTS
from src.data_loader import load
from src.predict import Detector
from src.visualization import matrix
from utils.file_manager import save
from utils.helpers import labels


def evaluate():
    detector = Detector()
    cfg = detector.config
    path = SAMPLE if cfg["demo"] else DATA
    if sha256(path.read_bytes()).hexdigest() != cfg["dataset_sha256"]:
        raise ValueError("Dataset changed. Train again before evaluating.")
    test = load(path).loc[cfg["test_indices"]]
    y = labels(test)
    scores = detector.scores(test.text)
    pred = (scores >= cfg["threshold"]).astype(int)
    title = "Synthetic demo only" if cfg["demo"] else "Held-out test"
    opts = dict(target_names=["ham", "spam"], zero_division=0)
    report = title + "\n" + classification_report(y, pred, **opts)
    print(report)
    metrics = classification_report(y, pred, output_dict=True, **opts)
    metrics.update(loss=float(log_loss(y, np.column_stack([1-scores, scores]))), source=title)
    save(REPORTS / "metrics.json", metrics)
    (REPORTS / "classification_report.txt").write_text(report, encoding="utf8")
    matrix(confusion_matrix(y, pred), title)


if __name__ == "__main__":
    evaluate()
