import logging
from config import ROOT


def setup():
    (ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, handlers=[
        logging.FileHandler(ROOT / "logs/training.log", encoding="utf8"),
        logging.StreamHandler()
    ])
