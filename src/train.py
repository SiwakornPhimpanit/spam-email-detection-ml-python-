import argparse
import logging
from hashlib import sha256
import tensorflow as tf
from config import DATA, SAMPLE, MODELS, SEED, LENGTH, THRESHOLD, VOCAB, REPORTS
from src.data_loader import load, split
from src.model import build_model
from src.tokenizer import fit, encode
from utils.file_manager import save
from utils.helpers import labels
from utils.logger import setup


def train(demo=False, epochs=20):
    setup()
    tf.keras.utils.set_random_seed(SEED)
    path = SAMPLE if demo else DATA
    if not path.exists():
        raise FileNotFoundError(f"Add {path} or use python -m src.train --demo")
    df = load(path)
    tr, val, test = split(df)
    tok = fit(tr.text)
    model = build_model(min(VOCAB, len(tok.word_index) + 1))
    logging.info("train=%d validation=%d test=%d demo=%s", len(tr), len(val), len(test), demo)

    def batches(part, shuffle=False):
        ds = tf.data.Dataset.from_tensor_slices((encode(tok, part.text), labels(part)))
        if shuffle:
            ds = ds.shuffle(len(part), seed=SEED)
        options = tf.data.Options()
        options.threading.private_threadpool_size = 2
        return ds.batch(32).with_options(options)

    cb = tf.keras.callbacks
    history = model.fit(batches(tr, True), validation_data=batches(val),
                        epochs=epochs, verbose=2, callbacks=[
        cb.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        cb.ReduceLROnPlateau(monitor="val_loss", factor=.5, patience=2)
    ])
    MODELS.mkdir(exist_ok=True)
    model.save(MODELS / "spam_model.keras")
    (MODELS / "tokenizer.json").write_text(tok.to_json(), encoding="utf8")
    save(MODELS / "model_config.json", dict(demo=demo, length=LENGTH,
         threshold=THRESHOLD, dataset_sha256=sha256(path.read_bytes()).hexdigest(),
         test_indices=list(map(int, test.index)), tensorflow=tf.__version__))
    save(REPORTS / "history.json", history.history)
    from src.evaluate import evaluate
    from src.visualization import charts
    evaluate()
    charts(df, tr, history.history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    train(args.demo, args.epochs)
