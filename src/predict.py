import numpy as np
from tensorflow import keras
from config import MODELS
from src.preprocessing import clean
from src.tokenizer import encode, restore
from utils.file_manager import read


class Detector:
    def __init__(self):
        self.config = read(MODELS / "model_config.json")
        self.tok = restore(MODELS / "tokenizer.json")
        self.model = keras.models.load_model(MODELS / "spam_model.keras", compile=False)

    def scores(self, cleaned):
        x = encode(self.tok, cleaned, self.config["length"])
        if not len(x):
            raise ValueError("No messages")
        return np.concatenate([self.model(x[i:i+64], training=False).numpy().ravel()
                               for i in range(0, len(x), 64)])

    def predict(self, texts):
        words = [clean(t) for t in texts]
        if not all(words):
            raise ValueError("มีแถวว่างหรือไม่มีคำภาษาอังกฤษที่ใช้ได้")
        scores = self.scores(words)
        return np.where(scores >= self.config["threshold"], "spam", "ham"), scores

    def batch(self, df):
        if "text" not in df:
            raise ValueError("CSV ต้องมีคอลัมน์ text")
        names, scores = self.predict(df.text.fillna(""))
        return df.assign(prediction=names, spam_score=scores)
