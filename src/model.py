from tensorflow import keras
from config import LENGTH


def build_model(size):
    layers = keras.layers
    model = keras.Sequential([
        keras.Input(shape=(LENGTH,), dtype="int32"),
        layers.Embedding(size, 32, mask_zero=True),
        layers.LSTM(16),
        layers.Dropout(.2),
        layers.Dense(32, activation="relu"),
        layers.Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model
