from tensorflow.keras.preprocessing.text import Tokenizer, tokenizer_from_json
from tensorflow.keras.utils import pad_sequences
from config import LENGTH, VOCAB


def fit(texts):
    tok = Tokenizer(num_words=VOCAB, oov_token="<UNK>")
    tok.fit_on_texts(texts)
    return tok


def encode(tok, texts, length=LENGTH):
    return pad_sequences(tok.texts_to_sequences(texts), maxlen=length,
                         padding="post", truncating="post")


def restore(path):
    return tokenizer_from_json(path.read_text(encoding="utf8"))
