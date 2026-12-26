from src.model import build_model
from src.tokenizer import fit, encode


def test_model():
    tok = fit(["hello world"])
    x = encode(tok, ["hello unknown"])
    assert x.shape == (1,100) and x[0,1] == 1 and x[0,-1] == 0
    assert build_model(4)(x).shape == (1,1)
