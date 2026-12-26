import pandas as pd
import pytest
from src.predict import Detector
from config import ROOT


def test_batch():
    detector = Detector()
    df = detector.batch(pd.DataFrame({"text":["Team meeting tomorrow","Win a prize click now"]}))
    assert df.spam_score.between(0,1).all()
    if detector.config["demo"]:
        assert list(df.prediction) == ["ham","spam"]
    with pytest.raises(ValueError):
        detector.predict([""])


def test_web():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    app.text_area[0].input("Win a prize click now")
    app.button[0].click().run()
    assert not app.exception and app.metric[0].label == "คะแนน Spam"
