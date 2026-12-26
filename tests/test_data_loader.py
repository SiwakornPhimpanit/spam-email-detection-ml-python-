import pytest
from config import SAMPLE
from src.data_loader import load, split


def test_no_overlap():
    a,b,c = split(load(SAMPLE))
    assert len(a) == 168 and len(b) == 24 and len(c) == 48
    assert len(set(a.text) | set(b.text) | set(c.text)) == 240
    assert a.label.value_counts().nunique() == 1


def test_invalid(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("text\nhello")
    with pytest.raises(ValueError):
        load(path)
