from src.preprocessing import clean


def test_clean():
    assert clean("Subject: THE cats!") == "cat"
    assert clean(" !!! ") == ""
