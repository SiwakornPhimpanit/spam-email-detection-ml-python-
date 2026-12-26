from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/raw/Emails.csv"
SAMPLE = ROOT / "data/samples/sample_emails.csv"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
SEED = 42
LENGTH = 100
VOCAB = 20000
THRESHOLD = 0.5
