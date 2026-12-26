from config import DATA, SAMPLE, FIG, ROOT, MODELS
from src.data_loader import load, split
from utils.file_manager import read


def main():
    path = DATA if DATA.exists() else SAMPLE
    while True:
        print(f"\nMailCheck | Training source: {path.name}")
        print("1 Load   2 Analyze   3 Preprocess   4 Train   5 Evaluate")
        print("6 Predict   7 Batch CSV   8 Charts   9 Model info   0 Exit")
        choice = input("> ").strip()
        try:
            if choice == "0":
                break
            if choice in ("1", "2", "3"):
                df = load(path)
                if choice == "1":
                    print(df.head())
                elif choice == "2":
                    print(df.label.value_counts())
                else:
                    for name, part in zip(["train","validation","test"], split(df)):
                        part.to_csv(ROOT / f"data/processed/{name}.csv", index=False)
                        print(name, len(part))
            elif choice == "4":
                from src.train import train
                if input("Replace current model and reports? [y/N] ").lower() == "y":
                    train(path == SAMPLE)
            elif choice == "5":
                from src.evaluate import evaluate
                evaluate()
            elif choice in ("6", "7"):
                import pandas as pd
                from src.predict import Detector
                detector = Detector()
                if detector.config["demo"]:
                    print("Synthetic demo only")
                if choice == "6":
                    names, scores = detector.predict([input("Email: ")])
                    print(names[0], f"Spam score {scores[0]:.2%}")
                else:
                    df = pd.read_csv(input("CSV path: ").strip('"'), keep_default_na=False)
                    out = ROOT / "predictions.csv"
                    detector.batch(df).to_csv(out, index=False, encoding="utf-8-sig")
                    print(out)
            elif choice == "8":
                print(*sorted(FIG.glob("*.png")), sep="\n")
            elif choice == "9":
                cfg = read(MODELS / "model_config.json")
                print({k:v for k,v in cfg.items() if k != "test_indices"})
        except (OSError, ValueError) as exc:
            print(exc)


if __name__ == "__main__":
    main()
