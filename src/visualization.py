import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from config import FIG, SEED


def finish(name, title):
    FIG.mkdir(parents=True, exist_ok=True)
    plt.title(title, loc="left", pad=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG / (name + ".png"), dpi=140)
    plt.close()


def matrix(cm, title):
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Ham","Spam"], yticklabels=["Ham","Spam"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    finish("confusion_matrix", title + " | Confusion matrix")


def charts(df, tr, history):
    for frame, name, title in [(df, "label_distribution", "All cleaned emails"),
                               (tr, "balanced_distribution", "Balanced training set")]:
        plt.figure(figsize=(6,4))
        bars = plt.bar(["Ham","Spam"], frame.label.value_counts()[["ham","spam"]],
                       color=["#008579", "#e96b47"], width=.55)
        plt.bar_label(bars)
        plt.margins(y=.18)
        finish(name, title)
    for label in ["ham", "spam"]:
        words = " ".join(tr.loc[tr.label == label, "text"])
        cloud = WordCloud(width=850, height=400, background_color="white", stopwords=set(),
                          include_numbers=True, regexp=r"\w+", random_state=SEED).generate(words)
        plt.figure(figsize=(8,4))
        plt.imshow(cloud)
        plt.axis("off")
        finish(label+"_wordcloud", label.title()+" | Training vocabulary")
    for key in ["accuracy","loss"]:
        plt.figure(figsize=(7,4))
        for prefix, color, label in [("", "#008579", "Train"), ("val_", "#e96b47", "Validation")]:
            values = history[prefix+key]
            plt.plot(range(1,len(values)+1), values, color=color, label=label, marker=".")
        plt.xlabel("Epoch")
        plt.legend()
        finish(key, key.title())
