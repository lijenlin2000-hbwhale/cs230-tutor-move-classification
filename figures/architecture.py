"""Editable vector diagram of the completed input and architecture comparisons."""
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch


def architecture(settings):
    e4 = settings["e4-seed42"]
    gru, head = e4["gru"], e4["classifier"]
    limit = settings["e3-k2-seed42"]["token_budget"]["max_length_including_all_roles_and_specials"]
    fig, ax = plt.subplots(figsize=(7.45, 5.35))
    fig.subplots_adjust(left=.02, right=.99, bottom=.02, top=.98)
    ax.set(xlim=(0, 100), ylim=(0, 100))
    ax.axis("off")

    def box(x, y, w, h, text, face, size=8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.22,rounding_size=1",
                                    linewidth=.7, edgecolor="#71828b", facecolor=face))
        ax.text(x+w/2, y+h/2, text, ha="center", va="center", fontsize=size)

    def arrow(x, y, end):
        ax.annotate("", (end, y), (x, y), arrowprops={"arrowstyle":"->","color":"#425560","lw":.9})

    ax.text(0, 97, "Input to the flat RoBERTa classifier", weight="bold", fontsize=11)
    rows = [("E1", "Clean tutor target"),
            ("E2", "Most recent eligible learner suffix  +  tutor prefix"),
            ("E2R-LM v2.1", "Unrelated length-matched learner suffix¹  +  tutor prefix"),
            ("E3-k2", "Role-marked immediate positions t−2, t−1  +  target")]
    for i, (model, text) in enumerate(rows):
        y = 86 - 8*i
        ax.text(.3, y+2.6, model, fontsize=8, weight="bold", va="center")
        box(16, y, 55, 5.2, text, "#e8f1f6" if i < 3 else "#e2efea", 7.7)
        arrow(71.6, y+2.6, 74.3)
    box(75, 62, 24.5, 29.2, "RoBERTa-base\n\nFirst token (768)\nclassification head\nfour move scores", "#f0f1f4", 8.2)
    ax.text(.3, 57.5, f"≤ {limit} tokens including wrappers. Right padding is masked. E2/E2R use tutor-only input when context is missing.", fontsize=7.4)
    ax.text(.3, 53.5, "¹ One frozen unrelated map per split; approximate retained-length matches are permitted.", fontsize=7.4)
    ax.plot([0, 100], [49, 49], color="#b0bdc1", lw=.7)
    ax.text(0, 43.5, "E4   Hierarchical processing of the E3-k2 retained turns", weight="bold", fontsize=11)
    box(.4, 26, 23, 12.8, "Same role/body tokens\nsplit into real turns", "#e2efea")
    box(27.5, 26, 25.5, 12.8, "Shared RoBERTa-base\nfirst token per turn\nturn-local attention", "#e8f1f6")
    box(57, 26, 22.3, 12.8, f"Packed chronological\n{gru['num_layers']}-layer GRU\n{gru['input_size']} → {gru['hidden_size']}", "#e8f1f6")
    box(83.5, 26, 16, 12.8, f"Target step\nlinear head\n{head['input_size']} → {head['output_size']}", "#f0f1f4")
    for a, b in ((23.7,27.2),(53.4,56.6),(79.7,83.2)):
        arrow(a, 32.5, b)
    ax.text(.3, 21.4, "Positions restart per turn. Absent turns make no GRU step. Empty real turns keep their wrappers.", fontsize=7.4)
    ax.plot([0,100], [17.4,17.4], color="#b0bdc1", lw=.7)
    ax.text(0, 12.2, "Exploratory extensions", weight="bold", fontsize=10)
    ax.text(.3, 7.7, "E3-k4   Backfill t−3 then t−4 within unused capacity; retain the k2 suffix.", fontsize=8)
    ax.text(.3, 3.5, "E1-P   Tune top four blocks and head.     E1-L   Probe embeddings and all 12 blocks on development.", fontsize=8)
    return fig
