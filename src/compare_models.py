import csv
from pathlib import Path
import matplotlib.pyplot as plt

results = Path(__file__).resolve().parent.parent / "results"

def load_data(filename):
    with open(results / filename, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))

small = load_data("small_dqn_history.csv")
deep = load_data("deep_dqn_history.csv")

def values(data, column):
    return [float(row[column]) for row in data]

def moving_average(data, window=50):
    return [
        sum(data[max(0, i - window + 1):i + 1]) / min(i + 1, window)
        for i in range(len(data))
    ]

fig, axes = plt.subplots(3, 1, figsize=(11, 12), sharex=True)

models = [
    ("Small DQN", small, "#7C3AED"),
    ("Deep DQN", deep, "#EC4899")
]

for name, data, color in models:
    episodes = values(data, "Episode")

    rewards = moving_average(values(data, "Reward"))
    cumulative = values(data, "Cumulative Reward")
    success = [x * 100 for x in moving_average(values(data, "Success"))]

    axes[0].plot(episodes, rewards, label=name, color=color, linewidth=2)
    axes[1].plot(episodes, cumulative, label=name, color=color, linewidth=2)
    axes[2].plot(episodes, success, label=name, color=color, linewidth=2)

titles = [
    "Average Reward - Last 50 Episodes",
    "Cumulative Reward",
    "Success Rate - Last 50 Episodes"
]

for ax, title in zip(axes, titles):
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.25)

axes[0].set_ylabel("Reward")
axes[1].set_ylabel("Total Reward")
axes[2].set_ylabel("Success Rate (%)")
axes[2].set_xlabel("Episode")
axes[2].set_ylim(0, 105)

fig.suptitle(
    "Robot Delivery - Small DQN vs Deep DQN",
    fontsize=16,
    fontweight="bold"
)

fig.tight_layout()

output = results / "dqn_comparison.png"
fig.savefig(output, dpi=180, bbox_inches="tight")
plt.close(fig)

print("Comparison graph saved successfully!")
print("Graph:", output)

for name, data, color in models:
    total = float(data[-1]["Cumulative Reward"])
    print(f"{name} | Episodes: {len(data)} | Total Reward: {total:.2f}")