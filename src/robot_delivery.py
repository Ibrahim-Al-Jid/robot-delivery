import argparse
try:
    import tkinter as tk
    from PIL import ImageTk
except ImportError:  # headless (Docker): training and evaluation do not need a window
    tk = None
    ImageTk = None
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import random
from collections import deque
from pathlib import Path
PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATHS = {
    "small": PROJECT_DIR / "models" / "small_dqn.pth",
    "deep": PROJECT_DIR / "models" / "deep_dqn.pth",
}

# Game settings
SIZE = 6
MAX_STEPS = 70

WALLS = {(1, 1), (1, 2), (2, 2), (3, 2), (3, 4), (4, 4)}
PICKUP = (0, 5)
DELIVERY = (5, 0)
# DQN Neural Network
class DQNNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(5, 64),
            nn.ReLU(),

            nn.Linear(64, 64),
            nn.ReLU(),

            nn.Linear(64, 4)
        )

    def forward(self, state):
        return self.network(state)

# Reinforcement Learning Environment

# Architecture 2: Deep DQN
class DeepDQNNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(5, 64),
            nn.ReLU(),

            nn.Linear(64, 64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 4)
        )

    def forward(self, state):
        return self.network(state)

# Free starting cells: everything except walls, BOX and DROP.
FREE_CELLS = [
    (r, c)
    for r in range(SIZE)
    for c in range(SIZE)
    if (r, c) not in WALLS
    and (r, c) not in (PICKUP, DELIVERY)
]


class TrainingEnv:

    ACTIONS = [
        (-1, 0),  # Up
        (1, 0),   # Down
        (0, -1),  # Left
        (0, 1)    # Right
    ]

    def __init__(self):
        self.free_cells = FREE_CELLS
        self.reset()

    def reset(self):
        self.robot = random.choice(self.free_cells)
        self.carrying = False
        self.steps = 0
        self.done = False
        self.success = False

        return self.get_state()

    def get_state(self):
        target = DELIVERY if self.carrying else PICKUP

        return torch.tensor([
            self.robot[0] / (SIZE - 1),
            self.robot[1] / (SIZE - 1),
            target[0] / (SIZE - 1),
            target[1] / (SIZE - 1),
            float(self.carrying)
        ], dtype=torch.float32)

    def step(self, action):
        if self.done:
            raise RuntimeError("Episode finished. Call reset().")

        dr, dc = self.ACTIONS[action]

        old_target = DELIVERY if self.carrying else PICKUP

        old_distance = (
            abs(self.robot[0] - old_target[0])
            + abs(self.robot[1] - old_target[1])
        )

        new_position = (
            self.robot[0] + dr,
            self.robot[1] + dc
        )

        reward = -1.0

        if (
            0 <= new_position[0] < SIZE
            and 0 <= new_position[1] < SIZE
            and new_position not in WALLS
        ):
            self.robot = new_position

            new_distance = (
                abs(self.robot[0] - old_target[0])
                + abs(self.robot[1] - old_target[1])
            )

            reward += 0.5 * (old_distance - new_distance)

        else:
            reward -= 2.0

        if self.robot == PICKUP and not self.carrying:
            self.carrying = True
            reward += 20.0

        elif self.robot == DELIVERY and self.carrying:
            self.success = True
            self.done = True
            reward += 100.0

        self.steps += 1

        if self.steps >= MAX_STEPS and not self.done:
            self.done = True
            reward -= 10.0

        return self.get_state(), reward, self.done
    
class RobotDelivery:
    def __init__(self):
        with Image.open(PROJECT_DIR / "assets" / "robot-delivery.jpg") as source:
            artwork = source.convert("RGB")

        self.window = tk.Tk()
        self.window.title("Robot Delivery - Neon Edition")
        self.window.configure(bg="#07091F")
        self.window.resizable(False, False)

        self.art_width, self.art_height = artwork.size

        # Fit the complete image on laptops as well as larger monitors.
        self.scale = min(
            1.0,
            (self.window.winfo_screenwidth() - 80) / self.art_width,
            (self.window.winfo_screenheight() - 75) / self.art_height,
        )
        display_width = self._px(self.art_width)
        display_height = self._px(self.art_height)
        self.window.geometry(f"{display_width}x{display_height}")

        self.canvas = tk.Canvas(
            self.window,
            width=display_width,
            height=display_height,
            bg="#07091F",
            highlightthickness=0,
            borderwidth=0,
        )
        self.canvas.pack(fill="both", expand=True)

        self.empty_box_photo = self._make_photo(
            artwork.crop((717, 344, 825, 446))
        )

        # Reuse the little robot from the reference itself as a movable sprite.
        robot_face = artwork.crop((830, 850, 928, 948)).convert("RGBA")
        alpha = Image.new("L", robot_face.size, 0)
        ImageDraw.Draw(alpha).ellipse((3, 3, 95, 95), fill=255)
        robot_face.putalpha(alpha)
        self.robot_photo = self._make_photo(robot_face)

        # Clear the painted robot before resizing so only the live sprite moves.
        artwork.paste(artwork.crop((823, 744, 935, 849)), (823, 846))
        self.background_photo = self._make_photo(artwork)
        self.canvas.create_image(0, 0, image=self.background_photo, anchor="nw")


        self.canvas.bind("<Button-1>", self._on_click)
        self.canvas.bind("<Motion>", self._on_motion)

        self.window.bind("<KeyPress>", self.on_key)
        self.canvas.focus_set()

        self.ai_job = None
        self.reset()

    def _px(self, value):
        """Convert artwork coordinates to the actual window size."""
        return round(value * self.scale)

    def _make_photo(self, source):
        width = max(1, self._px(source.width))
        height = max(1, self._px(source.height))
        return ImageTk.PhotoImage(
            source.resize((width, height), Image.Resampling.LANCZOS)
        )

    def _button_at(self, x, y):
        """Hit-test the two buttons painted into the reference artwork."""
        if 352 <= x <= 867 and 993 <= y <= 1081:
            return "new"
        if 333 <= x <= 900 and 1089 <= y <= 1175:
            return "ai"
        return None

    def _on_click(self, event):
        button = self._button_at(event.x / self.scale, event.y / self.scale)
        if button == "new":
            self.reset()
        elif button == "ai":
            self.watch_ai()

    def _on_motion(self, event):
        button = self._button_at(event.x / self.scale, event.y / self.scale)
        self.canvas.configure(cursor="hand2" if button else "")

    def reset(self):
        if self.ai_job is not None:
            self.window.after_cancel(self.ai_job)

        self.ai_job = None
        self.ai_running = False

        # Same rule as the training env and the presentation:
        # the robot starts from a randomly selected free cell.
        self.robot = random.choice(FREE_CELLS)
        self.carrying = False
        self.steps = 0
        self.reward = 0.0
        self.finished = False
        self.message = "Go to the pink BOX!"
        self.draw()

    def on_key(self, event):
        directions = {
            "up": (-1, 0),
            "down": (1, 0),
            "left": (0, -1),
            "right": (0, 1),
            "w": (-1, 0),
            "s": (1, 0),
            "a": (0, -1),
            "d": (0, 1)
        }

        key = event.keysym.lower()

        if key in directions and not self.ai_running:
            dr, dc = directions[key]
            self.move(dr, dc)

    def move(self, dr, dc):
        # One move under the same reward function the DQN trains on
        # (TrainingEnv.step / presentation slide 8):
        # -1 per move, -2 extra for an invalid move, +/-0.5 distance
        # shaping, +20 pickup, +100 delivery, -10 timeout.
        if self.finished:
            return

        r, c = self.robot
        new_position = (r + dr, c + dc)

        self.steps += 1
        reward = -1.0

        if (
            new_position[0] < 0
            or new_position[0] >= SIZE
            or new_position[1] < 0
            or new_position[1] >= SIZE
            or new_position in WALLS
        ):
            reward -= 2.0
            self.message = "Obstacle! Try another direction."

        else:
            target = DELIVERY if self.carrying else PICKUP
            old_distance = abs(r - target[0]) + abs(c - target[1])
            new_distance = (
                abs(new_position[0] - target[0])
                + abs(new_position[1] - target[1])
            )
            reward += 0.5 * (old_distance - new_distance)

            self.robot = new_position
            self.message = "Keep moving!"

            if self.robot == PICKUP and not self.carrying:
                self.carrying = True
                reward += 20.0
                self.message = "Package collected! Go to DROP."

            elif self.robot == DELIVERY and self.carrying:
                reward += 100.0
                self.finished = True
                self.message = (
                    f"SUCCESS! Delivered in {self.steps} steps "
                    f"for {self.reward + reward:g} stars!"
                )

        self.reward += reward

        if self.steps >= MAX_STEPS and not self.finished:
            self.finished = True
            self.reward -= 10.0
            self.message = "GAME OVER! Too many steps. (-10)"

        self.draw()

    def watch_ai(self):
        if self.ai_running:
            return

        model_path = MODEL_PATHS["small"]
        if not model_path.is_file():
            self.message = "Trained model not found!"
            self.draw()
            return

        self.ai_model = DQNNetwork()

        self.ai_model.load_state_dict(
            torch.load(
                model_path,
                map_location="cpu",
                weights_only=True
            )
        )

        self.ai_model.eval()

        self.reset()
        self.ai_running = True
        self.message = "Trained AI is playing!"
        self.draw()

        self.ai_step()

    def ai_step(self):

        self.ai_job = None

        if not self.ai_running or self.finished:
            return

        target = DELIVERY if self.carrying else PICKUP

        state = torch.tensor([
            self.robot[0] / (SIZE - 1),
            self.robot[1] / (SIZE - 1),
            target[0] / (SIZE - 1),
            target[1] / (SIZE - 1),
            float(self.carrying)
        ], dtype=torch.float32)

        with torch.no_grad():
            q_values = self.ai_model(state)
            action = int(torch.argmax(q_values).item())

        dr, dc = TrainingEnv.ACTIONS[action]

        self.move(dr, dc)

        if self.ai_running and not self.finished:
            self.ai_job = self.window.after(
                450, self.ai_step
            )
        else:
            self.ai_running = False

    def draw(self):
        # Only clear the live overlays, never the neon background artwork.
        self.canvas.delete("live")

        if self.carrying:
            # The package should disappear after it has been collected.
            self.canvas.create_image(
                self._px(825), self._px(344),
                image=self.empty_box_photo, anchor="nw", tags="live",
            )

        row, col = self.robot
        robot_x = 346 + 106.2 * col
        robot_y = 395 + 100.5 * row
        self.canvas.create_image(
            self._px(robot_x), self._px(robot_y),
            image=self.robot_photo, anchor="center", tags="live",
        )

        # Replace the painted sample values with the live game counters.
        self.canvas.create_rectangle(
            self._px(370), self._px(247), self._px(552), self._px(295),
            fill="#070B2B", outline="", tags="live",
        )
        self.canvas.create_text(
            self._px(463), self._px(271),
            text=f"Steps: {self.steps} / {MAX_STEPS}",
            font=("Segoe UI", -max(9, self._px(25)), "bold"),
            fill="white", tags="live",
        )

        self.canvas.create_rectangle(
            self._px(685), self._px(246), self._px(1010), self._px(296),
            fill="#080C2D", outline="", tags="live",
        )
        message_size = 22 if len(self.message) <= 31 else 17
        self.canvas.create_text(
            self._px(848), self._px(272),
            text=self.message,
            font=("Segoe UI", -max(8, self._px(message_size)), "bold"),
            fill="#F8E6FF" if self.finished else "#FFF1AA",
            width=self._px(310),
            tags="live",
        )

        self.canvas.create_rectangle(
            self._px(1049), self._px(151), self._px(1165), self._px(196),
            fill="#080A2B", outline="", tags="live",
        )
        self.canvas.create_text(
            self._px(1105), self._px(174),
            text=f"{self.reward:g} ★",
            font=("Segoe UI", -max(10, self._px(30)), "bold"),
            fill="#FFD54F", tags="live",
        )

# DQN Training
def train_dqn(episodes=1000, architecture="small"):

    random.seed(42)
    torch.manual_seed(42)

    env = TrainingEnv()

    if architecture == "small":
        network_class = DQNNetwork
    elif architecture == "deep":
        network_class = DeepDQNNetwork
    else:
        raise ValueError("Unknown architecture")

    model = network_class()
    target_model = network_class()

    target_model.load_state_dict(model.state_dict())
    target_model.eval()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    memory = deque(maxlen=15000)
    batch_size = 64
    gamma = 0.98

    reward_history = []
    success_history = []
    total_steps = 0

    for episode in range(1, episodes + 1):

        state = env.reset()
        done = False
        episode_reward = 0

        epsilon = max(
            0.05,
            1.0 - 0.95 * episode / max(1, episodes * 0.8)
        )

        while not done:

            # Epsilon-Greedy Action Selection
            if random.random() < epsilon:
                action = random.randint(0, 3)
            else:
                with torch.no_grad():
                    q_values = model(state)
                    action = int(torch.argmax(q_values).item())

            next_state, reward, done = env.step(action)

            memory.append((
                state.clone(),
                action,
                reward,
                next_state.clone(),
                done
            ))

            state = next_state
            episode_reward += reward
            total_steps += 1

            # Experience Replay
            if len(memory) >= batch_size and total_steps % 2 == 0:

                batch = random.sample(memory, batch_size)

                states, actions, rewards, next_states, dones = zip(*batch)

                states = torch.stack(states)
                next_states = torch.stack(next_states)

                actions = torch.tensor(actions, dtype=torch.long)
                rewards = torch.tensor(rewards, dtype=torch.float32)
                dones = torch.tensor(dones, dtype=torch.float32)

                predicted_q = model(states).gather(
                    1, actions.unsqueeze(1)
                ).squeeze(1)

                with torch.no_grad():
                    next_q = target_model(next_states).max(1).values
                    target_q = rewards + gamma * (1 - dones) * next_q

                loss = torch.nn.functional.smooth_l1_loss(
                    predicted_q, target_q
                )

                optimizer.zero_grad()
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 5.0
                )

                optimizer.step()

            # Update Target Network
            if total_steps % 250 == 0:
                target_model.load_state_dict(model.state_dict())

        reward_history.append(episode_reward)
        success_history.append(int(env.success))

        if episode % 10 == 0:

            recent_rewards = reward_history[-10:]
            recent_success = success_history[-10:]

            average_reward = sum(recent_rewards) / len(recent_rewards)
            success_rate = 100 * sum(recent_success) / len(recent_success)

            print(
                f"Episode {episode}/{episodes} | "
                f"Reward: {average_reward:.2f} | "
                f"Success: {success_rate:.1f}% | "
                f"Epsilon: {epsilon:.2f}"
            )

    model_path = MODEL_PATHS[architecture]
    torch.save(model.state_dict(), model_path)

    print("\nTraining finished!")
    print(f"Model saved: {model_path}")

    return model, reward_history, success_history


def evaluate_dqn(architecture="small"):

    model = DQNNetwork() if architecture == "small" else DeepDQNNetwork()

    model.load_state_dict(
        torch.load(
            MODEL_PATHS[architecture],
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    env = TrainingEnv()
    wins = 0
    total_steps = 0

    for start in env.free_cells:

        env.reset()
        env.robot = start
        state = env.get_state()

        while not env.done:

            with torch.no_grad():
                q_values = model(state)
                action = int(torch.argmax(q_values).item())

            state, reward, done = env.step(action)

        if env.success:
            wins += 1

        total_steps += env.steps

    total = len(env.free_cells)

    print(f"Successful deliveries: {wins}/{total}")
    print(f"Success rate: {100 * wins / total:.1f}%")
    print(f"Average steps: {total_steps / total:.1f}")

# Training Graphs
def train_and_plot(episodes=1000, architecture="small"):

    import matplotlib.pyplot as plt
    import csv
    from itertools import accumulate

    # Train DQN and collect results
    _, rewards, successes = train_dqn(
        episodes=episodes,
        architecture=architecture,
    )
    episode_numbers = list(range(1, len(rewards) + 1))

    # Cumulative Reward
    cumulative_rewards = list(accumulate(rewards))

    # Moving Average
    def moving_average(values, window=50):
        return [
            sum(values[max(0, i - window + 1):i + 1])
            / min(i + 1, window)
            for i in range(len(values))
        ]

    average_rewards = moving_average(rewards)
    success_rates = [
        value * 100
        for value in moving_average(successes)
    ]

    results_dir = PROJECT_DIR / "results"
    results_dir.mkdir(exist_ok=True)

    # Save episode results as CSV
    csv_path = results_dir / f"{architecture}_dqn_history.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "Episode",
            "Reward",
            "Cumulative Reward",
            "Success"
        ])

        for i in range(len(rewards)):
            writer.writerow([
                episode_numbers[i],
                rewards[i],
                cumulative_rewards[i],
                successes[i]
            ])

    # Create 3 graphs
    fig, axes = plt.subplots(
        3, 1,
        figsize=(10, 11),
        sharex=True
    )

    # Graph 1: Reward per Episode
    axes[0].plot(
        episode_numbers,
        rewards,
        color="#C4B5FD",
        alpha=0.5,
        label="Episode Reward"
    )

    axes[0].plot(
        episode_numbers,
        average_rewards,
        color="#7C3AED",
        linewidth=2,
        label="Moving Average (50 Episodes)"
    )

    axes[0].set_title("Reward per Episode")
    axes[0].set_ylabel("Reward")
    axes[0].legend()

    # Graph 2: Cumulative Reward
    axes[1].plot(
        episode_numbers,
        cumulative_rewards,
        color="#EC4899",
        linewidth=2
    )

    axes[1].set_title("Cumulative Reward")
    axes[1].set_ylabel("Total Reward")

    # Graph 3: Success Rate
    axes[2].plot(
        episode_numbers,
        success_rates,
        color="#10B981",
        linewidth=2
    )

    axes[2].set_title("Success Rate (Last 50 Episodes)")
    axes[2].set_xlabel("Episode")
    axes[2].set_ylabel("Success Rate (%)")
    axes[2].set_ylim(0, 105)

    for ax in axes:
        ax.grid(True, alpha=0.2)

    fig.suptitle(
        f"Robot Delivery - {architecture.title()} DQN Training Results",
        fontsize=15,
        fontweight="bold"
    )

    fig.tight_layout()

    graph_path = results_dir / f"{architecture}_dqn_training.png"

    fig.savefig(
        graph_path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nTraining graphs saved successfully!")
    print("Graph:", graph_path)
    print("CSV:", csv_path)

def main():
    parser = argparse.ArgumentParser(description="Robot Delivery")
    commands = parser.add_subparsers(dest="command")

    train = commands.add_parser("train", help="Train a DQN and save its results")
    train.add_argument("architecture", choices=MODEL_PATHS)
    train.add_argument("--episodes", type=int, default=1000)

    evaluate = commands.add_parser("evaluate", help="Evaluate a saved DQN")
    evaluate.add_argument("architecture", choices=MODEL_PATHS)

    args = parser.parse_args()
    if args.command == "train":
        if args.episodes < 1:
            train.error("--episodes must be at least 1")
        train_and_plot(args.episodes, args.architecture)
    elif args.command == "evaluate":
        evaluate_dqn(args.architecture)
    else:
        game = RobotDelivery()
        game.window.mainloop()


if __name__ == "__main__":
    main()
