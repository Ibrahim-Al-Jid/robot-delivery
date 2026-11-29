# Robot Delivery DQN

A 6x6 grid-world game where a robot picks up a package and delivers it, plus two Deep Q-Network agents trained to play it. Built with Python, Tkinter and PyTorch.

## How it works

- The robot starts in a random free cell on a 6x6 grid.
- Guide it to the pink **BOX** to pick up the package, then carry it to the green **DROP** cell to deliver it.
- Dark striped cells are walls and block movement.
- An episode ends on delivery or after 70 steps.
- The learning agent sees a 5-value state: the robot's row and column, the current target's row and column (normalized), and a carrying flag. It has 4 actions: up, down, left, right.

## Rewards

Manual play and the training environment use the same reward function:

| Reward | Event |
| --- | --- |
| -1 | Every move |
| -2 | Extra penalty for an invalid move (wall or edge) |
| +/-0.5 | Per Manhattan-distance unit closer to or farther from the current target |
| +20 | Successful package pickup |
| +100 | Successful final delivery |
| -10 | Timeout after 70 steps |

The best possible game from the farthest start is worth about 112.5 points: the score includes the pickup bonus, step costs and distance shaping, not only the +100 delivery bonus.

## Features

- Manual play with the arrow keys or WASD.
- **Watch Trained AI** mode runs the included Small DQN weights inside the game.
- DQN training with experience replay, a target network (synced every 250 steps), Adam, Smooth L1 loss and gradient clipping.
- Two network architectures compared on the same environment (see below).
- Training history saved to CSV and charts saved as PNG.

## Run the game (Windows, PowerShell)

Open PowerShell in the repository root (the folder that contains `src`), then run:

```powershell
py -m pip install -r requirements.txt
py src\robot_delivery.py
```

On Linux, install Tkinter first (for example `sudo apt install python3-tk`), then run the same commands with `python3`.

## Train and evaluate

```powershell
py src\robot_delivery.py train small
py src\robot_delivery.py train deep
py src\robot_delivery.py evaluate small
py src\robot_delivery.py evaluate deep
py src\compare_models.py
```

`train` runs 1000 episodes and saves the weights to `models/` and the history to `results/`. `evaluate` plays 28 episodes with the saved weights. `compare_models.py` builds the comparison chart from the CSV histories.

## Docker (training and evaluation, no window)

The game window needs a display, so run the game with the commands above. Training, evaluation and the comparison chart run headless in Docker:

```powershell
docker build -t robot-delivery-dqn .
docker run --rm robot-delivery-dqn evaluate small
docker run --rm robot-delivery-dqn evaluate deep
docker run --rm -v ${PWD}/results:/app/results --entrypoint python robot-delivery-dqn src/compare_models.py
```

## Results

Both models were trained for 1000 episodes and evaluated on 28 episodes:

| Model | Architecture | Successful deliveries | Average steps | Total training reward |
| --- | --- | --- | --- | --- |
| Small DQN | 5-64-64-4 | 28/28 (100%) | 15.2 | 48,609.5 |
| Deep DQN | 5-64-64-32-4 | 28/28 (100%) | 15.2 | 51,673.5 |

Charts and full training histories are in `results/`.

## The two models

- **Small DQN**: two hidden layers of 64 units (5-64-64-4).
- **Deep DQN**: three hidden layers of 64, 64 and 32 units (5-64-64-32-4).

Both learn a policy that delivers on every evaluation episode; the Deep DQN finishes training with a slightly higher cumulative reward.

## Repository layout

```text
src/                  robot_delivery.py (game, training, evaluation), compare_models.py
models/               small_dqn.pth, deep_dqn.pth (trained weights)
results/              training histories (CSV) and charts (PNG)
assets/               robot-delivery.jpg (game artwork)
docs/presentation/    robot-delivery-intro.pptx
docs/assignment/      Reinforcement-Learning_Assignment-4.pdf
```
