# Robot Delivery

Open PowerShell in the repository root (the folder that contains `src`). With Python for Windows installed, run:

```powershell
py -m pip install -r requirements.txt
py src\robot_delivery.py
```

(On Linux, also install Tkinter first, e.g. `sudo apt install python3-tk`.)

Use the arrow keys or WASD to guide the robot from its random start cell to the pink **BOX**, then to the green **DROP**. Walls (the dark striped cells) block movement. Select **New Game** to reset or **Watch Trained AI** to watch the included Small DQN play.

## Scoring

Manual play and the training environment use the same reward function:

| Reward | Event |
| --- | --- |
| -1 | Every move |
| -2 | Extra penalty for an invalid move (wall or edge) |
| +/-0.5 | Per Manhattan-distance unit closer to / farther from the current target |
| +20 | Successful package pickup |
| +100 | Successful final delivery |
| -10 | Timeout after 70 steps |

So the best possible game from the farthest start is worth about 112.5 stars; the score is not just the +100 delivery bonus, it includes the pickup bonus, the step costs and the distance shaping.

## DQN experiments

```powershell
py src\robot_delivery.py train small
py src\robot_delivery.py train deep
py src\robot_delivery.py evaluate small
py src\robot_delivery.py evaluate deep
py src\compare_models.py
```

## Docker (training and evaluation, no window)

The game window needs a display, so run the game with the PowerShell commands above. Training, evaluation and the comparison chart run fine in Docker:

```powershell
docker build -t robot-delivery .
docker run --rm robot-delivery evaluate small
docker run --rm robot-delivery evaluate deep
docker run --rm -v ${PWD}/results:/app/results --entrypoint python robot-delivery src/compare_models.py
```

## Repository layout

```text
src/                  robot_delivery.py (game, training, evaluation), compare_models.py
models/               small_dqn.pth, deep_dqn.pth (trained weights)
results/              training histories (CSV) and charts (PNG)
assets/               robot-delivery.jpg (game image)
docs/presentation/    robot-delivery-intro.pptx
docs/assignment/      Reinforcement-Learning_Assignment-4.pdf
```

---

# روبوت ديليفري

افتح PowerShell جوه فولدر الـ repo الرئيسي (اللي فيه `src`)، ومع بايثون للويندوز شغّل:

```powershell
py -m pip install -r requirements.txt
py src\robot_delivery.py
```

حرّك الروبوت بالأسهم أو WASD من خلية البداية العشوائية لحد الـ **BOX** الوردي، وبعدين للـ **DROP** الأخضر. الحيطان (الخلايا الغامقة المخططة) بتمنع الحركة. زرار **New Game** بيعيد اللعبة، و**Watch Trained AI** بيشغّل الموديل المتدرب.

نظام النقاط: كل حركة ‎-1‎، الحركة الغلط ‎-2‎ إضافية، ‎+/-0.5‎ حسب القرب أو البعد عن الهدف، ‎+20‎ عند استلام الطرد، ‎+100‎ عند التسليم، و‎-10‎ لو خلّصت الـ 70 خطوة. يعني أعلى سكور ممكن حوالي 112.5 مش 100 بالظبط.

الفولدرات: `src` للكود، `models` للموديلات المتدربة، `results` للنتايج والرسومات، `assets` للصورة، `docs` للعرض والملف بتاع الواجب. أوامر التدريب والتقييم وDocker في النسخة الإنجليزية فوق.
