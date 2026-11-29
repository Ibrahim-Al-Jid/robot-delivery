# Robot Delivery

Extract the ZIP and open PowerShell in the `robot delivery` folder. With Python for Windows installed, run:

```powershell
py -m pip install -r requirements.txt
py robot_delivery.py
```

Use the arrow keys or WASD to guide the robot to the pink **BOX**, then to the green **DROP**. Select **New Game** to reset or **Watch Trained AI** to watch the included Small DQN play.

## DQN experiments

```powershell
py robot_delivery.py evaluate small
py robot_delivery.py evaluate deep
py compare_models.py
```

The `results` folder contains the training histories and charts. The `presentation` folder contains the slides.

To train again, run `py robot_delivery.py train small --episodes 1000` or use `deep` for the second model. Training replaces that model's saved weights, history, and training chart.
