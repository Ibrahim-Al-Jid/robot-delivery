FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY models ./models
COPY assets ./assets
COPY results ./results
# No Tkinter here: the game window runs natively; this image is for train/evaluate/compare.
ENTRYPOINT ["python", "src/robot_delivery.py"]
