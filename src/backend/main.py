import asyncio
import base64
import json
import os
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

SEQUENCE_LENGTH = 10
FEATURE_DIM = 201
STABLE_COUNT = 3

app = FastAPI()

class SignModel:
    def __init__(self, model_dir: Path):
        import mediapipe as mp
        from tensorflow.keras.models import load_model

        self.holistic = mp.solutions.holistic.Holistic(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            static_image_mode=False,
        )
        self.model = load_model(model_dir / "LSTM-Mediapipe.keras")
        self.classes = list(np.load(model_dir / "classes.npy", allow_pickle=True))
        print("Loaded classes:", self.classes)

    def resize_scale(self, img, scale=30):
        w = int(img.shape[1] * scale / 100)
        h = int(img.shape[0] * scale / 100)
        return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)

    def extract_features(self, frame):
        frame = self.resize_scale(frame)
        results = self.holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        def hand(side):
            lm = getattr(results, side)
            if lm:
                return [c for pt in lm.landmark for c in (pt.x, pt.y, pt.z)]
            return [0.0] * 63

        if results.pose_landmarks:
            pose = [
                c
                for pt in results.pose_landmarks.landmark[:25]
                for c in (pt.x, pt.y, pt.z)
            ]
            pose += [0.0] * (75 - len(pose))
        else:
            pose = [0.0] * 75

        rh = hand("right_hand_landmarks")
        lh = hand("left_hand_landmarks")
        ps = pose

        nose_x, nose_y, nose_z = ps[0], ps[1], ps[2]
        sw = abs(ps[33] - ps[36]) if ps[33] != ps[36] else 1.0

        all_coords = rh + lh + ps
        norm = []
        for i in range(0, len(all_coords), 3):
            x, y, z = all_coords[i], all_coords[i + 1], all_coords[i + 2]
            if x == 0 and y == 0 and z == 0:
                norm += [0.0, 0.0, 0.0]
            else:
                norm += [(x - nose_x) / sw, (y - nose_y) / sw, (z - nose_z) / sw]
        return norm

    def hands_detected(self, frame):
        results = self.holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        return bool(results.right_hand_landmarks or results.left_hand_landmarks)


sign_model = SignModel(MODELS_DIR)


@app.get("/")
async def index():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket):
    await websocket.accept()
    buffer = deque(maxlen=SEQUENCE_LENGTH)
    last_reported = None
    streak = 0
    prediction_count = 0

    try:
        while True:
            raw = await websocket.receive_bytes()
            frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue

            features = sign_model.extract_features(frame)
            buffer.append(features)

            if len(buffer) < SEQUENCE_LENGTH:
                continue

            prediction_count += 1
            x = np.array(buffer).reshape(1, SEQUENCE_LENGTH, FEATURE_DIM)
            probs = sign_model.model.predict(x, verbose=0)[0]
            idx = int(np.argmax(probs))
            word = sign_model.classes[idx]
            conf = float(probs[idx])

            if word == last_reported:
                streak += 1
            else:
                streak = 0

            should_send = (
                (streak >= STABLE_COUNT - 1)
                or (prediction_count % 5 == 0)
            )
            last_reported = word

            if should_send:
                await websocket.send_text(
                    json.dumps(
                        {
                            "word": word,
                            "confidence": round(conf, 3),
                            "buffer": len(buffer),
                        }
                    )
                )
    except WebSocketDisconnect:
        pass


app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")