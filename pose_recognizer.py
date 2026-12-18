import cv2
import json
import joblib
import mediapipe as mp
import numpy as np


class PoseRecognizer:

    def __init__(self):

        print("Loading Pose Classifier...")

        self.model = joblib.load("pose_classifier.pkl")

        with open("pose_labels.json") as f:
            self.labels = json.load(f)

        self.mp_pose = mp.solutions.pose

        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        print("Pose Classifier Ready!")

    def recognize(self, frame):

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        result = self.pose.process(rgb)

        if result.pose_landmarks is None:
            return "No Pose"

        features = []

        for landmark in result.pose_landmarks.landmark:

            features.append(landmark.x)
            features.append(landmark.y)
            features.append(landmark.z)

        features = np.array(features).reshape(1, -1)

        prediction = self.model.predict(features)[0]

        probability = np.max(self.model.predict_proba(features))

        return f"{prediction} ({probability:.2f})"