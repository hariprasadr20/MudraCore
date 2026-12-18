import json
import numpy as np
class GestureRecognizer:
    def __init__(self, gesture_data_path="gesture_data.json"):
        """
        When we create a GestureRecognizer, it will automatically load our
        blueprint data from the file.
        """
        print("Initializing Gesture Recognizer...")
        with open(gesture_data_path, "r") as f:
            self.gesture_data = json.load(f)
        print("Gesture data loaded successfully!")

    def recognize(self, hand_landmarks):
        """
        This is the main function. It takes the live hand landmarks from the webcam
        and returns the name of the recognized mudra.
        """
        if hand_landmarks is None:
            return "No Hand"

        live_landmarks_list = []
        for landmark in hand_landmarks.landmark:
            live_landmarks_list.append([landmark.x, landmark.y, landmark.z])
        
        live_landmarks_np = np.array(live_landmarks_list)
        best_match_label = "Unknown"
        min_total_distance = float('inf')

        for mudra_name, blueprint_sets in self.gesture_data.items():
            for blueprint_landmarks_list in blueprint_sets:
                blueprint_landmarks_np = np.array(blueprint_landmarks_list)

                distance = np.linalg.norm(live_landmarks_np - blueprint_landmarks_np)
                if distance < min_total_distance:
                    min_total_distance = distance
                    best_match_label = mudra_name
        return best_match_label