import cv2
import mediapipe as mp
import os  
import json 

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1)

IMAGE_DATA_PATH = "mudra_images"
gesture_data = {}
print("Starting blueprint creation process...")

for folder_name, _, file_list in os.walk(IMAGE_DATA_PATH):
    mudra_name = os.path.basename(folder_name)

    if mudra_name == IMAGE_DATA_PATH:
        continue
    
    print(f"Processing mudra: {mudra_name}")
    gesture_data[mudra_name] = []

    for file_name in file_list:
        image_path = os.path.join(folder_name, file_name)
        image = cv2.imread(image_path)
        if image is None:
            print(f"  Could not read image: {file_name}")
            continue
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = hands.process(image_rgb)
    
        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            landmark_list = []
            for landmark in hand_landmarks.landmark:
                landmark_list.append([landmark.x, landmark.y, landmark.z])
            gesture_data[mudra_name].append(landmark_list)
            print(f"  Successfully created blueprint from: {file_name}")
        else:
            print(f"  No hand found in: {file_name}")
with open("gesture_data.json", "w") as f:
    json.dump(gesture_data, f)

print("\nBlueprint creation complete!")
print("All gesture data has been saved to gesture_data.json")