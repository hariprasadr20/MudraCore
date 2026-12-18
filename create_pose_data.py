import os
import cv2
import pandas as pd
import mediapipe as mp

# -------------------------
# Dataset Location
# -------------------------

DATASET_PATH = "dance_pose_images"

OUTPUT_CSV = "pose_dataset.csv"

# -------------------------
# MediaPipe Pose
# -------------------------

mp_pose = mp.solutions.pose

pose = mp_pose.Pose(
    static_image_mode=True,
    model_complexity=2,
    min_detection_confidence=0.5
)

# -------------------------
# CSV Header
# -------------------------

header = ["label"]

for i in range(33):
    header.extend([
        f"x{i}",
        f"y{i}",
        f"z{i}"
    ])

rows = []

# -------------------------
# Read Dataset
# -------------------------

print("Scanning dataset...")

for label in sorted(os.listdir(DATASET_PATH)):

    folder = os.path.join(DATASET_PATH, label)

    if not os.path.isdir(folder):
        continue

    print(f"\nProcessing {label}")

    count = 0

    for image_name in os.listdir(folder):

        image_path = os.path.join(folder, image_name)

        image = cv2.imread(image_path)

        if image is None:
            continue

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        result = pose.process(rgb)

        if result.pose_landmarks is None:
            continue

        row = [label]

        for landmark in result.pose_landmarks.landmark:

            row.append(landmark.x)
            row.append(landmark.y)
            row.append(landmark.z)

        rows.append(row)

        count += 1

    print(f"Saved {count} landmarks")

# -------------------------
# Save CSV
# -------------------------

df = pd.DataFrame(rows, columns=header)

df.to_csv(OUTPUT_CSV, index=False)

print("\n===================================")
print("Dataset Created Successfully")
print("Samples :", len(df))
print("Saved :", OUTPUT_CSV)
print("===================================")