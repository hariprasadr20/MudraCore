import cv2
import mediapipe as mp
import subprocess
import sys


from gesture_recognizer import GestureRecognizer
from pose_recognizer import PoseRecognizer


# ============================================================
# START MUDRA + DANCE MODE
# ============================================================

def run_mudra_dance_mode():

    print("\nStarting Mudra + Dance Recognition...")

    # --------------------------------------------------------
    # Initialize Recognizers
    # --------------------------------------------------------

    gesture_recognizer = GestureRecognizer()

    pose_recognizer = PoseRecognizer()


    # --------------------------------------------------------
    # MediaPipe Hands
    # --------------------------------------------------------

    mp_hands = mp.solutions.hands

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.7
    )


    mp_drawing = mp.solutions.drawing_utils


    # --------------------------------------------------------
    # Webcam
    # --------------------------------------------------------

    cap = cv2.VideoCapture(0)


    while cap.isOpened():

        success, frame = cap.read()


        if not success:

            print(
                "Ignoring empty camera frame."
            )

            continue


        # ----------------------------------------------------
        # Mirror Camera
        # ----------------------------------------------------

        frame = cv2.flip(
            frame,
            1
        )


        # ----------------------------------------------------
        # Dance Pose Recognition
        # ----------------------------------------------------

        dance_pose = pose_recognizer.recognize(
            frame
        )


        # ----------------------------------------------------
        # Hand Recognition
        # ----------------------------------------------------

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )


        results = hands.process(
            rgb
        )


        display = frame.copy()


        # ----------------------------------------------------
        # Recognize Mudras
        # ----------------------------------------------------

        if results.multi_hand_landmarks:

            for hand_landmarks in (
                results.multi_hand_landmarks
            ):

                gesture = (
                    gesture_recognizer.recognize(
                        hand_landmarks
                    )
                )


                # Draw hand landmarks

                mp_drawing.draw_landmarks(
                    display,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )


                # Position of label

                x = int(
                    hand_landmarks.landmark[0].x
                    * display.shape[1]
                )

                y = int(
                    hand_landmarks.landmark[0].y
                    * display.shape[0]
                )


                # Display Mudra name

                cv2.putText(
                    display,
                    gesture,
                    (
                        x,
                        y - 10
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 0),
                    2
                )


        # ----------------------------------------------------
        # Display Dance Pose
        # ----------------------------------------------------

        cv2.putText(
            display,
            f"Dance Pose : {dance_pose}",
            (
                20,
                40
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 0, 0),
            2
        )


        # ----------------------------------------------------
        # Mode Information
        # ----------------------------------------------------

        cv2.putText(
            display,
            "MUDRACORE - MUDRA + DANCE MODE",
            (
                20,
                75
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )


        cv2.putText(
            display,
            "ESC = Main Menu",
            (
                20,
                display.shape[0] - 20
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )


        # ----------------------------------------------------
        # Show
        # ----------------------------------------------------

        cv2.imshow(
            "MudraCore",
            display
        )


        # ----------------------------------------------------
        # ESC = Return to Main Menu
        # ----------------------------------------------------

        key = cv2.waitKey(5) & 0xFF


        if key == 27:

            break


    # --------------------------------------------------------
    # Cleanup
    # --------------------------------------------------------

    cap.release()

    cv2.destroyAllWindows()

    print("\nReturned to Main Menu.")


# ============================================================
# START BOOK MODE
# ============================================================

def run_book_mode():

    print("\nStarting Book Mode...")

    print(
        "Book Mode will open in a separate window."
    )


    try:

        subprocess.run(
            [
                sys.executable,
                "book_app.py"
            ]
        )


    except Exception as e:

        print(
            "\nCould not start Book Mode."
        )

        print(
            f"Error: {e}"
        )


    cv2.destroyAllWindows()

    print(
        "\nReturned to Main Menu."
    )


# ============================================================
# MAIN MENU
# ============================================================

def main_menu():

    while True:

        print("\n")
        print("==========================================")
        print("              MUDRACORE")
        print("==========================================")
        print()
        print("1. Mudra + Dance Recognition")
        print("2. Book Mode")
        print("3. Exit")
        print()
        print("==========================================")


        choice = input(
            "Select Mode: "
        ).strip()


        # ----------------------------------------------------
        # MUDRA + DANCE
        # ----------------------------------------------------

        if choice == "1":

            run_mudra_dance_mode()


        # ----------------------------------------------------
        # BOOK MODE
        # ----------------------------------------------------

        elif choice == "2":

            run_book_mode()


        # ----------------------------------------------------
        # EXIT
        # ----------------------------------------------------

        elif choice == "3":

            print(
                "\nThank you for using MudraCore!"
            )

            break


        # ----------------------------------------------------
        # INVALID
        # ----------------------------------------------------

        else:

            print(
                "\nInvalid choice."
            )

            print(
                "Please select 1, 2, or 3."
            )


# ============================================================
# PROGRAM START
# ============================================================

if __name__ == "__main__":

    main_menu()