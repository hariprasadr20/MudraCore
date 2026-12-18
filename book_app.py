import cv2
import numpy as np

from cvzone.HandTrackingModule import HandDetector
from book_manager import BookManager


# ============================================================
# SETTINGS
# ============================================================

WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720

# Width reserved for the right-side control panel
SIDE_PANEL_WIDTH = 300

# Space available for PDF
PDF_AREA_WIDTH = WINDOW_WIDTH - SIDE_PANEL_WIDTH
PDF_AREA_HEIGHT = WINDOW_HEIGHT

# Camera preview
CAMERA_WIDTH = 280
CAMERA_HEIGHT = 158

# Page flip cooldown
GESTURE_DELAY = 20


# ============================================================
# BOOK
# ============================================================

book_manager = BookManager("books")

books = book_manager.get_books()

if not books:
    print("No PDF books found in the books folder.")
    print("Please place a PDF inside the books folder.")
    exit()


print("\nAvailable Books:")

for i, book in enumerate(books):
    print(f"{i + 1}. {book}")


while True:

    try:

        choice = int(input("\nSelect book number: "))

        if 1 <= choice <= len(books):
            break

        print("Invalid choice.")

    except ValueError:

        print("Please enter a number.")


selected_book = books[choice - 1]


if not book_manager.open_book(selected_book):

    print("Could not open book.")
    exit()


print(f"\nOpened: {selected_book}")
print(f"Total Pages: {book_manager.get_total_pages()}")


# ============================================================
# CAMERA
# ============================================================

cap = cv2.VideoCapture(0)

cap.set(3, WINDOW_WIDTH)
cap.set(4, WINDOW_HEIGHT)


# ============================================================
# HAND DETECTOR
# ============================================================

detector = HandDetector(
    detectionCon=0.8,
    maxHands=2
)


# ============================================================
# ANNOTATIONS
# ============================================================

# Stores completed strokes separately for every PDF page.

page_annotations = {}

# Stroke currently being written

current_stroke = []


# ============================================================
# GESTURE CONTROL
# ============================================================

gesture_locked = False
gesture_cooldown = 0


# ============================================================
# PDF DISPLAY INFORMATION
# ============================================================

# These values are updated every frame depending on
# the size of the current PDF page.

display_x = 0
display_y = 0

display_width = 0
display_height = 0


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def save_current_stroke():

    """
    Save the currently active writing stroke
    to the current PDF page.
    """

    global current_stroke

    if len(current_stroke) >= 2:

        page_number = book_manager.get_page_number()

        if page_number not in page_annotations:

            page_annotations[page_number] = []

        page_annotations[page_number].append(
            current_stroke.copy()
        )

    current_stroke = []


# ------------------------------------------------------------

def erase_last_stroke():

    """
    Erase the most recently completed stroke
    from the current page.
    """

    page_number = book_manager.get_page_number()

    if page_number in page_annotations:

        if len(page_annotations[page_number]) > 0:

            page_annotations[page_number].pop()

            print(
                f"Erased last stroke from page {page_number}"
            )


# ------------------------------------------------------------

def fit_page_to_area(page_image):

    """
    Resize the PDF page so that the COMPLETE page
    fits inside the available PDF area.

    The original aspect ratio is preserved.
    """

    global display_x
    global display_y
    global display_width
    global display_height

    page_height, page_width = page_image.shape[:2]

    # Calculate scale factors

    scale_x = PDF_AREA_WIDTH / page_width
    scale_y = PDF_AREA_HEIGHT / page_height

    # Use the smaller scale so the entire page fits

    scale = min(scale_x, scale_y)

    display_width = int(page_width * scale)
    display_height = int(page_height * scale)

    # Resize page

    resized_page = cv2.resize(
        page_image,
        (display_width, display_height),
        interpolation=cv2.INTER_AREA
    )

    # Center page inside PDF area

    display_x = (PDF_AREA_WIDTH - display_width) // 2
    display_y = (PDF_AREA_HEIGHT - display_height) // 2

    return resized_page


# ------------------------------------------------------------

def camera_to_page(index_point, original_page):

    """
    Convert camera coordinates to ORIGINAL PDF coordinates.

    The PDF is displayed smaller/centered, so we first map
    the camera point to the displayed PDF and then convert
    it back to original PDF coordinates.
    """

    page_height, page_width = original_page.shape[:2]

    camera_x, camera_y = index_point

    # Map camera coordinates to displayed PDF coordinates

    page_display_x = int(
        np.interp(
            camera_x,
            [0, WINDOW_WIDTH],
            [display_x, display_x + display_width]
        )
    )

    page_display_y = int(
        np.interp(
            camera_y,
            [0, WINDOW_HEIGHT],
            [display_y, display_y + display_height]
        )
    )

    # Convert displayed coordinates to original PDF coordinates

    original_x = int(
        (page_display_x - display_x)
        * page_width
        / display_width
    )

    original_y = int(
        (page_display_y - display_y)
        * page_height
        / display_height
    )

    # Keep coordinates inside page

    original_x = max(
        0,
        min(page_width - 1, original_x)
    )

    original_y = max(
        0,
        min(page_height - 1, original_y)
    )

    return original_x, original_y


# ------------------------------------------------------------

def original_to_display(point):

    """
    Convert an ORIGINAL PDF coordinate to the
    currently displayed/resized PDF coordinate.
    """

    x, y = point

    display_point_x = int(
        display_x + (x * display_width / original_page_width)
    )

    display_point_y = int(
        display_y + (y * display_height / original_page_height)
    )

    return display_point_x, display_point_y


# ------------------------------------------------------------

def draw_annotations(canvas):

    """
    Draw saved annotations onto the fitted PDF display.
    """

    page_number = book_manager.get_page_number()

    if page_number not in page_annotations:
        return

    for stroke in page_annotations[page_number]:

        if len(stroke) < 2:
            continue

        for i in range(1, len(stroke)):

            p1 = stroke[i - 1]
            p2 = stroke[i]

            x1, y1 = original_to_display(p1)
            x2, y2 = original_to_display(p2)

            cv2.line(
                canvas,
                (x1, y1),
                (x2, y2),
                (0, 0, 255),
                5
            )


# ------------------------------------------------------------

def draw_current_stroke(canvas):

    """
    Draw the stroke currently being written.
    """

    if len(current_stroke) < 2:
        return

    for i in range(1, len(current_stroke)):

        p1 = current_stroke[i - 1]
        p2 = current_stroke[i]

        x1, y1 = original_to_display(p1)
        x2, y2 = original_to_display(p2)

        cv2.line(
            canvas,
            (x1, y1),
            (x2, y2),
            (0, 0, 255),
            5
        )


# ============================================================
# MAIN LOOP
# ============================================================

while cap.isOpened():

    success, frame = cap.read()

    if not success:

        print("Ignoring empty camera frame.")
        continue


    # --------------------------------------------------------
    # MIRROR CAMERA
    # --------------------------------------------------------

    frame = cv2.flip(frame, 1)


    # --------------------------------------------------------
    # GET CURRENT PDF PAGE
    # --------------------------------------------------------

    original_page = book_manager.get_current_page()

    if original_page is None:
        continue


    # Save dimensions for coordinate conversion

    original_page_height, original_page_width = (
        original_page.shape[:2]
    )


    # --------------------------------------------------------
    # CREATE FITTED PDF
    # --------------------------------------------------------

    fitted_page = fit_page_to_area(
        original_page
    )


    # --------------------------------------------------------
    # CREATE FULL WINDOW
    # --------------------------------------------------------

    display = np.zeros(
        (
            WINDOW_HEIGHT,
            WINDOW_WIDTH,
            3
        ),
        dtype=np.uint8
    )


    # --------------------------------------------------------
    # PLACE FITTED PDF INTO MAIN AREA
    # --------------------------------------------------------

    display[
        display_y:
        display_y + display_height,

        display_x:
        display_x + display_width
    ] = fitted_page


    # --------------------------------------------------------
    # UPDATE GESTURE COOLDOWN
    # --------------------------------------------------------

    if gesture_cooldown > 0:

        gesture_cooldown -= 1


    if gesture_cooldown == 0:

        gesture_locked = False


    # --------------------------------------------------------
    # DETECT HANDS
    # --------------------------------------------------------

    hands, frame = detector.findHands(
        frame,
        draw=True,
        flipType=True
    )


    # --------------------------------------------------------
    # DEFAULT GESTURE
    # --------------------------------------------------------

    gesture_name = "No Gesture"


    # ========================================================
    # PROCESS HAND
    # ========================================================

    if hands:

        # First detected hand controls Book Mode

        hand = hands[0]

        fingers = detector.fingersUp(hand)

        hand_type = hand["type"]

        lmList = hand["lmList"]


        # Index finger position

        index_finger = (
            lmList[8][0],
            lmList[8][1]
        )


        # ----------------------------------------------------
        # DEBUG INFORMATION
        # ----------------------------------------------------

        cv2.putText(
            frame,
            f"Hand: {hand_type}",
            (20, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Fingers: {fingers}",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2
        )


        # ====================================================
        # THUMB ONLY
        # PREVIOUS PAGE
        # ====================================================

        if fingers == [1, 0, 0, 0, 0]:

            gesture_name = "PREVIOUS PAGE"


            if not gesture_locked:

                save_current_stroke()

                book_manager.previous_page()

                gesture_locked = True

                gesture_cooldown = GESTURE_DELAY


        # ====================================================
        # PINKY ONLY
        # NEXT PAGE
        # ====================================================

        elif fingers == [0, 0, 0, 0, 1]:

            gesture_name = "NEXT PAGE"


            if not gesture_locked:

                save_current_stroke()

                book_manager.next_page()

                gesture_locked = True

                gesture_cooldown = GESTURE_DELAY


        # ====================================================
        # INDEX + MIDDLE
        # POINTER
        # ====================================================

        elif fingers == [0, 1, 1, 0, 0]:

            gesture_name = "POINTER"

            save_current_stroke()


            page_point = camera_to_page(
                index_finger,
                original_page
            )


            pointer_x, pointer_y = original_to_display(
                page_point
            )


            cv2.circle(
                display,
                (pointer_x, pointer_y),
                15,
                (0, 0, 255),
                cv2.FILLED
            )


        # ====================================================
        # INDEX ONLY
        # WRITE
        # ====================================================

        elif fingers == [0, 1, 0, 0, 0]:

            gesture_name = "WRITE"


            page_point = camera_to_page(
                index_finger,
                original_page
            )


            # Start new stroke

            if len(current_stroke) == 0:

                current_stroke.append(
                    page_point
                )


            # Continue existing stroke

            else:

                current_stroke.append(
                    page_point
                )


        # ====================================================
        # INDEX + MIDDLE + RING
        # ERASE LAST STROKE
        # ====================================================

        elif fingers == [0, 1, 1, 1, 0]:

            gesture_name = "ERASE"


            save_current_stroke()

            erase_last_stroke()


        # ====================================================
        # UNKNOWN / NO ACTION
        # ====================================================

        else:

            gesture_name = "NO ACTION"

            save_current_stroke()

            gesture_locked = False


    # ========================================================
    # NO HAND
    # ========================================================

    else:

        save_current_stroke()

        gesture_locked = False


    # ========================================================
    # DRAW SAVED ANNOTATIONS
    # ========================================================

    draw_annotations(display)


    # ========================================================
    # DRAW CURRENT STROKE
    # ========================================================

    draw_current_stroke(display)


    # ========================================================
    # PAGE NUMBER
    # ========================================================

    page_number = book_manager.get_page_number()

    total_pages = book_manager.get_total_pages()


    cv2.putText(
        display,
        f"Page {page_number} / {total_pages}",
        (
            20,
            WINDOW_HEIGHT - 25
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 0, 0),
        3
    )


    # ========================================================
    # RIGHT CONTROL PANEL
    # ========================================================

    panel_x = PDF_AREA_WIDTH


    # Panel separator

    cv2.line(
        display,
        (panel_x, 0),
        (panel_x, WINDOW_HEIGHT),
        (150, 150, 150),
        2
    )


    # --------------------------------------------------------
    # PANEL TITLE
    # --------------------------------------------------------

    cv2.putText(
        display,
        "MUDRACORE",
        (
            panel_x + 35,
            35
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2
    )


    cv2.putText(
        display,
        "BOOK MODE",
        (
            panel_x + 45,
            65
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (200, 200, 200),
        2
    )


    # --------------------------------------------------------
    # CAMERA PREVIEW
    # --------------------------------------------------------

    camera_x = panel_x + 10
    camera_y = 90


    small_camera = cv2.resize(
        frame,
        (
            CAMERA_WIDTH,
            CAMERA_HEIGHT
        )
    )


    # Make sure camera fits panel

    display[
        camera_y:
        camera_y + CAMERA_HEIGHT,

        camera_x:
        camera_x + CAMERA_WIDTH
    ] = small_camera


    # Camera border

    cv2.rectangle(
        display,
        (
            camera_x,
            camera_y
        ),
        (
            camera_x + CAMERA_WIDTH,
            camera_y + CAMERA_HEIGHT
        ),
        (255, 255, 255),
        2
    )


    cv2.putText(
        display,
        "CAMERA",
        (
            camera_x + 90,
            camera_y + CAMERA_HEIGHT + 25
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (200, 200, 200),
        2
    )


    # --------------------------------------------------------
    # HAND INFORMATION
    # --------------------------------------------------------

    info_y = 320


    if hands:

        cv2.putText(
            display,
            f"Hand: {hand_type}",
            (
                panel_x + 20,
                info_y
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )


        cv2.putText(
            display,
            f"Fingers: {fingers}",
            (
                panel_x + 20,
                info_y + 30
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

    else:

        cv2.putText(
            display,
            "Hand: Not detected",
            (
                panel_x + 20,
                info_y
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (200, 200, 200),
            2
        )


    # --------------------------------------------------------
    # CURRENT GESTURE
    # --------------------------------------------------------

    cv2.putText(
        display,
        "GESTURE",
        (
            panel_x + 20,
            405
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (200, 200, 200),
        2
    )


    cv2.putText(
        display,
        gesture_name,
        (
            panel_x + 20,
            440
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    # --------------------------------------------------------
    # PAGE INFORMATION
    # --------------------------------------------------------

    cv2.putText(
        display,
        "PAGE",
        (
            panel_x + 20,
            500
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (200, 200, 200),
        2
    )


    cv2.putText(
        display,
        f"{page_number} / {total_pages}",
        (
            panel_x + 20,
            535
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        2
    )


    # --------------------------------------------------------
    # CONTROLS
    # --------------------------------------------------------

    cv2.putText(
        display,
        "CONTROLS",
        (
            panel_x + 20,
            590
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (200, 200, 200),
        2
    )


    cv2.putText(
        display,
        "A  Previous",
        (
            panel_x + 20,
            620
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 220, 220),
        1
    )


    cv2.putText(
        display,
        "D  Next",
        (
            panel_x + 20,
            645
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 220, 220),
        1
    )


    cv2.putText(
        display,
        "Q  Quit",
        (
            panel_x + 20,
            670
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 220, 220),
        1
    )


    # ========================================================
    # SHOW WINDOW
    # ========================================================

    cv2.imshow(
        "MudraCore - Book Mode",
        display
    )


    # ========================================================
    # KEYBOARD
    # ========================================================

    key = cv2.waitKey(5) & 0xFF


    # --------------------------------------------------------
    # D = NEXT
    # --------------------------------------------------------

    if key == ord("d"):

        save_current_stroke()

        book_manager.next_page()


    # --------------------------------------------------------
    # A = PREVIOUS
    # --------------------------------------------------------

    elif key == ord("a"):

        save_current_stroke()

        book_manager.previous_page()


    # --------------------------------------------------------
    # Q / ESC = QUIT
    # --------------------------------------------------------

    elif key == ord("q") or key == 27:

        save_current_stroke()

        break


# ============================================================
# CLEANUP
# ============================================================

save_current_stroke()

book_manager.close_book()

cap.release()

cv2.destroyAllWindows()