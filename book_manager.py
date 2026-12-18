import os
import fitz
import cv2
import numpy as np


class BookManager:

    def __init__(self, books_folder="books"):

        self.books_folder = books_folder

        self.book_path = None
        self.document = None

        self.current_page = 0
        self.total_pages = 0

    # -------------------------
    # Get available books
    # -------------------------

    def get_books(self):

        if not os.path.exists(self.books_folder):
            os.makedirs(self.books_folder)

        books = []

        for file_name in os.listdir(self.books_folder):

            if file_name.lower().endswith(".pdf"):
                books.append(file_name)

        return sorted(books)

    # -------------------------
    # Open Book
    # -------------------------

    def open_book(self, book_name):

        book_path = os.path.join(
            self.books_folder,
            book_name
        )

        if not os.path.exists(book_path):
            return False

        self.document = fitz.open(book_path)

        self.book_path = book_path
        self.current_page = 0
        self.total_pages = len(self.document)

        return True

    # -------------------------
    # Get Current Page
    # -------------------------

    def get_current_page(self):

        if self.document is None:
            return None

        page = self.document[self.current_page]

        # Render PDF page
        pix = page.get_pixmap(
            matrix=fitz.Matrix(1.5, 1.5)
        )

        # Convert PDF image to NumPy array
        img = np.frombuffer(
            pix.samples,
            dtype=np.uint8
        )

        img = img.reshape(
            pix.height,
            pix.width,
            pix.n
        )

        # Convert RGB/RGBA to BGR for OpenCV
        if pix.n == 4:
            img = cv2.cvtColor(
                img,
                cv2.COLOR_RGBA2BGR
            )
        else:
            img = cv2.cvtColor(
                img,
                cv2.COLOR_RGB2BGR
            )

        return img

    # -------------------------
    # Next Page
    # -------------------------

    def next_page(self):

        if self.document is None:
            return

        if self.current_page < self.total_pages - 1:
            self.current_page += 1

    # -------------------------
    # Previous Page
    # -------------------------

    def previous_page(self):

        if self.document is None:
            return

        if self.current_page > 0:
            self.current_page -= 1

    # -------------------------
    # Page Information
    # -------------------------

    def get_page_number(self):

        return self.current_page + 1

    def get_total_pages(self):

        return self.total_pages

    # -------------------------
    # Close Book
    # -------------------------

    def close_book(self):

        if self.document is not None:
            self.document.close()

        self.document = None
        self.book_path = None
        self.current_page = 0
        self.total_pages = 0