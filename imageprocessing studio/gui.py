import tkinter as tk
from tkinter import ttk

from image_processing import (
    adjust_brightness,
    adjust_contrast,
    blur,
    detect_faces,
    edge_detection,
    grayscale,
    resize_image,
    rotate_image,
    sharpen,
)
from utils import display_image, load_image, save_image, show_info


class ImageProcessingStudio:
    def __init__(self, root):
        self.root = root
        self.root.title("Image Processing Studio")
        self.root.geometry("900x700")
        self.root.configure(bg="#f2f2f2")

        self.current_image = None
        self.processed_image = None

        self.create_widgets()

    def create_widgets(self):
        title = ttk.Label(self.root, text="Image Processing Studio", font=("Segoe UI", 18, "bold"))
        title.pack(pady=(15, 10))

        self.image_label = ttk.Label(self.root)
        self.image_label.pack(pady=10)

        button_frame = ttk.Frame(self.root)
        button_frame.pack(pady=10)

        buttons = [
            ("Load Image", self.load_image_action),
            ("Load Sample", self.load_sample_action),
            ("Greyscale", self.apply_grayscale),
            ("Blur", self.apply_blur),
            ("Sharpen", self.apply_sharpen),
            ("Brightness", self.apply_brightness),
            ("Contrast", self.apply_contrast),
            ("Edge Detection", self.apply_edge_detection),
            ("Rotate", self.apply_rotate),
            ("Resize", self.apply_resize),
            ("Face Detection", self.apply_face_detection),
            ("Save Image", self.save_image_action),
        ]

        for text, command in buttons:
            ttk.Button(button_frame, text=text, command=command).pack(side="left", padx=5, pady=5)

    def load_image_action(self):
        image = load_image(parent=self.root)
        if image is None:
            return
        self.current_image = image
        self.processed_image = image.copy()
        display_image(self.image_label, self.current_image)
        show_info("Image loaded successfully.", parent=self.root)

    def load_sample_action(self):
        from utils import load_sample_image

        image, _ = load_sample_image()
        if image is None:
            show_info("No sample image is available in the images folder.")
            return
        self.current_image = image
        self.processed_image = image.copy()
        display_image(self.image_label, self.current_image)
        show_info("Sample image loaded successfully.", parent=self.root)

    def apply_grayscale(self):
        self._apply_process(grayscale)

    def apply_blur(self):
        self._apply_process(lambda img: blur(img, (15, 15)))

    def apply_sharpen(self):
        self._apply_process(sharpen)

    def apply_brightness(self):
        self._apply_process(lambda img: adjust_brightness(img, 30))

    def apply_contrast(self):
        self._apply_process(lambda img: adjust_contrast(img, 1.4))

    def apply_edge_detection(self):
        self._apply_process(edge_detection)

    def apply_rotate(self):
        self._apply_process(lambda img: rotate_image(img, 90))

    def apply_resize(self):
        self._apply_process(lambda img: resize_image(img, 400, 400))

    def apply_face_detection(self):
        self._apply_process(detect_faces)

    def save_image_action(self):
        if self.processed_image is None:
            show_info("Load and process an image first.", parent=self.root)
            return
        save_image(self.processed_image, parent=self.root)

    def _apply_process(self, func):
        if self.current_image is None:
            show_info("Please load an image first.", parent=self.root)
            return
        self.processed_image = func(self.current_image)
        display_image(self.image_label, self.processed_image)


if __name__ == "__main__":
    root = tk.Tk()
    app = ImageProcessingStudio(root)
    root.mainloop()
