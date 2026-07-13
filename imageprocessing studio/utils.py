import os
import tempfile
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
import numpy as np

try:
    from PIL import Image, ImageTk
except ImportError:
    Image = None
    ImageTk = None


def load_sample_image():
    images_dir = os.path.join(os.path.dirname(__file__), "images")
    if not os.path.isdir(images_dir):
        return None

    for filename in ["fruits.jpg", "people.jpg", "headphone.jpg", "jeans.jpg", "messi-neymar-ronaldo.jpg"]:
        sample_path = os.path.join(images_dir, filename)
        image = cv2.imread(sample_path)
        if image is not None:
            return image, sample_path
    return None, None


def load_image(path=None, parent=None):
    if path is None:
        path = filedialog.askopenfilename(
            parent=parent,
            title="Select an image",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.gif *.tif *.tiff")],
        )
    if not path:
        sample_image, sample_path = load_sample_image()
        if sample_image is not None:
            messagebox.showwarning("Warning", f"No file was selected. Loading the sample image: {sample_path}", parent=parent)
            return sample_image
        return None

    path = os.path.abspath(path)
    image = cv2.imread(path, cv2.IMREAD_COLOR)

    if image is None:
        for ext in [".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff"]:
            alt_path = path if path.lower().endswith(ext) else path + ext
            image = cv2.imread(alt_path, cv2.IMREAD_COLOR)
            if image is not None:
                path = alt_path
                break

    # If OpenCV couldn't read the image, try PIL as a fallback (handles more formats)
    if image is None and Image is not None:
        try:
            pil_img = Image.open(path)
            pil_img = pil_img.convert("RGB")
            rgb = np.array(pil_img)
            # Convert RGB (PIL) to BGR (OpenCV)
            image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        except Exception:
            image = None

    if image is None:
        sample_image, sample_path = load_sample_image()
        if sample_image is not None:
            messagebox.showwarning("Warning", f"Could not read {path}. Loading the sample image instead: {sample_path}", parent=parent)
            return sample_image
        messagebox.showerror("Error", f"Could not load the selected image: {path}", parent=parent)
        return None

    return image


def save_image(image, default_name="processed_image.png", parent=None):
    if image is None:
        return None
    output_path = filedialog.asksaveasfilename(
        parent=parent,
        defaultextension=".png",
        initialfile=default_name,
        initialdir=os.path.expanduser("~"),
        filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("BMP", "*.bmp")],
    )
    if not output_path:
        return None
    output_path = os.path.abspath(output_path)
    # Ensure target directory exists (user may have typed a new folder)
    out_dir = os.path.dirname(output_path)
    if out_dir and not os.path.isdir(out_dir):
        try:
            os.makedirs(out_dir, exist_ok=True)
        except Exception as e:
            messagebox.showerror("Error", f"Cannot create directory {out_dir}: {e}", parent=parent)
            return None

    # Try OpenCV first
    try:
        success = cv2.imwrite(output_path, image)
    except Exception as e:
        success = False
        cv_err = e
    else:
        cv_err = None

    # If OpenCV failed, try PIL as a fallback (handles more encodings/paths on some platforms)
    if not success:
        pil_error = None
        if Image is not None:
            try:
                # Convert BGR (OpenCV) to RGB for PIL
                if image.ndim == 3 and image.shape[2] == 3:
                    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                else:
                    rgb = image
                pil_img = Image.fromarray(rgb)
                pil_img.save(output_path)
                success = True
            except Exception as e:
                pil_error = e

        if not success:
            # Build informative error message
            details = []
            if cv_err is not None:
                details.append(f"OpenCV error: {cv_err}")
            if pil_error is not None:
                details.append(f"PIL error: {pil_error}")
            details_text = "; ".join(details) if details else "Unknown error"
            messagebox.showerror("Error", f"Failed to write image to: {output_path}. {details_text}", parent=parent)
            return None

    messagebox.showinfo("Saved", f"Image saved to: {output_path}", parent=parent)
    return output_path


def resize_for_display(image, width=500, height=500):
    if image is None:
        return None
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    height_original, width_original = image.shape[:2]
    scale = min(width / width_original, height / height_original)
    new_width = max(1, int(width_original * scale))
    new_height = max(1, int(height_original * scale))
    return cv2.resize(image, (new_width, new_height))


def display_image(label, image, width=500, height=500):
    if image is None:
        return
    resized = resize_for_display(image, width, height)

    if Image is not None and ImageTk is not None:
        rgb_image = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_image)
        photo = ImageTk.PhotoImage(image=pil_image)
    else:
        temp_path = os.path.join(tempfile.gettempdir(), "image_preview.png")
        cv2.imwrite(temp_path, resized)
        photo = tk.PhotoImage(file=temp_path)

    label.configure(image=photo)
    label.image = photo


def show_info(message, parent=None):
    messagebox.showinfo("Image Processing Studio", message, parent=parent)
