import os

import cv2
import numpy as np


CASCADE_PATH = os.path.join(os.path.dirname(__file__), "haarcascade_frontalface_default.xml")
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)


def grayscale(image):
    if image is None:
        raise ValueError("No image provided")
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def blur(image, kernel_size=(15, 15)):
    if image is None:
        raise ValueError("No image provided")
    return cv2.GaussianBlur(image, kernel_size, 0)


def sharpen(image):
    if image is None:
        raise ValueError("No image provided")
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    return cv2.filter2D(image, -1, kernel)


def edge_detection(image):
    if image is None:
        raise ValueError("No image provided")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)


def adjust_brightness(image, value):
    if image is None:
        raise ValueError("No image provided")
    return cv2.convertScaleAbs(image, alpha=1.0, beta=value)


def adjust_contrast(image, factor):
    if image is None:
        raise ValueError("No image provided")
    return cv2.convertScaleAbs(image, alpha=factor, beta=0)


def rotate_image(image, angle):
    if image is None:
        raise ValueError("No image provided")
    if angle % 360 == 0:
        return image.copy()
    height, width = image.shape[:2]
    center = (width // 2, height // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(image, matrix, (width, height))


def resize_image(image, width, height):
    if image is None:
        raise ValueError("No image provided")
    return cv2.resize(image, (width, height))


def detect_faces(image):
    if image is None:
        raise ValueError("No image provided")
    result = image.copy()
    gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
    for (x, y, w, h) in faces:
        cv2.rectangle(result, (x, y), (x + w, y + h), (0, 0, 255), 2)
    return result
