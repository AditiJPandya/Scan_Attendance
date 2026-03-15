from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class ProcessedImage:
    original_bytes: bytes
    original: np.ndarray
    grayscale: np.ndarray
    thresholded: np.ndarray
    width: int
    height: int


class ImageService:
    def load_and_preprocess(self, content: bytes) -> ProcessedImage:
        array = np.frombuffer(content, dtype=np.uint8)
        image = cv2.imdecode(array, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Unable to decode uploaded image.")

        grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        denoised = cv2.GaussianBlur(grayscale, (5, 5), 0)
        thresholded = cv2.adaptiveThreshold(
            denoised,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            11,
        )

        height, width = grayscale.shape
        return ProcessedImage(
            original_bytes=content,
            original=image,
            grayscale=grayscale,
            thresholded=thresholded,
            width=width,
            height=height,
        )
