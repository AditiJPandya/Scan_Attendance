import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    ocr_engine: str = os.getenv("OCR_ENGINE", "easyocr").strip().lower()


settings = Settings()
