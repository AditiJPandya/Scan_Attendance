from app.adapters.ocr.base import OCRAdapter
from app.adapters.ocr.easyocr_adapter import EasyOCRAdapter
from app.adapters.ocr.mock_ocr_adapter import MockOCRAdapter
from app.core.config import settings


def create_ocr_adapter() -> OCRAdapter:
    if settings.ocr_engine == "mock":
        return MockOCRAdapter()

    if settings.ocr_engine == "easyocr":
        try:
            return EasyOCRAdapter()
        except RuntimeError:
            return MockOCRAdapter()

    return MockOCRAdapter()
