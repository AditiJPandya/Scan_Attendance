from app.adapters.ocr.base import OCRAdapter, OCRTextBlock


class MockOCRAdapter(OCRAdapter):
    def extract(self, image) -> list[OCRTextBlock]:
        return [
            OCRTextBlock(
                text="1 Rahul Sharma P",
                confidence=0.96,
                bbox=[[10, 10], [300, 10], [300, 45], [10, 45]],
            ),
            OCRTextBlock(
                text="2 Priya Singh A",
                confidence=0.93,
                bbox=[[10, 50], [300, 50], [300, 85], [10, 85]],
            ),
        ]

    def extract_text(self, image, allowlist: str | None = None) -> tuple[str, float]:
        return ("", 0.0)
