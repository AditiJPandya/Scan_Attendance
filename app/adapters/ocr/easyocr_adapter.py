import cv2

from app.adapters.ocr.base import OCRAdapter, OCRTextBlock


class EasyOCRAdapter(OCRAdapter):
    def __init__(self, languages: list[str] | None = None) -> None:
        try:
            import easyocr
        except ImportError as exc:
            raise RuntimeError(
                "EasyOCR is not installed or failed to import. "
                "Install requirements or set OCR_ENGINE=mock."
            ) from exc

        self._reader = easyocr.Reader(languages or ["en"], gpu=False)

    def extract(self, image) -> list[OCRTextBlock]:
        if len(image.shape) == 2:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        results = self._reader.readtext(rgb_image, detail=1, paragraph=False)
        blocks: list[OCRTextBlock] = []

        for bbox, text, confidence in results:
            normalized_bbox = [[int(point[0]), int(point[1])] for point in bbox]
            blocks.append(
                OCRTextBlock(
                    text=text.strip(),
                    confidence=float(confidence),
                    bbox=normalized_bbox,
                )
            )

        return blocks

    def extract_text(
        self,
        image,
        allowlist: str | None = None,
    ) -> tuple[str, float]:
        if image.size == 0:
            return ("", 0.0)

        if len(image.shape) == 2:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        results = self._reader.readtext(
            rgb_image,
            detail=1,
            paragraph=False,
            allowlist=allowlist,
        )
        if not results:
            return ("", 0.0)

        text = " ".join(item[1].strip() for item in results if item[1].strip()).strip()
        confidence = max(float(item[2]) for item in results)
        return (text, confidence)
