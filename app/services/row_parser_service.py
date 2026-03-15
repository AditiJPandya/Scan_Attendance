import re

from app.adapters.ocr.base import OCRTextBlock
from app.schemas.attendance import OCRRow


class RowParserService:
    _status_tokens = {"p": True, "present": True, "a": False, "absent": False}

    def parse_blocks(self, blocks: list[OCRTextBlock]) -> list[OCRRow]:
        blocks = sorted(blocks, key=lambda block: (self._top_y(block), self._left_x(block)))
        rows: list[OCRRow] = []
        for index, block in enumerate(blocks, start=1):
            rows.append(self._parse_block(index=index, block=block))
        return rows

    def _top_y(self, block: OCRTextBlock) -> int:
        return min(point[1] for point in block.bbox)

    def _left_x(self, block: OCRTextBlock) -> int:
        return min(point[0] for point in block.bbox)

    def _parse_block(self, index: int, block: OCRTextBlock) -> OCRRow:
        text = re.sub(r"\s+", " ", block.text).strip()
        parts = text.split(" ")

        roll_no = parts[0] if parts and parts[0].isdigit() else None
        status_raw = None
        present_detected = None

        if parts:
            candidate = parts[-1].lower()
            if candidate in self._status_tokens:
                status_raw = parts[-1]
                present_detected = self._status_tokens[candidate]

        name_parts = parts[:]
        if roll_no:
            name_parts = name_parts[1:]
        if status_raw and name_parts:
            name_parts = name_parts[:-1]
        name_raw = " ".join(name_parts).strip() or None

        return OCRRow(
            row_index=index,
            roll_no_raw=roll_no,
            name_raw=name_raw,
            status_raw=status_raw,
            present_detected=present_detected,
            confidence=block.confidence,
            source_text=text,
        )
