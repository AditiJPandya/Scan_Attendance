import re
from dataclasses import dataclass

import cv2
import numpy as np

from app.adapters.ocr.base import OCRAdapter, OCRTextBlock
from app.schemas.attendance import OCRRow
from app.services.image_service import ProcessedImage


@dataclass(frozen=True)
class CropSpec:
    start_x: float
    end_x: float


@dataclass(frozen=True)
class TableSpec:
    start_roll: int
    row_count: int
    start_x: float
    end_x: float


class StructuredSheetService:
    _table_top = 0.195
    _table_bottom = 0.886
    _tables = (
        TableSpec(start_roll=1, row_count=37, start_x=0.083, end_x=0.508),
        TableSpec(start_roll=38, row_count=22, start_x=0.549, end_x=0.923),
    )
    _roll_col = CropSpec(0.01, 0.075)
    _name_col = CropSpec(0.085, 0.40)
    _status_col = CropSpec(0.86, 0.97)
    _status_tokens = {"p": True, "a": False}

    def extract_rows(
        self,
        processed: ProcessedImage,
        ocr_adapter: OCRAdapter,
    ) -> tuple[list[OCRRow], list[OCRTextBlock]]:
        status_rows, status_debug = self.extract_status_rows(processed=processed, ocr_adapter=ocr_adapter)
        rows: list[OCRRow] = []
        debug_blocks: list[OCRTextBlock] = []

        for table in self._tables:
            table_rows, table_debug = self._extract_table_rows(
                processed=processed,
                ocr_adapter=ocr_adapter,
                table=table,
            )
            rows.extend(table_rows)
            debug_blocks.extend(table_debug)

        merged_rows = self._merge_with_status(rows=rows, status_rows=status_rows)
        filtered_rows = [row for row in merged_rows if row.name_raw or row.roll_no_raw or row.status_raw]
        return (filtered_rows, debug_blocks + status_debug)

    def extract_status_rows(
        self,
        processed: ProcessedImage,
        ocr_adapter: OCRAdapter,
    ) -> tuple[list[OCRRow], list[OCRTextBlock]]:
        rows: list[OCRRow] = []
        debug_blocks: list[OCRTextBlock] = []

        for table in self._tables:
            image_height, image_width = processed.grayscale.shape
            x1 = int(image_width * table.start_x)
            x2 = int(image_width * table.end_x)
            y1 = int(image_height * self._table_top)
            y2 = int(image_height * self._table_bottom)
            table_image = processed.grayscale[y1:y2, x1:x2]
            table_image = self._remove_grid_lines(table_image)
            row_height = table_image.shape[0] / table.row_count

            for offset in range(table.row_count):
                row_roll = table.start_roll + offset
                row_y1 = int(offset * row_height)
                row_y2 = int((offset + 1) * row_height)
                status_crop = self._prepare_crop(
                    self._crop_column(table_image, row_y1, row_y2, self._status_col)
                )
                status_text, status_conf = ocr_adapter.extract_text(status_crop, allowlist="PApa")
                normalized_status = self._normalize_status(status_text)
                if not normalized_status:
                    continue

                rows.append(
                    OCRRow(
                        row_index=row_roll,
                        roll_no_raw=str(row_roll),
                        name_raw=None,
                        status_raw=normalized_status,
                        present_detected=self._status_tokens[normalized_status.lower()],
                        confidence=status_conf,
                        source_text=f"{row_roll} | {normalized_status}",
                    )
                )
                debug_blocks.append(
                    OCRTextBlock(
                        text=f"{row_roll} | {normalized_status}",
                        confidence=status_conf,
                        bbox=[
                            [x1, y1 + row_y1],
                            [x2, y1 + row_y1],
                            [x2, y1 + row_y2],
                            [x1, y1 + row_y2],
                        ],
                    )
                )

        return (rows, debug_blocks)

    def _extract_table_rows(
        self,
        processed: ProcessedImage,
        ocr_adapter: OCRAdapter,
        table: TableSpec,
    ) -> tuple[list[OCRRow], list[OCRTextBlock]]:
        image_height, image_width = processed.grayscale.shape
        x1 = int(image_width * table.start_x)
        x2 = int(image_width * table.end_x)
        y1 = int(image_height * self._table_top)
        y2 = int(image_height * self._table_bottom)
        table_image = processed.grayscale[y1:y2, x1:x2]
        table_image = self._remove_grid_lines(table_image)
        row_height = table_image.shape[0] / table.row_count

        rows: list[OCRRow] = []
        debug_blocks: list[OCRTextBlock] = []

        for offset in range(table.row_count):
            row_roll = table.start_roll + offset
            row_y1 = int(offset * row_height)
            row_y2 = int((offset + 1) * row_height)

            roll_crop = self._prepare_crop(self._crop_column(table_image, row_y1, row_y2, self._roll_col))
            name_crop = self._prepare_crop(self._crop_column(table_image, row_y1, row_y2, self._name_col))
            status_crop = self._prepare_crop(self._crop_column(table_image, row_y1, row_y2, self._status_col))

            roll_text, roll_conf = ocr_adapter.extract_text(roll_crop, allowlist="0123456789")
            name_text, name_conf = ocr_adapter.extract_text(name_crop, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz .")
            status_text, status_conf = ocr_adapter.extract_text(status_crop, allowlist="PApa")

            normalized_roll = self._normalize_roll(roll_text) or str(row_roll)
            normalized_name = self._normalize_name(name_text)
            normalized_status = self._normalize_status(status_text)

            confidence = max(roll_conf, name_conf, status_conf)
            if not normalized_name and not normalized_status:
                continue

            rows.append(
                OCRRow(
                    row_index=row_roll,
                    roll_no_raw=normalized_roll,
                    name_raw=normalized_name,
                    status_raw=normalized_status,
                    present_detected=self._status_tokens.get(normalized_status.lower()) if normalized_status else None,
                    confidence=confidence,
                    source_text=" | ".join(
                        part for part in (normalized_roll, normalized_name, normalized_status) if part
                    ),
                )
            )
            debug_blocks.append(
                OCRTextBlock(
                    text=" | ".join(
                        part for part in (normalized_roll, normalized_name, normalized_status) if part
                    ),
                    confidence=confidence,
                    bbox=[
                        [x1, y1 + row_y1],
                        [x2, y1 + row_y1],
                        [x2, y1 + row_y2],
                        [x1, y1 + row_y2],
                    ],
                )
            )

        return (rows, debug_blocks)

    def _crop_column(
        self,
        table_image: np.ndarray,
        row_y1: int,
        row_y2: int,
        crop_spec: CropSpec,
    ) -> np.ndarray:
        width = table_image.shape[1]
        x1 = int(width * crop_spec.start_x)
        x2 = int(width * crop_spec.end_x)
        top = max(0, row_y1 + 4)
        bottom = max(top + 1, row_y2 - 4)
        left = max(0, x1 + 2)
        right = max(left + 1, x2 - 2)
        crop = table_image[top:bottom, left:right]
        return crop

    def _prepare_crop(self, crop: np.ndarray) -> np.ndarray:
        if crop.size == 0:
            return crop

        enlarged = cv2.resize(crop, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
        denoised = cv2.fastNlMeansDenoising(enlarged, None, 18, 7, 21)
        _, thresholded = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return thresholded

    def _remove_grid_lines(self, image: np.ndarray) -> np.ndarray:
        inverted = cv2.bitwise_not(image)
        _, binary = cv2.threshold(inverted, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 25))

        horizontal_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel, iterations=1)
        vertical_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel, iterations=1)
        grid = cv2.bitwise_or(horizontal_lines, vertical_lines)

        cleaned = cv2.subtract(binary, grid)
        cleaned = cv2.medianBlur(cleaned, 3)
        return cv2.bitwise_not(cleaned)

    def _normalize_roll(self, text: str) -> str | None:
        digits = re.sub(r"\D", "", text)
        return digits if digits else None

    def _normalize_name(self, text: str) -> str | None:
        cleaned = re.sub(r"[^A-Za-z.\s]", " ", text)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned.title() if cleaned else None

    def _normalize_status(self, text: str) -> str | None:
        cleaned = re.sub(r"[^A-Za-z]", "", text).strip().lower()
        if not cleaned:
            return None
        if cleaned.startswith("p"):
            return "P"
        if cleaned.startswith("a"):
            return "A"
        return None

    def _merge_with_status(self, rows: list[OCRRow], status_rows: list[OCRRow]) -> list[OCRRow]:
        merged: dict[int, OCRRow] = {row.row_index: row for row in rows}
        for status_row in status_rows:
            existing = merged.get(status_row.row_index)
            if existing is None:
                merged[status_row.row_index] = status_row
                continue

            merged[status_row.row_index] = OCRRow(
                row_index=existing.row_index,
                roll_no_raw=existing.roll_no_raw or status_row.roll_no_raw,
                name_raw=existing.name_raw,
                status_raw=status_row.status_raw or existing.status_raw,
                present_detected=status_row.present_detected
                if status_row.present_detected is not None
                else existing.present_detected,
                confidence=max(existing.confidence, status_row.confidence),
                source_text=existing.source_text or status_row.source_text,
            )

        return [merged[index] for index in sorted(merged)]
