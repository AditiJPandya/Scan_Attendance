from pathlib import Path
from uuid import uuid4

import cv2
from fastapi import UploadFile

from app.adapters.ocr.factory import create_ocr_adapter
from app.schemas.attendance import AttendanceUploadResponse, OCRBlock, OCRDebugInfo
from app.services.image_service import ImageService
from app.services.row_parser_service import RowParserService
from app.services.structured_sheet_service import StructuredSheetService


class AttendanceService:
    def __init__(self) -> None:
        self.image_service = ImageService()
        self.ocr_adapter = create_ocr_adapter()
        self.row_parser = RowParserService()
        self.structured_sheet_service = StructuredSheetService()
        self.debug_dir = Path("data") / "debug"

    async def process_uploaded_sheet(
        self,
        class_id: str,
        image_file: UploadFile,
        debug: bool = False,
    ) -> AttendanceUploadResponse:
        content = await image_file.read()
        if not content:
            raise ValueError("Uploaded file is empty.")

        processed = self.image_service.load_and_preprocess(content)
        extracted_rows, ocr_blocks = self.structured_sheet_service.extract_rows(
            processed=processed,
            ocr_adapter=self.ocr_adapter,
        )
        if not extracted_rows:
            ocr_blocks = self.ocr_adapter.extract(processed.thresholded)
            extracted_rows = self.row_parser.parse_blocks(ocr_blocks)
        debug_payload = None

        if debug:
            upload_id = str(uuid4())
            original_image_path, threshold_image_path = self._save_debug_images(
                upload_id=upload_id,
                processed=processed,
            )
            debug_payload = OCRDebugInfo(
                engine=self.ocr_adapter.__class__.__name__,
                total_blocks=len(ocr_blocks),
                threshold_applied=True,
                original_image_path=original_image_path,
                threshold_image_path=threshold_image_path,
                raw_blocks=[
                    OCRBlock(
                        text=block.text,
                        confidence=block.confidence,
                        bbox=block.bbox,
                    )
                    for block in ocr_blocks
                ],
            )

        else:
            upload_id = str(uuid4())

        return AttendanceUploadResponse(
            class_id=class_id,
            upload_id=upload_id,
            filename=image_file.filename or "uploaded-image",
            image_width=processed.width,
            image_height=processed.height,
            extracted_rows=extracted_rows,
            message=f"Image processed successfully using {self.ocr_adapter.__class__.__name__}.",
            debug=debug_payload,
        )

    def _save_debug_images(self, upload_id: str, processed) -> tuple[str, str]:
        self.debug_dir.mkdir(parents=True, exist_ok=True)

        original_path = self.debug_dir / f"{upload_id}_original.png"
        threshold_path = self.debug_dir / f"{upload_id}_threshold.png"

        cv2.imwrite(str(original_path), processed.original)
        cv2.imwrite(str(threshold_path), processed.thresholded)

        return str(original_path), str(threshold_path)
