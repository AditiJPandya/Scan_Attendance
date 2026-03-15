from typing import Optional

from pydantic import BaseModel, Field


class OCRBlock(BaseModel):
    text: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox: list[list[int]]


class OCRDebugInfo(BaseModel):
    engine: str
    total_blocks: int
    threshold_applied: bool
    original_image_path: Optional[str] = None
    threshold_image_path: Optional[str] = None
    raw_blocks: list[OCRBlock] = Field(default_factory=list)


class OCRRow(BaseModel):
    row_index: int = Field(..., ge=0)
    roll_no_raw: Optional[str] = None
    name_raw: Optional[str] = None
    status_raw: Optional[str] = None
    present_detected: Optional[bool] = None
    confidence: float = Field(..., ge=0.0, le=1.0)
    source_text: Optional[str] = None


class AttendanceUploadResponse(BaseModel):
    class_id: str
    upload_id: str
    filename: str
    image_width: int
    image_height: int
    extracted_rows: list[OCRRow]
    message: str
    debug: Optional[OCRDebugInfo] = None
