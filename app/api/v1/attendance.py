from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.schemas.attendance import AttendanceUploadResponse
from app.services.attendance_service import AttendanceService


router = APIRouter(prefix="/attendance", tags=["attendance"])


@router.post("/upload-attendance", response_model=AttendanceUploadResponse)
async def upload_attendance(
    class_id: str = Form(...),
    image: UploadFile = File(...),
    debug: bool = Form(False),
) -> AttendanceUploadResponse:
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Only image uploads are supported.")

    service = AttendanceService()
    return await service.process_uploaded_sheet(
        class_id=class_id,
        image_file=image,
        debug=debug,
    )
