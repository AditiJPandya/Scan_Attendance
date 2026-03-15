# Scan Attendance

OCR-first FastAPI backend for extracting attendance rows from uploaded sheet images.

## OCR Engine

The backend supports two OCR modes:

- `easyocr`: real OCR extraction from the uploaded image
- `mock`: fixed sample output for API testing

Set the engine with the `OCR_ENGINE` environment variable. If unset, the app uses `easyocr` first and falls back to `mock` if EasyOCR is not installed correctly.

## Run

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

### Windows PowerShell

```powershell
$env:OCR_ENGINE="easyocr"
uvicorn app.main:app --reload
```

## First endpoint

- `POST /api/v1/attendance/upload-attendance`
- Form fields:
  - `class_id`: string
  - `image`: image file

The endpoint returns structured OCR rows with parsed `roll_no_raw`, `name_raw`, `status_raw`, and `present_detected`.

## Current Flow

1. Upload attendance sheet image
2. Preprocess image with OpenCV
3. Extract text blocks through the selected OCR adapter
4. Parse blocks into attendance-style rows
5. Return structured JSON for review
