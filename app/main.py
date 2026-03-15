from fastapi import FastAPI

from app.api.v1.router import api_router


app = FastAPI(
    title="Scan Attendance API",
    version="0.1.0",
    description="OCR-first backend for attendance sheet extraction.",
)

app.include_router(api_router, prefix="/api/v1")


@app.get("/")
async def root() -> dict[str, str]:
    return {"message": "Scan Attendance API is running"}
