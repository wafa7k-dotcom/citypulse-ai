from pathlib import Path
import re

import joblib
import mysql.connector
from mysql.connector import Error

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


# ----------------------------
# Paths
# ----------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "citypulse_category_model.joblib"


# ----------------------------
# Database configuration
# ----------------------------

DB_CONFIG = {
    "host": "localhost",
    "user": "citypulse_user",
    "password": "CHANGE_THIS_PASSWORD",
    "database": "citypulse_db",
}


# ----------------------------
# Arabic text normalization
# ----------------------------

def normalize_arabic(text: str) -> str:
    text = text or ""

    # Remove Arabic diacritics
    text = re.sub(
        r"[\u064B-\u065F\u0670\u06D6-\u06ED]",
        "",
        text
    )

    # Normalize Arabic letters
    text = (
        text.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ى", "ي")
        .replace("ؤ", "و")
        .replace("ئ", "ي")
        .replace("ة", "ه")
    )

    # Remove symbols while keeping Arabic, English and numbers
    text = re.sub(
        r"[^\u0600-\u06FFA-Za-z0-9\s]",
        " ",
        text
    )

    # Remove extra spaces
    return re.sub(r"\s+", " ", text).strip()


# ----------------------------
# Load model
# ----------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file was not found: {MODEL_PATH}"
    )

model = joblib.load(MODEL_PATH)


# ----------------------------
# Priority rules
# ----------------------------

PRIORITY_RULES = {
    "Water Leak": "High",
    "Roads": "Medium",
    "Streetlight": "Medium",
    "Traffic": "Medium",
    "Waste": "Medium",
    "Public Facility": "Low",
}


# ----------------------------
# Database functions
# ----------------------------

def get_database_connection():
    try:
        connection = mysql.connector.connect(**DB_CONFIG)

        if connection.is_connected():
            return connection

        raise HTTPException(
            status_code=500,
            detail="Database connection could not be established."
        )

    except Error as error:
        raise HTTPException(
            status_code=500,
            detail=f"Database connection error: {error}"
        )


def save_report_to_database(
    report_text: str,
    category: str,
    priority: str,
    confidence: float | None = None
) -> int:
    connection = None
    cursor = None

    try:
        connection = get_database_connection()
        cursor = connection.cursor()

        query = """
            INSERT INTO reports (
                report_text,
                category,
                priority,
                confidence
            )
            VALUES (%s, %s, %s, %s)
        """

        cursor.execute(
            query,
            (
                report_text,
                category,
                priority,
                confidence
            )
        )

        connection.commit()

        report_id = cursor.lastrowid

        if report_id is None:
            raise HTTPException(
                status_code=500,
                detail="Report was saved, but its ID was not returned."
            )

        return int(report_id)

    except HTTPException:
        if connection:
            connection.rollback()
        raise

    except Error as error:
        if connection:
            connection.rollback()

        raise HTTPException(
            status_code=500,
            detail=f"Database error: {error}"
        )

    finally:
        if cursor:
            cursor.close()

        if connection and connection.is_connected():
            connection.close()


def check_database_connection() -> bool:
    connection = None

    try:
        connection = mysql.connector.connect(**DB_CONFIG)
        return connection.is_connected()

    except Error:
        return False

    finally:
        if connection and connection.is_connected():
            connection.close()


# ----------------------------
# API models
# ----------------------------

class ReportRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=3,
        examples=["يوجد حفرة كبيرة في الطريق الرئيسي"]
    )


class PredictionResponse(BaseModel):
    report_id: int
    original_text: str
    normalized_text: str
    category: str
    priority: str


# ----------------------------
# FastAPI application
# ----------------------------

app = FastAPI(
    title="CityPulse AI API",
    description=(
        "Arabic urban report classification API "
        "with MySQL database integration."
    ),
    version="1.1.0"
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ----------------------------
# API routes
# ----------------------------

@app.get("/")
def home():
    return {
        "project": "CityPulse AI",
        "status": "running",
        "docs": "/docs"
    }


@app.get("/health")
def health_check():
    database_connected = check_database_connection()

    return {
        "status": (
            "healthy"
            if database_connected
            else "degraded"
        ),
        "model_loaded": True,
        "database_connected": database_connected
    }


@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict_report(report: ReportRequest):
    original_text = report.text.strip()
    normalized_text = normalize_arabic(original_text)

    if not normalized_text:
        raise HTTPException(
            status_code=400,
            detail="The report text is empty after normalization."
        )

    try:
        predicted_category = str(
            model.predict([original_text])[0]
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Model prediction error: {error}"
        )

    priority = PRIORITY_RULES.get(
        predicted_category,
        "Medium"
    )

    report_id = save_report_to_database(
        report_text=original_text,
        category=predicted_category,
        priority=priority,
        confidence=None
    )

    return PredictionResponse(
        report_id=report_id,
        original_text=original_text,
        normalized_text=normalized_text,
        category=predicted_category,
        priority=priority
    )
