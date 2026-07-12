import base64
import binascii
import io
import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, field_validator


# ---------------------------------------------------------
# Environment configuration
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"

# Load the local .env file when it exists.
# On Render, environment variables come from the dashboard instead.
load_dotenv(dotenv_path=ENV_PATH)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

if not GEMINI_API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY environment variable is missing."
    )

GEMINI_MODELS = [
    model.strip()
    for model in os.getenv(
        "GEMINI_MODELS",
        "gemini-3.5-flash,gemini-3.1-flash-lite",
    ).split(",")
    if model.strip()
]

client = genai.Client(api_key=GEMINI_API_KEY)


# ---------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------

app = FastAPI(
    title="Multimodal Image Question-Answering API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------
# Request and response models
# ---------------------------------------------------------

class ImageQuestionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image_base64: str = Field(min_length=20)
    question: str = Field(min_length=1, max_length=2000)

    @field_validator("image_base64")
    @classmethod
    def validate_image_base64(cls, value: str) -> str:
        cleaned = value.strip()

        if not cleaned:
            raise ValueError("image_base64 cannot be empty.")

        return cleaned

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        cleaned = value.strip()

        if not cleaned:
            raise ValueError("question cannot be empty.")

        return cleaned


class ImageQuestionResponse(BaseModel):
    answer: str


# ---------------------------------------------------------
# Base64 and image handling
# ---------------------------------------------------------

def remove_data_url_prefix(encoded_image: str) -> str:
    """
    Supports both raw base64 and strings such as:

    data:image/png;base64,iVBORw0KGgo...
    """

    if encoded_image.lower().startswith("data:"):
        parts = encoded_image.split(",", 1)

        if len(parts) != 2:
            raise ValueError("Malformed image data URL.")

        return parts[1]

    return encoded_image


def add_missing_base64_padding(encoded_image: str) -> str:
    """
    Some clients omit trailing '=' padding.
    Add it when necessary.
    """

    padding_needed = (-len(encoded_image)) % 4

    if padding_needed:
        encoded_image += "=" * padding_needed

    return encoded_image


def decode_image(encoded_image: str) -> tuple[bytes, str]:
    encoded_image = remove_data_url_prefix(encoded_image)

    # Remove spaces, tabs and line breaks.
    encoded_image = re.sub(r"\s+", "", encoded_image)
    encoded_image = add_missing_base64_padding(encoded_image)

    try:
        image_bytes = base64.b64decode(
            encoded_image,
            validate=True,
        )
    except (binascii.Error, ValueError) as exc:
        raise ValueError(
            "image_base64 is not valid base64."
        ) from exc

    if not image_bytes:
        raise ValueError("Decoded image is empty.")

    # Keep the inline Gemini request within a safe size.
    if len(image_bytes) > 15 * 1024 * 1024:
        raise ValueError(
            "Image is too large. Maximum supported size is 15 MB."
        )

    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            image.verify()
            image_format = str(image.format or "").upper()
    except Exception as exc:
        raise ValueError(
            "Decoded data is not a valid supported image."
        ) from exc

    mime_types = {
        "PNG": "image/png",
        "JPEG": "image/jpeg",
        "JPG": "image/jpeg",
        "WEBP": "image/webp",
        "GIF": "image/gif",
        "BMP": "image/bmp",
        "TIFF": "image/tiff",
    }

    mime_type = mime_types.get(image_format)

    if not mime_type:
        raise ValueError(
            f"Unsupported image format: {image_format or 'unknown'}."
        )

    return image_bytes, mime_type


# ---------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------

def build_prompt(question: str) -> str:
    return f"""
You are a precise visual question-answering system.

Inspect the provided image carefully. It may contain a chart, table,
invoice, receipt, scanned document, or administrative record.

Question:
{question}

Instructions:

1. Read all relevant values, labels, rows and columns from the image.
2. Do not guess or invent information.
3. Perform any calculation required by the question.
4. For chart totals, include every relevant displayed data value.
5. Do not confuse axis tick labels with actual data values.
6. For tables, inspect every row in the requested column.
7. For invoices and receipts, distinguish:
   - subtotal
   - tax
   - discount
   - grand total
   - balance due
8. If asked for the total including tax, use the final tax-inclusive
   amount rather than the subtotal.
9. Return only the requested answer.
10. Numeric answers must contain only the number.
11. Do not include currency symbols, units, commas used as thousands
    separators, explanations, labels, markdown, or extra text.
12. The answer field must always be a JSON string.

Valid examples:

{{"answer": "4089.35"}}
{{"answer": "97"}}
{{"answer": "March"}}

If the answer genuinely cannot be determined from the image:

{{"answer": ""}}
""".strip()


# ---------------------------------------------------------
# Answer normalization
# ---------------------------------------------------------

def normalize_answer(value: object) -> str:
    if value is None:
        return ""

    if isinstance(value, bool):
        return "true" if value else "false"

    answer = str(value).strip()

    if not answer:
        return ""

    # Remove accidental wrapping quotation marks.
    if (
        len(answer) >= 2
        and answer[0] == answer[-1]
        and answer[0] in {"'", '"'}
    ):
        answer = answer[1:-1].strip()

    # Normalize Unicode minus signs.
    answer = answer.replace("−", "-")

    numeric_pattern = re.compile(
        r"""
        ^\s*
        [₹$€£¥]?\s*
        \(?
        (?P<number>[+-]?\d[\d,]*(?:\.\d+)?)
        \)?
        \s*
        (?:%|[A-Za-z][A-Za-z0-9 ./_-]*)?
        \s*$
        """,
        re.VERBOSE,
    )

    match = numeric_pattern.fullmatch(answer)

    if match:
        number = match.group("number").replace(",", "")

        # Convert financial parentheses to a negative number.
        if (
            "(" in answer
            and ")" in answer
            and not number.startswith("-")
        ):
            number = f"-{number.lstrip('+')}"

        return number.lstrip("+")

    return answer


def parse_response_text(response_text: str) -> str:
    response_text = response_text.strip()

    if not response_text:
        return ""

    # Defensive cleanup in case the model wraps JSON in a code block.
    response_text = re.sub(
        r"^```(?:json)?\s*",
        "",
        response_text,
        flags=re.IGNORECASE,
    )
    response_text = re.sub(
        r"\s*```$",
        "",
        response_text,
    )

    try:
        parsed = json.loads(response_text)
    except json.JSONDecodeError:
        # Last-resort handling for a plain answer.
        return normalize_answer(response_text)

    if not isinstance(parsed, dict):
        return ""

    return normalize_answer(parsed.get("answer"))


# ---------------------------------------------------------
# Gemini processing
# ---------------------------------------------------------

def ask_gemini(
    image_bytes: bytes,
    mime_type: str,
    question: str,
) -> str:
    image_part = types.Part.from_bytes(
        data=image_bytes,
        mime_type=mime_type,
    )

    response_schema = {
        "type": "object",
        "properties": {
            "answer": {
                "type": "string",
                "description": (
                    "Only the requested answer. Numeric answers must "
                    "contain only the raw number without symbols or units."
                ),
            }
        },
        "required": ["answer"],
        "additionalProperties": False,
    }

    model_errors: list[str] = []

    for model_name in GEMINI_MODELS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=[
                    image_part,
                    build_prompt(question),
                ],
                config=types.GenerateContentConfig(
                    temperature=0,
                    response_mime_type="application/json",
                    response_json_schema=response_schema,
                ),
            )

            response_text = (response.text or "").strip()
            answer = parse_response_text(response_text)

            if answer:
                return answer

            model_errors.append(
                f"{model_name}: returned an empty answer"
            )

        except Exception as exc:
            model_errors.append(
                f"{model_name}: {type(exc).__name__}: {exc}"
            )

    raise RuntimeError(
        "All configured Gemini models failed. "
        + " | ".join(model_errors)
    )


# ---------------------------------------------------------
# API routes
# ---------------------------------------------------------

@app.get("/")
def root() -> dict[str, str]:
    return {
        "service": "multimodal-image-qa-api",
        "endpoint": "POST /answer-image",
        "status": "ok",
    }


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.post(
    "/answer-image",
    response_model=ImageQuestionResponse,
)
def answer_image(
    request: ImageQuestionRequest,
) -> ImageQuestionResponse:
    try:
        image_bytes, mime_type = decode_image(
            request.image_base64
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    try:
        answer = ask_gemini(
            image_bytes=image_bytes,
            mime_type=mime_type,
            question=request.question,
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=502,
            detail=str(exc),
        ) from exc

    return ImageQuestionResponse(answer=str(answer))