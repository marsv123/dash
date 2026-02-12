"""Standardized error responses for DASH API."""

from fastapi.responses import JSONResponse


def error_response(status_code: int, message: str) -> JSONResponse:
    """Return a standardized JSON error response."""
    return JSONResponse(
        status_code=status_code,
        content={"error": message, "status_code": status_code},
    )
