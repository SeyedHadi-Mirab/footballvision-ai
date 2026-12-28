"""Minimal FastAPI application entry point."""

from fastapi import FastAPI

app = FastAPI(title="FootballVision API")


@app.get("/health")
def health() -> dict[str, str]:
    """Report that the API process is responsive."""
    return {"status": "healthy"}
