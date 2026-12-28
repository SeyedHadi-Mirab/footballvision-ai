"""FastAPI application entry point."""

from __future__ import annotations

from typing import Annotated

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from footballvision.config import AppConfig
from footballvision.infrastructure.job_queue import InMemoryJobQueue
from footballvision.infrastructure.repositories import InMemoryMatchRepository
from footballvision.infrastructure.storage import LocalFilesystemStorage
from footballvision.jobs.service import (
    InMemoryJobRepository,
    InvalidJobTransitionError,
    JobNotFoundError,
    JobService,
)
from footballvision.matches.service import (
    MatchNotFoundError,
    MatchService,
)
from footballvision.matches.validation import (
    UploadValidationError,
    VideoUploadValidator,
)


class AnalysisRunCreate(BaseModel):
    run_id: str | None = None
    configuration: dict[str, object] = {}


def create_app(
    *,
    config: AppConfig | None = None,
) -> FastAPI:
    settings = config or AppConfig.from_environment()
    app = FastAPI(title="FootballVision API")

    app.state.matches = InMemoryMatchRepository()
    app.state.jobs = InMemoryJobRepository()
    app.state.storage = LocalFilesystemStorage(settings.local_storage_root)
    app.state.job_queue = InMemoryJobQueue()
    app.state.match_service = MatchService(app.state.matches, app.state.storage)
    app.state.job_service = JobService(
        app.state.jobs,
        app.state.job_queue,
        app.state.matches,
    )
    app.state.validator = VideoUploadValidator(settings.max_upload_bytes)

    @app.exception_handler(MatchNotFoundError)
    async def match_not_found_handler(_request: object, exc: MatchNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(JobNotFoundError)
    async def job_not_found_handler(_request: object, exc: JobNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(InvalidJobTransitionError)
    async def invalid_transition_handler(
        _request: object,
        exc: InvalidJobTransitionError,
    ) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(UploadValidationError)
    async def upload_validation_handler(
        _request: object,
        exc: UploadValidationError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content={
                "detail": {
                    "code": exc.code,
                    "message": exc.message,
                }
            },
        )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "healthy"}

    @app.post("/api/v1/matches", status_code=201)
    async def upload_match(
        file: Annotated[UploadFile, File()],
        title: Annotated[str | None, Form()] = None,
    ) -> dict[str, object]:
        validated = await app.state.validator.validate(file)
        match = await app.state.match_service.create(
            title=title,
            original_filename=validated.filename,
            content_type=validated.content_type,
            media_format=validated.media_format,
            size_bytes=validated.size_bytes,
            source=file.file,
        )
        return match.to_response()

    @app.get("/api/v1/matches")
    def list_matches() -> dict[str, object]:
        matches = app.state.match_service.list()
        return {"items": [match.to_response() for match in matches], "total": len(matches)}

    @app.get("/api/v1/matches/{match_id}")
    def get_match(match_id: str) -> dict[str, object]:
        return app.state.match_service.get(match_id).to_response()

    @app.post("/api/v1/matches/{match_id}/analysis-runs", status_code=202)
    def create_analysis_job(
        match_id: str,
        request: AnalysisRunCreate | None = None,
    ) -> dict[str, object]:
        request = request or AnalysisRunCreate()
        job = app.state.job_service.create(
            match_id,
            request.configuration,
            run_id=request.run_id,
        )
        return job.to_response()

    @app.get("/api/v1/analysis-runs/{job_id}")
    def get_analysis_job(job_id: str) -> dict[str, object]:
        return app.state.job_service.get(job_id).to_response()

    @app.post("/api/v1/analysis-runs/{job_id}/retry", status_code=202)
    def retry_analysis_job(job_id: str) -> dict[str, object]:
        return app.state.job_service.retry(job_id).to_response()

    @app.post("/api/v1/analysis-runs/{job_id}/cancel", status_code=202)
    def cancel_analysis_job(job_id: str) -> dict[str, object]:
        return app.state.job_service.cancel(job_id).to_response()

    return app


app = create_app()
