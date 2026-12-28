"""FastAPI application entry point."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from footballvision.config import AppConfig
from footballvision.infrastructure.job_queue import SqliteJobQueue
from footballvision.infrastructure.repositories import SqliteMatchRepository
from footballvision.infrastructure.storage import LocalFilesystemStorage
from footballvision.jobs.service import (
    InvalidJobTransitionError,
    JobNotFoundError,
    JobService,
    SqliteJobRepository,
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
    configuration: dict[str, object] = Field(default_factory=dict)


def create_app(
    *,
    config: AppConfig | None = None,
) -> FastAPI:
    settings = config or AppConfig.from_environment()
    app = FastAPI(title="FootballVision API")

    app.state.matches = SqliteMatchRepository(settings.database_path)
    app.state.jobs = SqliteJobRepository(settings.database_path)
    app.state.storage = LocalFilesystemStorage(settings.local_storage_root)
    app.state.job_queue = SqliteJobQueue(settings.database_path)
    app.state.job_queue.reconcile()
    app.state.config = settings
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

    @app.get("/api/v1/matches/{match_id}/video", response_model=None)
    def get_original_video(match_id: str) -> FileResponse | JSONResponse:
        match = app.state.match_service.get(match_id)
        path = Path(match.storage_path)
        if not path.is_file():
            return JSONResponse(status_code=404, content={"detail": "Original video is missing"})
        return FileResponse(
            path,
            media_type=match.content_type,
            filename=match.original_filename,
            content_disposition_type="inline",
        )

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

    @app.get("/api/v1/matches/{match_id}/analysis-runs")
    def list_analysis_jobs(match_id: str) -> dict[str, object]:
        app.state.match_service.get(match_id)
        jobs = app.state.job_service.list_for_match(match_id)
        return {"items": [job.to_response() for job in jobs], "total": len(jobs)}

    @app.get("/api/v1/analysis-runs/{job_id}/artifacts/{artifact_name}", response_model=None)
    def get_analysis_artifact(job_id: str, artifact_name: str) -> FileResponse | JSONResponse:
        job = app.state.job_service.get(job_id)
        relative = job.artifacts.get(artifact_name)
        if relative is None:
            return JSONResponse(status_code=404, content={"detail": "Artifact was not found"})
        root = app.state.config.analysis_root.resolve()
        path = (root / relative).resolve()
        if root not in path.parents or not path.is_file():
            return JSONResponse(status_code=404, content={"detail": "Artifact is unavailable"})
        if artifact_name == "annotated_video" and path.suffix.lower() == ".mp4":
            browser_path = path.with_name(f"{path.stem}.browser{path.suffix}").resolve()
            if root in browser_path.parents and browser_path.is_file():
                path = browser_path
        media_type = "video/mp4" if artifact_name == "annotated_video" else "application/jsonl"
        if artifact_name.endswith("json"):
            media_type = "application/json"
        return FileResponse(
            path,
            media_type=media_type,
            filename=None if artifact_name == "annotated_video" else path.name,
            content_disposition_type="inline"
            if artifact_name == "annotated_video"
            else "attachment",
        )

    @app.post("/api/v1/analysis-runs/{job_id}/retry", status_code=202)
    def retry_analysis_job(job_id: str) -> dict[str, object]:
        return app.state.job_service.retry(job_id).to_response()

    @app.post("/api/v1/analysis-runs/{job_id}/cancel", status_code=202)
    def cancel_analysis_job(job_id: str) -> dict[str, object]:
        return app.state.job_service.cancel(job_id).to_response()

    return app


app = create_app()
