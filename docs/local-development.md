# Local development

## Requirements

- Windows PowerShell.
- The repository's Python 3.12 environment at `.venv`.
- The lock-managed GPU stack in that environment: PyTorch 2.5.1+cu121,
  torchvision 0.20.1+cu121, Ultralytics 8.3.40 and OpenCV 4.10.0.84.
- `imageio-ffmpeg` 0.8.x in that same environment for browser-ready H.264
  output.

## Synchronize Python dependencies

From the repository root, synchronize the checked-in lockfile into the
FootballVision AI environment:

```powershell
uv sync --python .venv\Scripts\python.exe
```

The `gpu` dependency group is a default group and is recorded in `uv.lock`. A
normal `uv sync` therefore installs the CUDA 12.1 PyTorch wheels and the vision
packages instead of dropping an out-of-lock GPU stack. The CUDA wheel index is
pinned for `torch` and `torchvision`; other packages resolve from PyPI. When
changing Python dependencies, edit `pyproject.toml`, run `uv lock`, then run
this same sync command. Do not use ad hoc `uv pip install` commands or a sync
that omits default groups for this CUDA environment. `uv sync` is scoped to
this repository's `.venv`; do not point it at another project environment.

## CPU-only inference

The computer-vision CLI can run inference on CPU by setting `--device cpu`.
For example, from the repository root:

```powershell
. .\scripts\local-env.ps1
.\.venv\Scripts\python.exe -m footballvision_cv.cli .data\cv-smoke\sample.mp4 `
  --weights .data\cv-smoke\yolo11n.pt `
  --annotated-output .data\local\cpu-annotated.mp4 `
  --results-jsonl .data\local\cpu-tracking.jsonl `
  --device cpu
```

This mode does not require an NVIDIA GPU or CUDA driver at runtime. The
reproducible project lock still installs the CUDA-enabled PyTorch wheel, so it
is not a smaller CPU-only package installation. The dashboard currently
defaults jobs to `cuda:0`; CPU inference is available through the CLI or an API
analysis configuration with `device` set to `cpu`.
- Node.js 22.12 or newer and npm for the React development server. Node 24 was
  used for the Version 1 verification.
- A local YOLO11n checkpoint. This workstation currently uses
  `.data/cv-smoke/yolo11n.pt`.

The 6 GB RTX 4050 is addressed as CUDA device `cuda:0`. The dashboard starts
with the provisional crop at image size 1280, global confidence 0.25, ball
confidence 0.10, and the IoU tracker. The region is specific to the prepared
match and can be edited in the configuration form. Full-frame and tiled modes
are also available. Tiled ball detection remains experimental.

## Start the application

Open three PowerShell terminals at the repository root. Dot-source the local
environment helper in each terminal:

```powershell
. .\scripts\local-env.ps1
```

In terminal one, start the API:

```powershell
.\.venv\Scripts\python.exe -m uvicorn footballvision.api.main:app --host 127.0.0.1 --port 8000
```

In terminal two, start the worker:

```powershell
.\.venv\Scripts\python.exe -m footballvision_worker
```

In terminal three, start the dashboard:

```powershell
Set-Location frontend
npm.cmd run dev -- --host 127.0.0.1
```

Open `http://127.0.0.1:5173/`. The Vite development server proxies `/api` to
the API on port 8000. Start the API and worker with the same environment
variables so they share the database, uploads, analysis artifacts, and
Ultralytics settings directory.

The helper only sets local environment variables. It does not activate or
install another Python environment. It keeps commands pointed at the repository
`.venv` and Ultralytics configuration under `.data/local/` rather than the user
profile.

## Local data and job behavior

The helper defaults to `.data/local/`:

- `footballvision.sqlite3`: persistent matches, jobs, configurations, progress,
  error records and artifact paths.
- `uploads/`: original uploaded videos.
- `analysis/`: annotated MP4, raw detections JSONL, tracked detections JSONL,
  team assignments JSON and summary JSON.
- `ultralytics/`: local Ultralytics settings.

Uploads are validated by extension, content type, size and container signature.
CUDA inference runs in the separate worker process. Job progress is updated by
decoded frame, cancellation is observed at a cooperative checkpoint, and a
failed or cancelled job can be retried as another attempt. The worker retries
jobs left running for more than five minutes after a worker crash. Run one
worker process at a time.

The worker encodes processed video as H.264/AVC with `yuv420p` and MP4
fast-start metadata. The intermediate MPEG-4 Part 2 output is removed after a
successful encode. A failed conversion fails the job and leaves no incomplete
browser artifact. The API serves source video at
`GET /api/v1/matches/{match_id}/video` and exposes job artifacts from the
artifact URLs returned with each analysis run. Raw detections have no tracker
IDs; tracking results contain the tracker's assignments. The summary records
the run configuration, detector provenance, output codec and conversion time.
For a saved pre-H.264 result, run this from the repository root after dot-
sourcing `scripts/local-env.ps1`:

```powershell
$source = '.data\version-1-local\analysis\matches\<match-id>\runs\<job-id>\attempt-1\annotated.mp4'
.\.venv\Scripts\python.exe scripts\convert_video_for_browser.py $source
```

The converter writes `annotated.browser.mp4` beside the source, keeps the
original unchanged, and does not run YOLO. The existing annotated-video API
URL serves that sidecar when it exists and retains HTTP byte-range support.

## Verification commands

Run the Python tests and checks from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest -p no:cacheprovider -q
.\.venv\Scripts\python.exe -m ruff format --check --no-cache backend/src backend/tests worker/src worker/tests ml/tests
.\.venv\Scripts\python.exe -m ruff check --no-cache backend/src backend/tests worker/src worker/tests ml/tests
.\.venv\Scripts\python.exe -m mypy --cache-dir (Join-Path $env:TEMP 'footballvision-mypy-cache') backend/src worker/src ml/scripts
```

Run the frontend checks from `frontend/`:

```powershell
npm.cmd test
npm.cmd run lint
npm.cmd run typecheck
npm.cmd run build
```

## Current product limits

The current dashboard operates in camera pixels. Its occupancy map is an
accumulation of tracked player foot points and is shown only when the user
marks the camera stable. It is not a pitch occupancy map. Team-color grouping
is unsupervised. Manual identity labels for the 30 prepared frames are still
needed before tracking identity quality or detector accuracy can be scored.
