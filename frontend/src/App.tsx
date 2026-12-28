import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import AnnotationWorkspace from './AnnotationWorkspace';

type Match = {
  id: string;
  title: string;
  original_filename: string;
  media_format: string;
  size_bytes: number;
  created_at: string;
};
type JobStatus = 'queued' | 'running' | 'succeeded' | 'failed' | 'cancelled';
type Job = {
  id: string;
  run_id: string;
  match_id: string;
  status: JobStatus;
  configuration: Record<string, unknown>;
  attempt: number;
  progress: {
    processed_frames: number;
    total_frames: number;
    fraction: number;
  };
  artifacts: Record<string, string>;
  error: { code: string; message: string; retryable: boolean } | null;
  created_at: string;
};
type Detection = {
  object_class: string;
  confidence: number;
  box: { x_min: number; y_min: number; x_max: number; y_max: number };
  track_id: number | null;
};
type Frame = { frame_index: number; detections: Detection[] };
type TeamData = {
  status: string;
  assignments: {
    track_id: number;
    team_id: 'team_a' | 'team_b';
    confidence: number;
  }[];
};
type Summary = {
  metrics?: { frame_count?: number; detection_count?: number };
  video?: { fps?: number; frame_width?: number; frame_height?: number };
  provenance?: Record<string, unknown>;
  tracking?: Record<string, unknown>;
  run?: { processing_seconds?: number; peak_gpu_memory_mib?: number | null };
  configuration?: Record<string, unknown>;
};

const apiBase = import.meta.env.VITE_API_BASE_URL ?? '';
const proposedRegion = { left: 0, top: 272, right: 1918, bottom: 946 };
const emptyFrames: Frame[] = [];

function formatDuration(seconds: number | null): string {
  if (seconds === null || !Number.isFinite(seconds))
    return 'Duration unavailable';
  const total = Math.floor(seconds);
  const minutes = Math.floor(total / 60);
  const remainder = String(total % 60).padStart(2, '0');
  return `${minutes}:${remainder}`;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${apiBase}${path}`, init);
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try {
      const body = await response.json();
      if (typeof body.detail === 'string') message = body.detail;
      else if (body.detail && typeof body.detail.message === 'string')
        message = body.detail.message;
    } catch {
      // Keep the HTTP status when an error response is not JSON.
    }
    throw new Error(message);
  }
  return (await response.json()) as T;
}

async function readJsonl(url: string): Promise<Frame[]> {
  const response = await fetch(`${apiBase}${url}`);
  if (!response.ok)
    throw new Error(`Could not load tracking artifact (${response.status})`);
  const text = await response.text();
  return text
    .split(/\r?\n/)
    .filter(Boolean)
    .map((line) => JSON.parse(line) as { type: string } & Frame)
    .filter((record) => record.type === 'frame')
    .map(({ frame_index, detections }) => ({ frame_index, detections }));
}

export default function App() {
  const [page, setPage] = useState<'dashboard' | 'annotation'>('dashboard');
  const [matches, setMatches] = useState<Match[]>([]);
  const [jobsMatchId, setJobsMatchId] = useState('');
  const [selectedMatchId, setSelectedMatchId] = useState('');
  const [jobs, setJobs] = useState<Job[]>([]);
  const [selectedJobId, setSelectedJobId] = useState('');
  const [error, setError] = useState('');
  const [loadingMatches, setLoadingMatches] = useState(true);
  const [busy, setBusy] = useState(false);
  const [upload, setUpload] = useState<File | null>(null);
  const [title, setTitle] = useState('');
  const [mode, setMode] = useState<'full' | 'crop' | 'tiled'>('crop');
  const [imageSize, setImageSize] = useState(1280);
  const [region, setRegion] = useState(proposedRegion);
  const [tracker, setTracker] = useState<'iou' | 'confidence'>('iou');
  const [cameraStable, setCameraStable] = useState(true);
  const [teamFilter, setTeamFilter] = useState('all');
  const [selectedTrack, setSelectedTrack] = useState('');
  const [trackingFrames, setTrackingFrames] = useState<Frame[]>([]);
  const [teams, setTeams] = useState<TeamData | null>(null);
  const [summary, setSummary] = useState<Summary | null>(null);
  const [artifactJobId, setArtifactJobId] = useState('');
  const [artifactAttempt, setArtifactAttempt] = useState(0);
  const [currentFrame, setCurrentFrame] = useState(0);
  const [originalDuration, setOriginalDuration] = useState<number | null>(null);
  const [processedDuration, setProcessedDuration] = useState<number | null>(
    null,
  );
  const [originalPlaybackError, setOriginalPlaybackError] = useState('');
  const [processedPlaybackError, setProcessedPlaybackError] = useState('');
  const [rawCount, setRawCount] = useState<number | null>(null);
  const heatmap = useRef<HTMLCanvasElement>(null);

  const selectedMatch = matches.find((match) => match.id === selectedMatchId);
  const selectedJob =
    jobsMatchId === selectedMatchId
      ? (jobs.find((job) => job.id === selectedJobId) ?? jobs[0])
      : undefined;
  const artifactReady =
    selectedJob?.status === 'succeeded' &&
    artifactJobId === selectedJob.id &&
    artifactAttempt === selectedJob.attempt;
  const activeTrackingFrames = artifactReady ? trackingFrames : emptyFrames;
  const activeTeams = artifactReady ? teams : null;
  const activeSummary = artifactReady ? summary : null;
  const activeRawCount = artifactReady ? rawCount : null;
  const selectedJobStatus = selectedJob?.status;
  const selectedTrackingUrl = selectedJob?.artifacts.tracking;
  const selectedTeamUrl = selectedJob?.artifacts.team_assignments;
  const selectedSummaryUrl = selectedJob?.artifacts.summary;
  const selectedRawUrl = selectedJob?.artifacts.raw_detections;
  const teamByTrack = useMemo(
    () =>
      new Map(
        (activeTeams?.assignments ?? []).map((assignment) => [
          assignment.track_id,
          assignment.team_id,
        ]),
      ),
    [activeTeams],
  );
  const allTrackIds = useMemo(() => {
    const ids = new Set<number>();
    for (const frame of activeTrackingFrames) {
      for (const detection of frame.detections) {
        if (detection.object_class === 'player' && detection.track_id !== null)
          ids.add(detection.track_id);
      }
    }
    return [...ids].sort((a, b) => a - b);
  }, [activeTrackingFrames]);
  const visibleTrackIds = allTrackIds.filter((id) => {
    if (teamFilter === 'all') return true;
    return (teamByTrack.get(id) ?? 'unassigned') === teamFilter;
  });
  const video = activeSummary?.video;
  const selectedCameraStable =
    selectedJob?.configuration.camera_stable === true;

  const currentPoints = activeTrackingFrames
    .filter((frame) => frame.frame_index <= currentFrame)
    .flatMap((frame) =>
      frame.detections
        .filter(
          (detection) =>
            detection.track_id === Number(selectedTrack) &&
            detection.object_class === 'player',
        )
        .map((detection) => ({
          x: (detection.box.x_min + detection.box.x_max) / 2,
          y: detection.box.y_max,
        })),
    );

  const refreshMatches = useCallback(async () => {
    try {
      const result = await request<{ items: Match[] }>('/api/v1/matches');
      setMatches(result.items);
      setSelectedMatchId((current) => current || result.items[0]?.id || '');
      setLoadingMatches(false);
    } catch (caught) {
      setLoadingMatches(false);
      throw caught;
    }
  }, []);

  const refreshJobs = useCallback(async (matchId: string) => {
    const result = await request<{ items: Job[] }>(
      `/api/v1/matches/${matchId}/analysis-runs`,
    );
    setJobs(result.items);
    setJobsMatchId(matchId);
    setSelectedJobId((current) =>
      current && result.items.some((job) => job.id === current)
        ? current
        : (result.items[0]?.id ?? ''),
    );
  }, []);

  useEffect(() => {
    const initial = window.setTimeout(() => {
      void refreshMatches().catch((caught: unknown) =>
        setError(String(caught)),
      );
    }, 0);
    const interval = window.setInterval(() => {
      void refreshMatches().catch((caught: unknown) =>
        setError(String(caught)),
      );
    }, 5000);
    return () => {
      window.clearTimeout(initial);
      window.clearInterval(interval);
    };
  }, [refreshMatches]);

  useEffect(() => {
    if (!selectedMatchId) return;
    const matchId = selectedMatchId;
    const initial = window.setTimeout(() => {
      void refreshJobs(matchId).catch((caught: unknown) =>
        setError(String(caught)),
      );
    }, 0);
    const interval = window.setInterval(() => {
      void refreshJobs(matchId).catch((caught: unknown) =>
        setError(String(caught)),
      );
    }, 1600);
    return () => {
      window.clearTimeout(initial);
      window.clearInterval(interval);
    };
  }, [refreshJobs, selectedMatchId]);

  useEffect(() => {
    if (!selectedJobId || selectedJobStatus !== 'succeeded') return;
    const jobId = selectedJobId;
    const jobAttempt = selectedJob?.attempt ?? 1;
    let active = true;
    void (async () => {
      const entries = await Promise.all([
        selectedTrackingUrl
          ? readJsonl(selectedTrackingUrl)
          : Promise.resolve([]),
        selectedTeamUrl
          ? request<TeamData>(selectedTeamUrl)
          : Promise.resolve(null),
        selectedSummaryUrl
          ? request<Summary>(selectedSummaryUrl)
          : Promise.resolve(null),
        selectedRawUrl
          ? fetch(`${apiBase}${selectedRawUrl}`).then((response) =>
              response.text(),
            )
          : Promise.resolve(''),
      ]);
      if (!active) return;
      setTrackingFrames(entries[0]);
      setTeams(entries[1]);
      setSummary(entries[2]);
      setArtifactJobId(jobId);
      setArtifactAttempt(jobAttempt);
      setCurrentFrame(0);
      if (entries[3]) {
        setRawCount(
          entries[3]
            .split(/\r?\n/)
            .filter((line) => line && JSON.parse(line).type === 'frame')
            .reduce(
              (count, line) => count + JSON.parse(line).detections.length,
              0,
            ),
        );
      }
    })().catch((caught: unknown) => {
      if (active) setError(`Could not read run artifacts: ${String(caught)}`);
    });
    return () => {
      active = false;
    };
  }, [
    selectedJobId,
    selectedJob?.attempt,
    selectedJobStatus,
    selectedTrackingUrl,
    selectedTeamUrl,
    selectedSummaryUrl,
    selectedRawUrl,
  ]);

  useEffect(() => {
    const canvas = heatmap.current;
    const width = video?.frame_width;
    const height = video?.frame_height;
    if (!canvas || !width || !height) return;
    const context = canvas.getContext('2d');
    if (!context) return;
    const heatWidth = 360;
    const heatHeight = Math.max(120, Math.round((heatWidth * height) / width));
    canvas.width = heatWidth;
    canvas.height = heatHeight;
    const cells = new Uint32Array(heatWidth * heatHeight);
    let maximum = 0;
    for (const frame of activeTrackingFrames) {
      for (const detection of frame.detections) {
        const id = detection.track_id;
        if (detection.object_class !== 'player' || id === null) continue;
        if (
          teamFilter !== 'all' &&
          (teamByTrack.get(id) ?? 'unassigned') !== teamFilter
        )
          continue;
        const x = Math.max(
          0,
          Math.min(
            heatWidth - 1,
            Math.floor(
              ((detection.box.x_min + detection.box.x_max) / 2 / width) *
                heatWidth,
            ),
          ),
        );
        const y = Math.max(
          0,
          Math.min(
            heatHeight - 1,
            Math.floor((detection.box.y_max / height) * heatHeight),
          ),
        );
        const index = y * heatWidth + x;
        cells[index] += 1;
        maximum = Math.max(maximum, cells[index]);
      }
    }
    context.fillStyle = '#07120e';
    context.fillRect(0, 0, heatWidth, heatHeight);
    const image = context.createImageData(heatWidth, heatHeight);
    for (let index = 0; index < cells.length; index += 1) {
      if (!cells[index]) continue;
      const intensity = Math.sqrt(cells[index] / maximum);
      const pixel = index * 4;
      image.data[pixel] = 204;
      image.data[pixel + 1] = 244;
      image.data[pixel + 2] = 115;
      image.data[pixel + 3] = Math.round(25 + intensity * 220);
    }
    context.putImageData(image, 0, 0);
  }, [
    activeTrackingFrames,
    teamByTrack,
    teamFilter,
    video?.frame_width,
    video?.frame_height,
  ]);

  async function uploadMatch(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!upload) return;
    setBusy(true);
    setError('');
    try {
      const form = new FormData();
      form.append('file', upload);
      if (title.trim()) form.append('title', title.trim());
      const match = await request<Match>('/api/v1/matches', {
        method: 'POST',
        body: form,
      });
      setUpload(null);
      setTitle('');
      await refreshMatches();
      setSelectedMatchId(match.id);
    } catch (caught) {
      setError(String(caught));
    } finally {
      setBusy(false);
    }
  }

  async function startAnalysis(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!selectedMatch) return;
    if (
      mode !== 'full' &&
      (region.left < 0 ||
        region.top < 0 ||
        region.right <= region.left ||
        region.bottom <= region.top)
    ) {
      setError(
        'The selected region must have non-negative coordinates and positive width and height.',
      );
      return;
    }
    setBusy(true);
    setError('');
    const configuration = {
      mode,
      ...(mode === 'full' ? {} : { region }),
      image_size: imageSize,
      device: 'cuda:0',
      weights: '.data/cv-smoke/yolo11n.pt',
      confidence_threshold: 0.25,
      ball_confidence_threshold: 0.1,
      tracker,
      camera_stable: cameraStable,
      ...(mode === 'tiled'
        ? { tile_width: 768, tile_height: 384, overlap: 0.25 }
        : {}),
    };
    try {
      const job = await request<Job>(
        `/api/v1/matches/${selectedMatch.id}/analysis-runs`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ configuration }),
        },
      );
      setSelectedJobId(job.id);
      await refreshJobs(selectedMatch.id);
    } catch (caught) {
      setError(String(caught));
    } finally {
      setBusy(false);
    }
  }

  async function changeJobState(action: 'cancel' | 'retry') {
    if (!selectedJob) return;
    setError('');
    try {
      const job = await request<Job>(
        `/api/v1/analysis-runs/${selectedJob.id}/${action}`,
        {
          method: 'POST',
        },
      );
      setJobs((current) =>
        current.map((item) => (item.id === job.id ? job : item)),
      );
    } catch (caught) {
      setError(String(caught));
    }
  }

  if (page === 'annotation') {
    return (
      <>
        <button className="back-dashboard" onClick={() => setPage('dashboard')}>
          ← Match dashboard
        </button>
        <AnnotationWorkspace />
      </>
    );
  }

  const formatBytes = (size: number) =>
    `${(size / (1024 * 1024)).toFixed(1)} MB`;
  const progressPercent = selectedJob?.progress.total_frames
    ? Math.min(
        100,
        (selectedJob.progress.processed_frames /
          selectedJob.progress.total_frames) *
          100,
      )
    : 0;

  return (
    <main className="dashboard-shell">
      <header className="dashboard-topbar">
        <div className="brand">
          <span className="brand-mark">FV</span>
          <span>
            FOOTBALLVISION <b>AI</b>
          </span>
        </div>
        <div className="topbar-actions">
          <span className="local-indicator">
            <i /> Local analysis
          </span>
          <button
            className="quiet-button"
            onClick={() => setPage('annotation')}
          >
            Ground-truth workspace
          </button>
        </div>
      </header>
      <div className="dashboard-layout">
        <aside className="match-sidebar">
          <div className="sidebar-title">
            <span>WORKSPACE</span>
            <b>Matches</b>
          </div>
          <div className="match-list">
            {matches.map((match) => (
              <button
                key={match.id}
                className={`match-list-item ${selectedMatchId === match.id ? 'selected' : ''}`}
                onClick={() => setSelectedMatchId(match.id)}
              >
                <span className="match-list-icon">◫</span>
                <span className="match-list-copy">
                  <b>{match.title}</b>
                  <small>{match.original_filename}</small>
                </span>
              </button>
            ))}
            {!matches.length && (
              <p className="sidebar-empty">
                {loadingMatches
                  ? 'Loading match library…'
                  : 'Upload a match to start a local analysis.'}
              </p>
            )}
          </div>
          <form
            className="upload-card"
            onSubmit={(event) => void uploadMatch(event)}
          >
            <p className="eyebrow">ADD VIDEO</p>
            <label className="upload-drop">
              <input
                aria-label="Choose match video"
                type="file"
                accept=".mp4,.m4v,.mov,.mkv,.webm,.avi,video/*"
                onChange={(event) =>
                  setUpload(event.currentTarget.files?.[0] ?? null)
                }
              />
              <span className="upload-plus">＋</span>
              <span>{upload?.name ?? 'Choose local video'}</span>
            </label>
            <input
              className="title-input"
              aria-label="Match title"
              placeholder="Match title (optional)"
              value={title}
              onChange={(event) => setTitle(event.target.value)}
            />
            <button
              className="primary-button full-width"
              disabled={!upload || busy}
            >
              {busy ? 'Uploading…' : 'Upload match'}
            </button>
          </form>
          <div className="sidebar-footer">
            <i /> Stored on this computer
          </div>
        </aside>

        <section className="dashboard-main">
          {error && (
            <div className="error-banner" role="alert">
              <span>{error}</span>
              <button aria-label="Dismiss error" onClick={() => setError('')}>
                ×
              </button>
            </div>
          )}
          <section className="page-heading">
            <div>
              <p className="eyebrow">MATCH ANALYSIS / VERSION 1</p>
              <h1>{selectedMatch?.title ?? 'Your match library'}</h1>
              <p>
                Run the local vision pipeline and review its versioned outputs.
              </p>
            </div>
            {selectedMatch && (
              <div className="match-meta">
                <span>{selectedMatch.media_format.toUpperCase()}</span>
                <span>{formatBytes(selectedMatch.size_bytes)}</span>
                <span>
                  {new Date(selectedMatch.created_at).toLocaleDateString()}
                </span>
              </div>
            )}
          </section>

          {selectedMatch ? (
            <>
              <section className="analysis-config panel">
                <div className="panel-heading">
                  <div>
                    <p className="eyebrow">NEW ANALYSIS</p>
                    <h2>Configure inference</h2>
                  </div>
                  <span className="gpu-chip">
                    <i /> CUDA · Device 0
                  </span>
                </div>
                <form
                  className="config-grid"
                  onSubmit={(event) => void startAnalysis(event)}
                >
                  <label>
                    Inference mode
                    <select
                      value={mode}
                      onChange={(event) =>
                        setMode(event.target.value as typeof mode)
                      }
                    >
                      <option value="crop">Pitch crop</option>
                      <option value="full">Full frame</option>
                      <option value="tiled">Overlapping tiles</option>
                    </select>
                  </label>
                  <label>
                    Image size
                    <select
                      value={imageSize}
                      onChange={(event) =>
                        setImageSize(Number(event.target.value))
                      }
                    >
                      <option value={960}>960 px</option>
                      <option value={1280}>1280 px</option>
                    </select>
                  </label>
                  <label>
                    Tracker
                    <select
                      value={tracker}
                      onChange={(event) =>
                        setTracker(event.target.value as typeof tracker)
                      }
                    >
                      <option value="iou">IoU baseline</option>
                      <option value="confidence">
                        Two-pass (experimental)
                      </option>
                    </select>
                  </label>
                  <div className="config-summary">
                    <span>
                      Global confidence <b>0.25</b>
                    </span>
                    <span>
                      Ball threshold <b>0.10</b>
                    </span>
                    {mode !== 'full' && (
                      <span>
                        Region{' '}
                        <b>
                          {region.left}, {region.top} → {region.right},{' '}
                          {region.bottom}
                        </b>
                      </span>
                    )}
                    {mode === 'tiled' && (
                      <span>
                        Tiles <b>768 × 384 · 25% overlap</b>
                      </span>
                    )}
                  </div>
                  {mode !== 'full' && (
                    <div
                      className="region-config"
                      aria-label="Pitch region coordinates"
                    >
                      {(['left', 'top', 'right', 'bottom'] as const).map(
                        (edge) => (
                          <label key={edge}>
                            {edge}
                            <input
                              aria-label={`Region ${edge}`}
                              type="number"
                              min="0"
                              value={region[edge]}
                              onChange={(event) =>
                                setRegion((current) => ({
                                  ...current,
                                  [edge]: Number(event.target.value),
                                }))
                              }
                            />
                          </label>
                        ),
                      )}
                    </div>
                  )}
                  <label className="stable-check">
                    <input
                      type="checkbox"
                      checked={cameraStable}
                      onChange={(event) =>
                        setCameraStable(event.target.checked)
                      }
                    />{' '}
                    Camera is stable for occupancy view
                  </label>
                  <button
                    className="primary-button start-button"
                    disabled={busy}
                  >
                    {busy ? 'Submitting…' : 'Start GPU analysis'}
                    <span>↗</span>
                  </button>
                </form>
              </section>

              <section className="run-section">
                <div className="section-heading">
                  <div>
                    <p className="eyebrow">PROCESSING</p>
                    <h2>Analysis runs</h2>
                  </div>
                  <span>{jobs.length} runs</span>
                </div>
                {jobsMatchId !== selectedMatchId ? (
                  <div className="empty-panel">Loading analysis runs…</div>
                ) : jobs.length ? (
                  jobs.map((job) => (
                    <button
                      key={job.id}
                      className={`run-row ${selectedJobId === job.id ? 'active' : ''}`}
                      onClick={() => setSelectedJobId(job.id)}
                    >
                      <span className={`status-dot status-${job.status}`} />
                      <span className="run-info">
                        <b>
                          {String(job.configuration.mode ?? 'full')} ·{' '}
                          {String(job.configuration.image_size ?? 'default')}
                        </b>
                        <small>
                          Attempt {job.attempt} ·{' '}
                          {new Date(job.created_at).toLocaleString()}
                        </small>
                      </span>
                      <span
                        className={`status-label status-text-${job.status}`}
                      >
                        {job.status}
                      </span>
                      <span className="run-progress">
                        {job.progress.processed_frames}
                        {job.progress.total_frames
                          ? ` / ${job.progress.total_frames}`
                          : ''}{' '}
                        frames
                      </span>
                    </button>
                  ))
                ) : (
                  <div className="empty-panel">
                    No runs yet. Configure an analysis to create the first job.
                  </div>
                )}
              </section>

              {selectedJob && (
                <section className="results-section">
                  <div className="section-heading">
                    <div>
                      <p className="eyebrow">RUN DETAILS</p>
                      <h2>Review results</h2>
                    </div>
                    <div className="job-actions">
                      {(selectedJob.status === 'queued' ||
                        selectedJob.status === 'running') && (
                        <button
                          className="quiet-button"
                          onClick={() => void changeJobState('cancel')}
                        >
                          Cancel job
                        </button>
                      )}
                      {(selectedJob.status === 'failed' ||
                        selectedJob.status === 'cancelled') &&
                        selectedJob.error?.retryable !== false && (
                          <button
                            className="quiet-button"
                            onClick={() => void changeJobState('retry')}
                          >
                            Retry run
                          </button>
                        )}
                      {selectedJob.artifacts.raw_detections && (
                        <a
                          className="quiet-button link-button"
                          href={`${apiBase}${selectedJob.artifacts.raw_detections}`}
                        >
                          Raw detections
                        </a>
                      )}
                      {selectedJob.artifacts.tracking && (
                        <a
                          className="quiet-button link-button"
                          href={`${apiBase}${selectedJob.artifacts.tracking}`}
                        >
                          Tracking JSONL
                        </a>
                      )}
                    </div>
                  </div>

                  {(selectedJob.status === 'queued' ||
                    selectedJob.status === 'running') && (
                    <div className="progress-panel">
                      <div className="progress-caption">
                        <b>
                          {selectedJob.status === 'queued'
                            ? 'Waiting for the local worker'
                            : 'CUDA inference in progress'}
                        </b>
                        <span>
                          {selectedJob.progress.processed_frames}
                          {selectedJob.progress.total_frames
                            ? ` / ${selectedJob.progress.total_frames} frames`
                            : ' frames'}
                        </span>
                      </div>
                      <div className="progress-track">
                        <i style={{ width: `${progressPercent}%` }} />
                      </div>
                      <small>
                        Progress is counted from decoded frames. The API remains
                        available while the worker runs.
                      </small>
                    </div>
                  )}
                  {selectedJob.status === 'failed' && (
                    <div className="job-error">
                      <b>
                        Analysis failed ·{' '}
                        {selectedJob.error?.code ?? 'worker_error'}
                      </b>
                      <span>
                        {selectedJob.error?.message ??
                          'The worker reported an error.'}
                      </span>
                    </div>
                  )}
                  {selectedJob.status === 'cancelled' && (
                    <div className="cancelled-note">
                      Run cancelled after{' '}
                      {selectedJob.progress.processed_frames} processed frames.
                      Its input video remains in the match library.
                    </div>
                  )}

                  {selectedJob.status === 'succeeded' && (
                    <>
                      <div className="metric-row">
                        <article>
                          <span>Frames processed</span>
                          <b>
                            {activeSummary?.metrics?.frame_count?.toLocaleString() ??
                              '—'}
                          </b>
                        </article>
                        <article>
                          <span>Raw detections</span>
                          <b>{activeRawCount?.toLocaleString() ?? '—'}</b>
                        </article>
                        <article>
                          <span>Tracked outputs</span>
                          <b>
                            {activeSummary?.metrics?.detection_count?.toLocaleString() ??
                              '—'}
                          </b>
                        </article>
                        <article>
                          <span>GPU peak memory</span>
                          <b>
                            {activeSummary?.run?.peak_gpu_memory_mib != null
                              ? `${activeSummary.run.peak_gpu_memory_mib} MiB`
                              : '—'}
                          </b>
                        </article>
                      </div>
                      <div className="video-grid">
                        <article className="video-panel">
                          <div className="video-heading">
                            <div>
                              <b>Original footage</b>
                              <span>{selectedMatch.original_filename}</span>
                            </div>
                            <span>
                              {originalDuration === null
                                ? 'Loading video…'
                                : `Duration ${formatDuration(originalDuration)}`}
                            </span>
                          </div>
                          <video
                            controls
                            preload="metadata"
                            aria-label="Original match video"
                            style={{
                              aspectRatio: `${video?.frame_width ?? 16} / ${video?.frame_height ?? 9}`,
                            }}
                            src={`${apiBase}/api/v1/matches/${selectedMatch.id}/video`}
                            onLoadStart={() => {
                              setOriginalDuration(null);
                              setOriginalPlaybackError('');
                            }}
                            onLoadedMetadata={(event) =>
                              setOriginalDuration(event.currentTarget.duration)
                            }
                            onCanPlay={() => setOriginalPlaybackError('')}
                            onError={() =>
                              setOriginalPlaybackError(
                                'Chrome could not decode the original video. Try a browser-supported MP4 or WebM source.',
                              )
                            }
                          />
                          {originalPlaybackError && (
                            <p className="video-error" role="alert">
                              {originalPlaybackError}
                            </p>
                          )}
                        </article>
                        <article className="video-panel">
                          <div className="video-heading">
                            <div>
                              <b>Processed video</b>
                              <span>
                                {activeSummary?.video?.frame_width} ×{' '}
                                {activeSummary?.video?.frame_height} ·{' '}
                                {activeSummary?.video?.fps} FPS ·{' '}
                                {processedDuration === null
                                  ? 'Loading video…'
                                  : `Duration ${formatDuration(processedDuration)}`}
                              </span>
                            </div>
                            <span>Annotated MP4</span>
                          </div>
                          <div
                            className="tracked-video"
                            style={{
                              aspectRatio: `${video?.frame_width ?? 16} / ${video?.frame_height ?? 9}`,
                            }}
                          >
                            <video
                              controls
                              preload="metadata"
                              aria-label="Processed match video"
                              src={`${apiBase}${selectedJob.artifacts.annotated_video}`}
                              onLoadStart={() => {
                                setProcessedDuration(null);
                                setProcessedPlaybackError('');
                                setCurrentFrame(0);
                                setSelectedTrack('');
                              }}
                              onLoadedMetadata={(event) =>
                                setProcessedDuration(
                                  event.currentTarget.duration,
                                )
                              }
                              onCanPlay={() => setProcessedPlaybackError('')}
                              onError={() =>
                                setProcessedPlaybackError(
                                  'Chrome could not decode the processed video. Convert this saved artifact with scripts/convert_video_for_browser.py; YOLO inference is not required.',
                                )
                              }
                              onTimeUpdate={(event) =>
                                setCurrentFrame(
                                  Math.floor(
                                    event.currentTarget.currentTime *
                                      (video?.fps ?? 30),
                                  ),
                                )
                              }
                            />
                            <svg
                              viewBox={`0 0 ${video?.frame_width ?? 16} ${video?.frame_height ?? 9}`}
                              preserveAspectRatio="none"
                              aria-label="Selected player trajectory"
                            >
                              {currentPoints.length > 1 && (
                                <polyline
                                  points={currentPoints
                                    .map((point) => `${point.x},${point.y}`)
                                    .join(' ')}
                                />
                              )}
                              {currentPoints.length > 0 && (
                                <circle
                                  cx={currentPoints[currentPoints.length - 1].x}
                                  cy={currentPoints[currentPoints.length - 1].y}
                                  r={Math.max(
                                    4,
                                    (video?.frame_width ?? 1000) * 0.004,
                                  )}
                                />
                              )}
                            </svg>
                          </div>
                          {processedPlaybackError && (
                            <p className="video-error" role="alert">
                              {processedPlaybackError}
                            </p>
                          )}
                        </article>
                      </div>
                      <div className="analytics-grid">
                        <article className="analytics-panel">
                          <div className="panel-heading">
                            <div>
                              <p className="eyebrow">TRACK REVIEW</p>
                              <h3>Players and trajectories</h3>
                            </div>
                            <span>{visibleTrackIds.length} IDs</span>
                          </div>
                          <div className="filter-row">
                            <label>
                              Team
                              <select
                                value={teamFilter}
                                onChange={(event) =>
                                  setTeamFilter(event.target.value)
                                }
                              >
                                <option value="all">All players</option>
                                <option value="team_a">Team A</option>
                                <option value="team_b">Team B</option>
                                <option value="unassigned">Unassigned</option>
                              </select>
                            </label>
                            <label>
                              Player
                              <select
                                value={selectedTrack}
                                onChange={(event) =>
                                  setSelectedTrack(event.target.value)
                                }
                              >
                                <option value="">
                                  Select a tracked player
                                </option>
                                {visibleTrackIds.map((id) => (
                                  <option key={id} value={id}>
                                    Track {id}
                                  </option>
                                ))}
                              </select>
                            </label>
                          </div>
                          <p className="track-note">
                            The path overlay uses bounding-box foot points in
                            original camera pixels. Track identity is an
                            unverified tracker assignment.
                          </p>
                        </article>
                        <article className="analytics-panel occupancy-panel">
                          <div className="panel-heading">
                            <div>
                              <p className="eyebrow">CAMERA COORDINATES</p>
                              <h3>Player occupancy</h3>
                            </div>
                            <span>
                              {selectedCameraStable
                                ? 'Stable camera'
                                : 'Disabled'}
                            </span>
                          </div>
                          {selectedCameraStable ? (
                            <>
                              <canvas
                                ref={heatmap}
                                aria-label="Player occupancy map in camera coordinates"
                              />
                              <p className="track-note">
                                Occupancy is accumulated from tracked player
                                foot points over the processed clip. It is not a
                                calibrated pitch map.
                              </p>
                            </>
                          ) : (
                            <div className="empty-panel compact">
                              Mark the camera stable in the analysis
                              configuration to enable this view.
                            </div>
                          )}
                        </article>
                      </div>
                      <details className="run-metadata">
                        <summary>Run configuration and provenance</summary>
                        <pre>
                          {JSON.stringify(
                            {
                              configuration: selectedJob.configuration,
                              provenance: activeSummary?.provenance,
                              tracking: activeSummary?.tracking,
                              processing_seconds:
                                activeSummary?.run?.processing_seconds,
                              team_status: activeTeams?.status,
                            },
                            null,
                            2,
                          )}
                        </pre>
                        <p>
                          Detector and tracker counts are output summaries, not
                          ground-truth accuracy measurements.
                        </p>
                      </details>
                    </>
                  )}
                </section>
              )}
            </>
          ) : (
            <div className="welcome-panel">
              <span className="welcome-symbol">◉</span>
              <p className="eyebrow">LOCAL FOOTBALL VIDEO ANALYSIS</p>
              <h1>Bring a match into focus.</h1>
              <p>
                Upload footage from your computer to start a real CUDA inference
                run.
              </p>
              <div className="welcome-steps">
                <span>
                  <b>01</b> Upload video
                </span>
                <span>
                  <b>02</b> Configure the pipeline
                </span>
                <span>
                  <b>03</b> Review tracks and artifacts
                </span>
              </div>
            </div>
          )}
        </section>
      </div>
    </main>
  );
}
