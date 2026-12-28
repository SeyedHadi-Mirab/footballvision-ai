import { useRef, useState } from 'react';
import type { PointerEvent } from 'react';

type LabelClass = 'player' | 'referee' | 'ball';
type Team = 'team_a' | 'team_b' | null;
type Box = { x_min: number; y_min: number; x_max: number; y_max: number };
type Annotation = {
  id: string;
  class: LabelClass;
  box: Box;
  track_id: number | null;
  team_id: Team;
};
type Frame = { file: File; source: string; width: number; height: number };

const classes: LabelClass[] = ['player', 'referee', 'ball'];

export default function App() {
  const [frames, setFrames] = useState<Frame[]>([]);
  const [index, setIndex] = useState(0);
  const [labels, setLabels] = useState<Record<string, Annotation[]>>({});
  const [labelClass, setLabelClass] = useState<LabelClass>('player');
  const [team, setTeam] = useState<Team>(null);
  const [track, setTrack] = useState('');
  const [draft, setDraft] = useState<{
    startX: number;
    startY: number;
    endX: number;
    endY: number;
  } | null>(null);
  const image = useRef<HTMLImageElement>(null);
  const current = frames[index];
  const currentLabels = current ? (labels[current.file.name] ?? []) : [];

  async function loadFiles(fileList: FileList | null) {
    if (!fileList) return;
    const images = Array.from(fileList).filter(
      (file) => file.type === 'image/png',
    );
    const loaded = await Promise.all(
      images.map(async (file) => ({
        file,
        source: await new Promise<string>((resolve, reject) => {
          const reader = new FileReader();
          reader.onload = () => resolve(String(reader.result));
          reader.onerror = () =>
            reject(new Error(`Could not read ${file.name}`));
          reader.readAsDataURL(file);
        }),
        ...(await pngDimensions(file)),
      })),
    );
    setFrames(
      loaded.sort((left, right) =>
        left.file.name.localeCompare(right.file.name, undefined, {
          numeric: true,
        }),
      ),
    );
    setIndex(0);
    setLabels({});
  }

  async function pngDimensions(file: File) {
    const bytes = await file.slice(16, 24).arrayBuffer();
    if (bytes.byteLength !== 8) return { width: 0, height: 0 };
    const dimensions = new DataView(bytes);
    return { width: dimensions.getUint32(0), height: dimensions.getUint32(4) };
  }

  function point(event: PointerEvent<HTMLImageElement>) {
    const bounds = event.currentTarget.getBoundingClientRect();
    const scaleX = event.currentTarget.naturalWidth / bounds.width;
    const scaleY = event.currentTarget.naturalHeight / bounds.height;
    return {
      x: Math.max(
        0,
        Math.min(
          event.currentTarget.naturalWidth,
          (event.clientX - bounds.left) * scaleX,
        ),
      ),
      y: Math.max(
        0,
        Math.min(
          event.currentTarget.naturalHeight,
          (event.clientY - bounds.top) * scaleY,
        ),
      ),
    };
  }

  function startBox(event: PointerEvent<HTMLImageElement>) {
    if (!current) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    const start = point(event);
    setDraft({
      startX: start.x,
      startY: start.y,
      endX: start.x,
      endY: start.y,
    });
  }

  function moveBox(event: PointerEvent<HTMLImageElement>) {
    if (!draft) return;
    const end = point(event);
    setDraft({ ...draft, endX: end.x, endY: end.y });
  }

  function finishBox(event: PointerEvent<HTMLImageElement>) {
    if (!draft || !current) return;
    const end = point(event);
    const box = {
      x_min: Math.min(draft.startX, end.x),
      y_min: Math.min(draft.startY, end.y),
      x_max: Math.max(draft.startX, end.x),
      y_max: Math.max(draft.startY, end.y),
    };
    setDraft(null);
    if (box.x_max - box.x_min < 3 || box.y_max - box.y_min < 3) return;
    const parsedTrack = track.trim() ? Number(track) : null;
    if (
      parsedTrack !== null &&
      (!Number.isInteger(parsedTrack) || parsedTrack < 0)
    )
      return;
    const annotation: Annotation = {
      id: `${current.file.name}-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
      class: labelClass,
      box,
      track_id: labelClass === 'ball' ? null : parsedTrack,
      team_id: labelClass === 'player' ? team : null,
    };
    setLabels((previous) => ({
      ...previous,
      [current.file.name]: [...(previous[current.file.name] ?? []), annotation],
    }));
  }

  function removeLabel(id: string) {
    if (!current) return;
    setLabels((previous) => ({
      ...previous,
      [current.file.name]: currentLabels.filter((label) => label.id !== id),
    }));
  }

  function exportLabels() {
    const payload = {
      schema_version: 'footballvision.ground-truth.v1',
      source: 'manual-frame-annotation',
      frames: frames.map((frame, frameIndex) => ({
        image: frame.file.name,
        frame_index: Number(
          frame.file.name.match(/frame-(\d+)/i)?.[1] ?? frameIndex,
        ),
        width: frame.width,
        height: frame.height,
        annotations: labels[frame.file.name] ?? [],
      })),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = 'footballvision-ground-truth.v1.json';
    link.click();
    URL.revokeObjectURL(url);
  }

  return (
    <main className="workspace">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark">FV</span>
          <span>
            FOOTBALLVISION <b>AI</b>
          </span>
        </div>
        <div className="topbar-note">LOCAL GROUND-TRUTH REVIEW</div>
      </header>
      <section className="hero">
        <div>
          <p className="eyebrow">VERSION 1 · ANNOTATION WORKSPACE</p>
          <h1>Review the match, frame by frame.</h1>
          <p className="intro">
            Draw boxes on the original frames to prepare a small, reviewable
            ground-truth set.
          </p>
        </div>
        <div className="step-badge">
          <span>30</span>
          <small>prepared frames</small>
        </div>
      </section>

      <section className="toolbar" aria-label="Annotation controls">
        <label className="file-picker">
          <input
            aria-label="Select prepared frames"
            type="file"
            accept="image/png"
            multiple
            onChange={(event) => void loadFiles(event.currentTarget.files)}
          />
          <span className="picker-icon">＋</span>
          <span>
            <b>Select prepared frames</b>
            <small>Choose the 30 PNGs from annotation-30</small>
          </span>
        </label>
        <div className="separator" />
        <label className="control-label">
          Object
          <select
            aria-label="Object class"
            value={labelClass}
            onChange={(event) =>
              setLabelClass(event.target.value as LabelClass)
            }
          >
            {classes.map((value) => (
              <option key={value} value={value}>
                {value}
              </option>
            ))}
          </select>
        </label>
        <label className="control-label">
          Team
          <select
            aria-label="Team"
            value={team ?? ''}
            disabled={labelClass !== 'player'}
            onChange={(event) => setTeam((event.target.value || null) as Team)}
          >
            <option value="">Unassigned</option>
            <option value="team_a">Team A</option>
            <option value="team_b">Team B</option>
          </select>
        </label>
        <label className="control-label">
          Track ID
          <input
            aria-label="Track ID"
            type="number"
            min="0"
            placeholder="Optional"
            value={track}
            disabled={labelClass === 'ball'}
            onChange={(event) => setTrack(event.target.value)}
          />
        </label>
        <button
          className="export-button"
          disabled={!frames.length}
          onClick={exportLabels}
        >
          Export labels <span>↗</span>
        </button>
      </section>

      <section className="review-grid">
        <div className="frame-card">
          {current ? (
            <>
              <div className="frame-heading">
                <div>
                  <b>{current.file.name}</b>
                  <span>
                    {current.width || '—'} × {current.height || '—'}
                  </span>
                </div>
                <div className="frame-position">
                  FRAME {index + 1} <span>/ {frames.length}</span>
                </div>
              </div>
              <div className="image-stage">
                <img
                  ref={image}
                  src={current.source}
                  alt={`Original video frame ${current.file.name}`}
                  onLoad={(event) =>
                    setFrames((items) =>
                      items.map((item) =>
                        item.file === current.file
                          ? {
                              ...item,
                              width: event.currentTarget.naturalWidth,
                              height: event.currentTarget.naturalHeight,
                            }
                          : item,
                      ),
                    )
                  }
                  onPointerDown={startBox}
                  onPointerMove={moveBox}
                  onPointerUp={finishBox}
                />
                {currentLabels.map((label) => (
                  <div
                    key={label.id}
                    className={`box-mark box-${label.class}`}
                    style={{
                      left: `${(label.box.x_min / current.width) * 100}%`,
                      top: `${(label.box.y_min / current.height) * 100}%`,
                      width: `${((label.box.x_max - label.box.x_min) / current.width) * 100}%`,
                      height: `${((label.box.y_max - label.box.y_min) / current.height) * 100}%`,
                    }}
                  >
                    <span>
                      {label.class}
                      {label.track_id !== null ? ` · ${label.track_id}` : ''}
                    </span>
                  </div>
                ))}
                {draft && (
                  <div
                    className="box-mark box-draft"
                    style={{
                      left: `${(Math.min(draft.startX, draft.endX) / current.width) * 100}%`,
                      top: `${(Math.min(draft.startY, draft.endY) / current.height) * 100}%`,
                      width: `${(Math.abs(draft.endX - draft.startX) / current.width) * 100}%`,
                      height: `${(Math.abs(draft.endY - draft.startY) / current.height) * 100}%`,
                    }}
                  />
                )}
              </div>
              <footer className="frame-footer">
                <button
                  disabled={index === 0}
                  onClick={() => setIndex((value) => Math.max(0, value - 1))}
                >
                  ← Previous
                </button>
                <span>Drag on the frame to draw a box</span>
                <button
                  disabled={index >= frames.length - 1}
                  onClick={() =>
                    setIndex((value) => Math.min(frames.length - 1, value + 1))
                  }
                >
                  Next →
                </button>
              </footer>
            </>
          ) : (
            <div className="empty-state">
              <div className="empty-symbol">▧</div>
              <h2>Load your prepared frames</h2>
              <p>
                Select images from <code>.data/experiments/annotation-30/</code>{' '}
                to begin.
              </p>
            </div>
          )}
        </div>
        <aside className="label-card">
          <div className="side-heading">
            <div>
              <p className="eyebrow">CURRENT FRAME</p>
              <h2>Annotations</h2>
            </div>
            <span className="count-pill">{currentLabels.length}</span>
          </div>
          <div className="class-key">
            <span>
              <i className="key-player" />
              Player
            </span>
            <span>
              <i className="key-referee" />
              Referee
            </span>
            <span>
              <i className="key-ball" />
              Ball
            </span>
          </div>
          <div className="label-list">
            {currentLabels.length ? (
              currentLabels.map((label, labelIndex) => (
                <div className="label-row" key={label.id}>
                  <span className={`label-index label-${label.class}`}>
                    {String(labelIndex + 1).padStart(2, '0')}
                  </span>
                  <div>
                    <b>{label.class}</b>
                    <small>
                      {label.team_id ?? 'No team'}
                      {label.track_id !== null
                        ? ` · Track ${label.track_id}`
                        : ''}
                    </small>
                  </div>
                  <button
                    aria-label={`Delete ${label.class} annotation ${labelIndex + 1}`}
                    onClick={() => removeLabel(label.id)}
                  >
                    ×
                  </button>
                </div>
              ))
            ) : (
              <div className="no-labels">No boxes on this frame yet.</div>
            )}
          </div>
          <div className="annotation-note">
            <span>i</span>
            <p>
              Use a consistent track ID only when the same person is clearly
              visible across frames. Leave it blank when identity is uncertain.
            </p>
          </div>
        </aside>
      </section>
      <footer className="privacy-line">
        <span className="local-dot" /> Files stay in this browser session until
        you export labels.
      </footer>
    </main>
  );
}
