import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import App from './App';

const match = {
  id: 'match-1',
  title: 'Evening match',
  original_filename: 'match.mp4',
  media_format: 'mp4',
  size_bytes: 4096,
  created_at: '2026-12-28T10:00:00+00:00',
};

function jsonResponse(data: unknown) {
  return {
    ok: true,
    status: 200,
    statusText: 'OK',
    json: async () => data,
    text: async () => JSON.stringify(data),
  };
}

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

beforeEach(() => {
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL) => {
      const path = String(input);
      if (path.endsWith('/api/v1/matches'))
        return jsonResponse({ items: [match] });
      if (path.endsWith('/analysis-runs')) return jsonResponse({ items: [] });
      throw new Error(`Unexpected request: ${path}`);
    }),
  );
});

describe('football analysis dashboard', () => {
  it('loads persisted matches and keeps annotation review accessible', async () => {
    render(<App />);
    expect(
      await screen.findByRole('heading', { name: 'Evening match' }),
    ).toBeInTheDocument();
    fireEvent.click(
      screen.getByRole('button', { name: 'Ground-truth workspace' }),
    );
    expect(
      await screen.findByRole('heading', {
        name: 'Review the match, frame by frame.',
      }),
    ).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: '← Match dashboard' }));
    expect(
      await screen.findByRole('heading', { name: 'Evening match' }),
    ).toBeInTheDocument();
  });

  it('submits the configured inference run to the backend', async () => {
    const fetchMock = vi.mocked(fetch);
    let queuedJob: Record<string, unknown> | null = null;
    fetchMock.mockImplementation(async (input, init) => {
      const path = String(input);
      if (path.endsWith('/api/v1/matches'))
        return jsonResponse({ items: [match] }) as Response;
      if (path.endsWith('/analysis-runs') && init?.method === 'POST') {
        queuedJob = {
          id: 'job-1',
          run_id: 'job-1',
          match_id: match.id,
          status: 'queued',
          configuration: JSON.parse(String(init.body)).configuration,
          attempt: 1,
          progress: { processed_frames: 0, total_frames: 0, fraction: 0 },
          artifacts: {},
          error: null,
          created_at: '2026-12-28T10:01:00+00:00',
        };
        return jsonResponse(queuedJob) as Response;
      }
      if (path.includes('/analysis-runs'))
        return jsonResponse({
          items: queuedJob ? [queuedJob] : [],
        }) as Response;
      throw new Error(`Unexpected request: ${path}`);
    });

    render(<App />);
    await screen.findByRole('heading', { name: 'Evening match' });
    fireEvent.click(screen.getByRole('button', { name: /Start GPU analysis/ }));
    await waitFor(() =>
      expect(fetchMock).toHaveBeenCalledWith(
        '/api/v1/matches/match-1/analysis-runs',
        expect.objectContaining({ method: 'POST' }),
      ),
    );
    const submitted = fetchMock.mock.calls.find(
      (call) => call[1]?.method === 'POST',
    );
    expect(submitted).toBeDefined();
    const body = JSON.parse(String(submitted?.[1]?.body));
    expect(body.configuration).toMatchObject({
      mode: 'crop',
      image_size: 1280,
      device: 'cuda:0',
      confidence_threshold: 0.25,
      ball_confidence_threshold: 0.1,
      tracker: 'iou',
    });
    expect(
      await screen.findByText('Waiting for the local worker'),
    ).toBeInTheDocument();
  });

  it('shows playback errors and renders selected player visualizations', async () => {
    const fetchMock = vi.mocked(fetch);
    const trackedJob = {
      id: 'job-visualization',
      run_id: 'job-visualization',
      match_id: match.id,
      status: 'succeeded',
      configuration: { camera_stable: true },
      attempt: 1,
      progress: { processed_frames: 2, total_frames: 2, fraction: 1 },
      artifacts: {
        annotated_video:
          '/api/v1/analysis-runs/job-visualization/artifacts/annotated_video',
        tracking: '/api/v1/analysis-runs/job-visualization/artifacts/tracking',
        team_assignments:
          '/api/v1/analysis-runs/job-visualization/artifacts/team_assignments',
        summary: '/api/v1/analysis-runs/job-visualization/artifacts/summary',
        raw_detections:
          '/api/v1/analysis-runs/job-visualization/artifacts/raw_detections',
      },
      error: null,
      created_at: '2026-12-28T10:01:00+00:00',
    };
    const frame = (frame_index: number, x: number) => ({
      type: 'frame',
      frame_index,
      timestamp_ms: (frame_index * 1000) / 30,
      detections: [
        {
          object_class: 'player',
          confidence: 0.9,
          box: { x_min: x, y_min: 5, x_max: x + 8, y_max: 30 },
          track_id: 42,
        },
      ],
    });
    const trackingJsonl = [
      JSON.stringify({ type: 'header' }),
      JSON.stringify(frame(0, 5)),
      JSON.stringify(frame(1, 15)),
      JSON.stringify({ type: 'summary' }),
    ].join('\n');
    const rawJsonl = [
      JSON.stringify({ type: 'header' }),
      JSON.stringify(frame(0, 5)),
      JSON.stringify(frame(1, 15)),
    ].join('\n');
    const canvasContext = {
      fillStyle: '',
      fillRect: vi.fn(),
      createImageData: (width: number, height: number) => ({
        data: new Uint8ClampedArray(width * height * 4),
      }),
      putImageData: vi.fn(),
    };
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(
      canvasContext as never,
    );
    fetchMock.mockImplementation(async (input) => {
      const path = String(input);
      if (path.endsWith('/api/v1/matches'))
        return jsonResponse({ items: [match] }) as Response;
      if (path.endsWith('/analysis-runs'))
        return jsonResponse({ items: [trackedJob] }) as Response;
      if (path.endsWith('/tracking'))
        return {
          ...jsonResponse(null),
          text: async () => trackingJsonl,
        } as Response;
      if (path.endsWith('/team_assignments'))
        return jsonResponse({
          status: 'calibrated',
          assignments: [{ track_id: 42, team_id: 'team_a', confidence: 0.9 }],
        }) as Response;
      if (path.endsWith('/summary'))
        return jsonResponse({
          metrics: { frame_count: 2, detection_count: 2 },
          video: { frame_width: 64, frame_height: 36, fps: 30 },
        }) as Response;
      if (path.endsWith('/raw_detections'))
        return {
          ...jsonResponse(null),
          text: async () => rawJsonl,
        } as Response;
      throw new Error(`Unexpected request: ${path}`);
    });

    render(<App />);

    expect(
      await screen.findByRole('option', { name: 'Track 42' }),
    ).toBeInTheDocument();
    await waitFor(() => expect(canvasContext.putImageData).toHaveBeenCalled());
    const teamSelect = screen.getByLabelText('Team');
    fireEvent.change(teamSelect, { target: { value: 'team_b' } });
    expect(await screen.findByText('0 IDs')).toBeInTheDocument();
    expect(
      screen.queryByRole('option', { name: 'Track 42' }),
    ).not.toBeInTheDocument();
    fireEvent.change(teamSelect, { target: { value: 'team_a' } });
    expect(
      await screen.findByRole('option', { name: 'Track 42' }),
    ).toBeInTheDocument();
    const playerSelect = screen.getByLabelText('Player');
    fireEvent.change(playerSelect, { target: { value: '42' } });
    const processedVideo = screen.getByLabelText('Processed match video');
    Object.defineProperty(processedVideo, 'currentTime', {
      configurable: true,
      value: 1,
    });
    fireEvent.timeUpdate(processedVideo);
    expect(
      screen
        .getByLabelText('Selected player trajectory')
        .querySelector('polyline'),
    ).toBeInTheDocument();

    Object.defineProperty(processedVideo, 'duration', {
      configurable: true,
      value: 12,
    });
    fireEvent.loadedMetadata(processedVideo);
    expect(await screen.findByText(/Duration 0:12/)).toBeInTheDocument();

    fireEvent.error(processedVideo);
    expect(await screen.findByRole('alert')).toHaveTextContent(
      'Convert this saved artifact',
    );

    const originalVideo = screen.getByLabelText('Original match video');
    Object.defineProperty(originalVideo, 'duration', {
      configurable: true,
      value: 78.9,
    });
    fireEvent.loadedMetadata(originalVideo);
    expect(await screen.findByText(/Duration 1:18/)).toBeInTheDocument();
    fireEvent.error(originalVideo);
    expect(screen.getAllByRole('alert')).toHaveLength(2);
    expect(
      screen.getByText(/Chrome could not decode the original video/),
    ).toBeInTheDocument();
  });
});
