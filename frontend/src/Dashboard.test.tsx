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
});
