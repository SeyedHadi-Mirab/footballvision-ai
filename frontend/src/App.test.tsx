import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';
import AnnotationWorkspace from './AnnotationWorkspace';

afterEach(cleanup);

describe('ground-truth annotation workspace', () => {
  it('loads prepared frames and navigates them in filename order', async () => {
    render(<AnnotationWorkspace />);
    const input = screen.getByLabelText('Select prepared frames');
    const later = new File(['frame 2'], 'frame-0100.png', {
      type: 'image/png',
    });
    const earlier = new File(['frame 1'], 'frame-0020.png', {
      type: 'image/png',
    });

    fireEvent.change(input, { target: { files: [later, earlier] } });

    expect(await screen.findByText('frame-0020.png')).toBeInTheDocument();
    expect(
      screen.getByAltText('Original video frame frame-0020.png'),
    ).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Next →' }));
    expect(await screen.findByText('frame-0100.png')).toBeInTheDocument();
    expect(screen.getByText('FRAME 2')).toBeInTheDocument();
  });

  it('keeps team selection disabled for referee and ball labels', async () => {
    render(<AnnotationWorkspace />);
    fireEvent.change(screen.getByLabelText('Select prepared frames'), {
      target: {
        files: [new File(['frame'], 'frame-0000.png', { type: 'image/png' })],
      },
    });
    await waitFor(() =>
      expect(screen.getByText('frame-0000.png')).toBeInTheDocument(),
    );
    const team = screen.getByLabelText('Team');
    expect(team).not.toBeDisabled();
    fireEvent.change(screen.getByLabelText('Object class'), {
      target: { value: 'referee' },
    });
    expect(team).toBeDisabled();
    expect(screen.getByLabelText('Track ID')).not.toBeDisabled();
    fireEvent.change(screen.getByLabelText('Object class'), {
      target: { value: 'ball' },
    });
    expect(screen.getByLabelText('Track ID')).toBeDisabled();
  });

  it('draws a player annotation in original image coordinates', async () => {
    render(<AnnotationWorkspace />);
    const bytes = new Uint8Array(24);
    new DataView(bytes.buffer).setUint32(16, 100);
    new DataView(bytes.buffer).setUint32(20, 80);
    fireEvent.change(screen.getByLabelText('Select prepared frames'), {
      target: {
        files: [new File([bytes], 'frame-0000.png', { type: 'image/png' })],
      },
    });
    const frame = await screen.findByAltText(
      'Original video frame frame-0000.png',
    );
    Object.defineProperty(frame, 'naturalWidth', {
      configurable: true,
      value: 100,
    });
    Object.defineProperty(frame, 'naturalHeight', {
      configurable: true,
      value: 80,
    });
    Object.defineProperty(frame, 'getBoundingClientRect', {
      value: () => ({
        left: 0,
        top: 0,
        width: 100,
        height: 80,
        right: 100,
        bottom: 80,
        x: 0,
        y: 0,
        toJSON: () => ({}),
      }),
    });
    Object.defineProperty(frame, 'setPointerCapture', {
      value: () => undefined,
    });
    fireEvent.pointerDown(frame, { pointerId: 1, clientX: 10, clientY: 10 });
    fireEvent.pointerMove(frame, { pointerId: 1, clientX: 30, clientY: 50 });
    fireEvent.pointerUp(frame, { pointerId: 1, clientX: 30, clientY: 50 });

    expect(
      await screen.findByRole('button', {
        name: 'Delete player annotation 1',
      }),
    ).toBeInTheDocument();
    expect(document.querySelector('.count-pill')).toHaveTextContent('1');
  });
});
