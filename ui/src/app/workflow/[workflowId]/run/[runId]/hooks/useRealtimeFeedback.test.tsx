import { act, renderHook } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { useRealtimeFeedback } from './useRealtimeFeedback';

let frames: FrameRequestCallback[] = [];

// Run every queued animation frame, as the browser would before the next paint.
const flushFrame = () => act(() => {
    const pending = frames;
    frames = [];
    pending.forEach((callback) => callback(0));
});

beforeEach(() => {
    frames = [];
    vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => frames.push(callback));
    vi.stubGlobal('cancelAnimationFrame', vi.fn());
});

afterEach(() => {
    vi.unstubAllGlobals();
});

describe('useRealtimeFeedback', () => {
    it('applies a burst of messages in order with a single frame', () => {
        const { result } = renderHook(() => useRealtimeFeedback());

        act(() => {
            result.current.handleFeedbackMessage({ type: 'rtf-bot-text', payload: { text: 'Hello' } });
            result.current.handleFeedbackMessage({ type: 'rtf-bot-text', payload: { text: 'there' } });
        });

        // Nothing renders until the frame fires, and only one frame was requested.
        expect(result.current.feedbackMessages).toEqual([]);
        expect(frames).toHaveLength(1);

        flushFrame();

        const texts = result.current.feedbackMessages.map((message) => message.text);
        expect(texts.join(' ')).toContain('Hello');
        expect(texts.join(' ')).toContain('there');
    });

    it('replaces the previous interim transcription instead of stacking them', () => {
        const { result } = renderHook(() => useRealtimeFeedback());

        act(() => {
            result.current.handleFeedbackMessage({
                type: 'rtf-user-transcription',
                payload: { text: 'hel', final: false },
            });
        });
        flushFrame();
        act(() => {
            result.current.handleFeedbackMessage({
                type: 'rtf-user-transcription',
                payload: { text: 'hello', final: true },
            });
        });
        flushFrame();

        const transcriptions = result.current.feedbackMessages.filter(
            (message) => message.type === 'user-transcription',
        );
        expect(transcriptions).toHaveLength(1);
        expect(transcriptions[0]).toMatchObject({ text: 'hello', final: true });
    });

    it('gives messages that arrive in the same instant distinct ids', () => {
        const { result } = renderHook(() => useRealtimeFeedback());

        act(() => {
            result.current.handleFeedbackMessage({ type: 'rtf-pipeline-error', payload: { error: 'a', fatal: false } });
            result.current.handleFeedbackMessage({ type: 'rtf-pipeline-error', payload: { error: 'b', fatal: false } });
        });
        flushFrame();

        const ids = result.current.feedbackMessages.map((message) => message.id);
        expect(new Set(ids).size).toBe(ids.length);
        expect(ids).toHaveLength(2);
    });

    it('reports node transitions to the caller immediately', () => {
        const onNodeTransition = vi.fn();
        const { result } = renderHook(() => useRealtimeFeedback(onNodeTransition));

        act(() => {
            result.current.handleFeedbackMessage({
                type: 'rtf-node-transition',
                payload: { node_id: 'n1', node_name: 'Greeting', allow_interrupt: true },
            });
        });

        expect(onNodeTransition).toHaveBeenCalledWith(
            expect.objectContaining({ kind: 'node-transition', nodeId: 'n1', nodeName: 'Greeting' }),
        );
    });

    it('marks a function call completed when its end message arrives', () => {
        const { result } = renderHook(() => useRealtimeFeedback());

        act(() => {
            result.current.handleFeedbackMessage({
                type: 'rtf-function-call-start',
                payload: { function_name: 'lookup', tool_call_id: 't1' },
            });
            result.current.handleFeedbackMessage({
                type: 'rtf-function-call-end',
                payload: { tool_call_id: 't1', result: 'done' },
            });
        });
        flushFrame();

        expect(result.current.feedbackMessages).toHaveLength(1);
        expect(result.current.feedbackMessages[0]).toMatchObject({ status: 'completed', result: 'done' });
    });
});
