import { useCallback, useEffect, useRef, useState } from 'react';

import type {
    ConversationNodeTransitionItem,
    RealtimeFeedbackMessage as FeedbackMessage,
} from '@/components/workflow/conversation';
import {
    appendLiveBotText,
    appendLiveLlmTtfb,
    finalizeOpenBotBubbles,
    isLlmTtfb,
} from '@/components/workflow/conversation/adapters/fromRealtimeFeedback';
import logger from '@/lib/logger';

import type { FeedbackServerMessage } from './signalingMessages';

type Updater = (previous: FeedbackMessage[]) => FeedbackMessage[];

const INTERRUPT_WARNING_TEXT =
    'Interruption is disabled for this step. The bot will finish speaking before processing your input. You can enable interruption in the workflow editor.';

/**
 * Turns the server's realtime-feedback messages (rtf-*) into conversation
 * state. Updates are queued and applied once per animation frame: interim
 * transcriptions and bot text arrive many times a second, and rendering the
 * consumer for each one is wasted work.
 */
export function useRealtimeFeedback(
    onNodeTransition?: (transition: ConversationNodeTransitionItem) => void,
) {
    const [feedbackMessages, setFeedbackMessages] = useState<FeedbackMessage[]>([]);

    const onNodeTransitionRef = useRef(onNodeTransition);
    useEffect(() => {
        onNodeTransitionRef.current = onNodeTransition;
    }, [onNodeTransition]);

    // Monotonic counter so ids never collide when several messages arrive in
    // the same millisecond (Date.now() alone can).
    const messageSeqRef = useRef(0);
    const nextId = (prefix: string) => `${prefix}-${++messageSeqRef.current}`;

    // Ephemeral signals that drive behaviour but are not rendered.
    const userMutedRef = useRef(false);
    const firstBotSpeechCompletedRef = useRef(false);
    const currentAllowInterruptRef = useRef<boolean | undefined>(undefined);
    const interruptWarningShownRef = useRef(false);

    const queueRef = useRef<Updater[]>([]);
    const frameRef = useRef<number | null>(null);

    const enqueue = useCallback((updater: Updater) => {
        queueRef.current.push(updater);
        if (frameRef.current !== null) return;
        frameRef.current = requestAnimationFrame(() => {
            frameRef.current = null;
            const pending = queueRef.current;
            queueRef.current = [];
            setFeedbackMessages((previous) => pending.reduce((messages, apply) => apply(messages), previous));
        });
    }, []);

    useEffect(() => () => {
        if (frameRef.current !== null) {
            cancelAnimationFrame(frameRef.current);
            frameRef.current = null;
        }
    }, []);

    const handleFeedbackMessage = (message: FeedbackServerMessage): void => {
        const timestamp = new Date().toISOString();

        switch (message.type) {
            case 'rtf-user-transcription': {
                const { text, final } = message.payload;

                // One-time warning if the user speaks while muted on a no-interrupt
                // node. Skipped during the initial greeting (muted by the
                // MuteUntilFirstBotComplete strategy).
                if (
                    !interruptWarningShownRef.current &&
                    firstBotSpeechCompletedRef.current &&
                    userMutedRef.current &&
                    currentAllowInterruptRef.current === false
                ) {
                    interruptWarningShownRef.current = true;
                    const warning: FeedbackMessage = {
                        id: nextId('interrupt-warning'),
                        type: 'interrupt-warning',
                        text: INTERRUPT_WARNING_TEXT,
                        timestamp,
                    };
                    enqueue((previous) => [...previous, warning]);
                }

                const transcription: FeedbackMessage = {
                    id: nextId('user'),
                    type: 'user-transcription',
                    text,
                    final,
                    timestamp,
                };
                enqueue((previous) => [
                    // The user started speaking: close every open bot bubble and
                    // drop the previous interim transcription before adding this one.
                    ...finalizeOpenBotBubbles(previous).filter(
                        (existing) => !(existing.type === 'user-transcription' && !existing.final),
                    ),
                    transcription,
                ]);
                return;
            }

            case 'rtf-bot-text': {
                // TTS text arrives as phrases; a TTFB metric between phrases
                // belongs to the same turn.
                const botText: FeedbackMessage = {
                    id: nextId('bot'),
                    type: 'bot-text',
                    text: message.payload.text,
                    final: false,
                    timestamp,
                };
                enqueue((previous) => appendLiveBotText(previous, botText));
                return;
            }

            case 'rtf-function-call-start': {
                const { function_name, tool_call_id, arguments: toolArguments } = message.payload;
                const id = tool_call_id ? `func-${tool_call_id}` : nextId('func');
                const call: FeedbackMessage = {
                    id,
                    type: 'function-call',
                    text: function_name ?? 'tool',
                    functionName: function_name ?? 'tool',
                    toolCallId: tool_call_id,
                    arguments: toolArguments,
                    status: 'running',
                    timestamp,
                };
                enqueue((previous) =>
                    previous.some((existing) => existing.id === id) ? previous : [...previous, call],
                );
                return;
            }

            case 'rtf-function-call-end': {
                const { tool_call_id, result } = message.payload;
                enqueue((previous) =>
                    previous.map((existing) =>
                        existing.id === `func-${tool_call_id}`
                            ? { ...existing, status: 'completed' as const, text: result || existing.text, result }
                            : existing,
                    ),
                );
                return;
            }

            case 'rtf-node-transition': {
                const { node_id, node_name, previous_node_id, previous_node_name, allow_interrupt } =
                    message.payload;
                currentAllowInterruptRef.current = allow_interrupt;
                const transition: ConversationNodeTransitionItem = {
                    kind: 'node-transition',
                    id: nextId('node'),
                    timestamp,
                    nodeId: node_id,
                    nodeName: node_name ?? 'Node',
                    previousNodeId: previous_node_id,
                    previousNodeName: previous_node_name,
                    allowInterrupt: allow_interrupt,
                };
                const entry: FeedbackMessage = {
                    id: transition.id,
                    type: 'node-transition',
                    text: transition.nodeName,
                    nodeId: transition.nodeId,
                    nodeName: transition.nodeName,
                    previousNodeId: transition.previousNodeId,
                    previousNode: previous_node_name,
                    allowInterrupt: allow_interrupt,
                    timestamp,
                };
                enqueue((previous) => [...previous, entry]);
                onNodeTransitionRef.current?.(transition);
                return;
            }

            case 'rtf-ttfb-metric': {
                const { ttfb_seconds, processor, model, kind } = message.payload;
                // Only the LLM's TTFB is shown (as reasoning delay). STT and TTS
                // TTFB can arrive mid-reply, and any message between two bot-text
                // chunks splits the bot bubble.
                if (!isLlmTtfb(kind)) return;
                const metric: FeedbackMessage = {
                    id: nextId('ttfb'),
                    type: 'ttfb-metric',
                    text: `${(ttfb_seconds * 1000).toFixed(0)}ms`,
                    ttfbSeconds: ttfb_seconds,
                    processor,
                    model,
                    timestamp,
                };
                enqueue((previous) => appendLiveLlmTtfb(previous, metric));
                return;
            }

            case 'rtf-pipeline-error': {
                const { error, fatal, processor } = message.payload;
                const failure: FeedbackMessage = {
                    id: nextId('error'),
                    type: 'pipeline-error',
                    text: error,
                    fatal,
                    processor,
                    timestamp,
                };
                enqueue((previous) => [...previous, failure]);
                return;
            }

            case 'rtf-bot-started-speaking':
                return;

            case 'rtf-bot-stopped-speaking':
                firstBotSpeechCompletedRef.current = true;
                // Close every open bot bubble so an earlier fragment cannot stay
                // on "speaking..." after the turn ends.
                enqueue(finalizeOpenBotBubbles);
                return;

            case 'rtf-user-mute-started':
                userMutedRef.current = true;
                return;

            case 'rtf-user-mute-stopped':
                userMutedRef.current = false;
                return;

            default: {
                const unhandled: never = message;
                logger.warn('Unknown realtime feedback message:', unhandled);
            }
        }
    };

    return { feedbackMessages, handleFeedbackMessage };
}
