// Wire protocol of the signaling WebSocket (/api/v1/ws/signaling/...).
// Server-side counterpart: api/schemas/webrtc_signaling.py. Every message is
// { type, payload }; the unions below are discriminated on `type`, so a switch
// over them is exhaustively checked by the compiler.

import type { TtfbKind } from '@/components/workflow/conversation/types';

// Close reason the server sets when it ends the call (matches
// CALL_ENDED_CLOSE_REASON in api/routes/webrtc_signaling.py).
export const CALL_ENDED_CLOSE_REASON = 'call ended';

// Browsers cannot set headers on a WebSocket, so the access token travels as a
// Sec-WebSocket-Protocol entry after this marker instead of in the URL, which
// would leak it into access logs and referrers (matches WS_AUTH_SUBPROTOCOL in
// api/services/auth/depends.py).
export const WS_AUTH_SUBPROTOCOL = 'dograh.bearer';

export interface SignalingIceCandidate {
    candidate: string;
    sdpMid: string | null;
    sdpMLineIndex: number | null;
}

// --- server -> browser: call control ---------------------------------------

export type ControlServerMessage =
    | { type: 'answer'; payload: { sdp: string; type: 'answer'; pc_id: string } }
    | { type: 'ice-candidate'; payload: { candidate: SignalingIceCandidate | null } }
    | { type: 'error'; payload: { message?: string; error_type?: string } }
    | { type: 'call-ended'; payload: { workflow_run_id: number; pc_id: string; reason: string } };

// --- server -> browser: realtime feedback ----------------------------------

export type FeedbackServerMessage =
    | { type: 'rtf-user-transcription'; payload: { text: string; final: boolean } }
    | { type: 'rtf-bot-text'; payload: { text: string } }
    | {
          type: 'rtf-function-call-start';
          payload: { function_name?: string; tool_call_id?: string; arguments?: unknown };
      }
    | { type: 'rtf-function-call-end'; payload: { tool_call_id: string; result?: string } }
    | {
          type: 'rtf-node-transition';
          payload: {
              node_id: string;
              node_name?: string;
              previous_node_id?: string;
              previous_node_name?: string;
              allow_interrupt?: boolean;
          };
      }
    | {
          type: 'rtf-ttfb-metric';
          payload: { ttfb_seconds: number; processor: string; model?: string; kind?: TtfbKind };
      }
    | { type: 'rtf-pipeline-error'; payload: { error: string; fatal: boolean; processor?: string } }
    | { type: 'rtf-bot-started-speaking'; payload?: unknown }
    | { type: 'rtf-bot-stopped-speaking'; payload?: unknown }
    | { type: 'rtf-user-mute-started'; payload?: unknown }
    | { type: 'rtf-user-mute-stopped'; payload?: unknown };

export type ServerMessage = ControlServerMessage | FeedbackServerMessage;

/**
 * Decode a raw WebSocket frame. Returns null for anything that is not a JSON
 * object with a string `type`; the caller decides how to report it. Payloads
 * are trusted to match the unions above (the server validates what it sends).
 */
export function parseServerMessage(data: unknown): ServerMessage | null {
    if (typeof data !== 'string') return null;
    let parsed: unknown;
    try {
        parsed = JSON.parse(data);
    } catch {
        return null;
    }
    if (typeof parsed !== 'object' || parsed === null) return null;
    return typeof (parsed as { type?: unknown }).type === 'string'
        ? (parsed as ServerMessage)
        : null;
}

// --- browser -> server ------------------------------------------------------

export function offerMessage(args: {
    sdp: string;
    pcId: string;
    workflowId: number;
    workflowRunId: number;
    callContextVars: Record<string, string>;
}): string {
    return JSON.stringify({
        type: 'offer',
        payload: {
            sdp: args.sdp,
            type: 'offer',
            pc_id: args.pcId,
            workflow_id: args.workflowId,
            workflow_run_id: args.workflowRunId,
            call_context_vars: args.callContextVars,
        },
    });
}

/** `candidate` is null for the end-of-candidates marker. */
export function iceCandidateMessage(pcId: string, candidate: RTCIceCandidate | null): string {
    return JSON.stringify({
        type: 'ice-candidate',
        payload: {
            candidate: candidate
                ? {
                      candidate: candidate.candidate,
                      sdpMid: candidate.sdpMid,
                      sdpMLineIndex: candidate.sdpMLineIndex,
                  }
                : null,
            pc_id: pcId,
        },
    });
}

/** Signaling endpoint for a run. The URL carries no credentials. */
export function buildSignalingUrl(baseUrl: string, workflowId: number, workflowRunId: number): string {
    const url = new URL(`/api/v1/ws/signaling/${workflowId}/${workflowRunId}`, baseUrl);
    url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
    return url.toString();
}

/** Subprotocol list that authenticates the WebSocket handshake. */
export function signalingProtocols(accessToken: string): string[] {
    return [WS_AUTH_SUBPROTOCOL, accessToken];
}
