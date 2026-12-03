import { describe, expect, it } from 'vitest';

import { buildRtcConfiguration } from './rtcConfiguration';
import {
    buildSignalingUrl,
    iceCandidateMessage,
    offerMessage,
    parseServerMessage,
    signalingProtocols,
    WS_AUTH_SUBPROTOCOL,
} from './signalingMessages';

describe('parseServerMessage', () => {
    it('decodes a typed message', () => {
        const message = parseServerMessage(
            JSON.stringify({ type: 'call-ended', payload: { workflow_run_id: 1, pc_id: 'PC-1', reason: 'x' } }),
        );
        expect(message?.type).toBe('call-ended');
    });

    it.each([
        ['non-string frame', new ArrayBuffer(1)],
        ['invalid json', '{not json'],
        ['json primitive', '42'],
        ['null', 'null'],
        ['missing type', JSON.stringify({ payload: {} })],
        ['non-string type', JSON.stringify({ type: 3 })],
    ])('returns null for %s', (_label, frame) => {
        expect(parseServerMessage(frame)).toBeNull();
    });
});

describe('buildSignalingUrl', () => {
    it('switches http to ws and carries no credentials', () => {
        const url = buildSignalingUrl('http://localhost:8000', 12, 34);
        expect(url).toBe('ws://localhost:8000/api/v1/ws/signaling/12/34');
        expect(url).not.toContain('token');
    });

    it('switches https to wss', () => {
        expect(buildSignalingUrl('https://api.example.com', 1, 2)).toBe(
            'wss://api.example.com/api/v1/ws/signaling/1/2',
        );
    });
});

describe('signalingProtocols', () => {
    it('offers the auth marker followed by the token', () => {
        expect(signalingProtocols('jwt.value')).toEqual([WS_AUTH_SUBPROTOCOL, 'jwt.value']);
    });
});

describe('client messages', () => {
    it('serializes an offer with the ids the server expects', () => {
        const parsed = JSON.parse(
            offerMessage({
                sdp: 'v=0',
                pcId: 'PC-1',
                workflowId: 3,
                workflowRunId: 4,
                callContextVars: { a: 'b' },
            }),
        );
        expect(parsed).toEqual({
            type: 'offer',
            payload: {
                sdp: 'v=0',
                type: 'offer',
                pc_id: 'PC-1',
                workflow_id: 3,
                workflow_run_id: 4,
                call_context_vars: { a: 'b' },
            },
        });
    });

    it('serializes a candidate and the end-of-candidates marker', () => {
        const candidate = { candidate: 'candidate:1', sdpMid: '0', sdpMLineIndex: 0 } as RTCIceCandidate;
        expect(JSON.parse(iceCandidateMessage('PC-1', candidate)).payload).toEqual({
            candidate: { candidate: 'candidate:1', sdpMid: '0', sdpMLineIndex: 0 },
            pc_id: 'PC-1',
        });
        expect(JSON.parse(iceCandidateMessage('PC-1', null)).payload.candidate).toBeNull();
    });
});

describe('buildRtcConfiguration', () => {
    const turn = { username: 'u', password: 'p', ttl: 60, uris: ['turn:host:3478'] };

    it('uses the backend-reported STUN server and TURN credentials', () => {
        expect(
            buildRtcConfiguration({ stunServerUrl: 'stun:example:3478', forceTurnRelay: false, turnCredentials: turn }),
        ).toEqual({
            iceServers: [
                { urls: ['stun:example:3478'] },
                { urls: ['turn:host:3478'], username: 'u', credential: 'p' },
            ],
        });
    });

    it('omits STUN when the backend disables it', () => {
        expect(
            buildRtcConfiguration({ stunServerUrl: null, forceTurnRelay: false, turnCredentials: null }).iceServers,
        ).toEqual([]);
    });

    it('is relay-only and skips STUN when TURN relay is forced', () => {
        const config = buildRtcConfiguration({
            stunServerUrl: 'stun:example:3478',
            forceTurnRelay: true,
            turnCredentials: turn,
        });
        expect(config.iceTransportPolicy).toBe('relay');
        expect(config.iceServers).toEqual([{ urls: ['turn:host:3478'], username: 'u', credential: 'p' }]);
    });
});
