import { useCallback, useEffect, useRef, useState } from "react";

import { client } from "@/client/client.gen";
import { getTurnCredentialsApiV1TurnCredentialsGet, validateUserConfigurationsApiV1UserConfigurationsUserValidateGet, validateWorkflowApiV1WorkflowWorkflowIdValidatePost } from "@/client/sdk.gen";
import { TurnCredentialsResponse } from "@/client/types.gen";
import { WorkflowValidationError } from "@/components/flow/types";
import type { ConversationNodeTransitionItem } from "@/components/workflow/conversation";
import { useAppConfig } from "@/context/AppConfigContext";
import { resolveBrowserBackendUrl } from '@/lib/apiClient';
import { detailFromError } from '@/lib/apiError';
import logger from '@/lib/logger';
import { createUuid } from '@/lib/uuid';

import { buildRtcConfiguration } from "./rtcConfiguration";
import {
    buildSignalingUrl,
    CALL_ENDED_CLOSE_REASON,
    iceCandidateMessage,
    offerMessage,
    parseServerMessage,
    signalingProtocols,
} from "./signalingMessages";
import { useDeviceInputs } from "./useDeviceInputs";
import { useRealtimeFeedback } from "./useRealtimeFeedback";

interface UseWebSocketRTCProps {
    workflowId: number;
    workflowRunId: number;
    accessToken: string | null;
    initialContextVariables?: Record<string, string> | null;
    onNodeTransition?: (transition: ConversationNodeTransitionItem) => void;
}

type ConnectionStatus = 'idle' | 'connecting' | 'connected' | 'failed';

interface CleanupConnectionOptions {
    graceful?: boolean;
    status?: ConnectionStatus;
    closeWebSocket?: boolean;
    closePeerConnection?: boolean;
    delayPeerClose?: boolean;
}

// Delay before closing the peer connection after a user-initiated stop, so the
// final audio/signalling frames can flush.
const PEER_CLOSE_DELAY_MS = 500;

// 'disconnected' is transient in WebRTC and usually recovers on its own (brief
// network blip, Wi-Fi roam). Only treat it as a hang-up if it persists.
const DISCONNECTED_GRACE_MS = 5000;

// A signalling socket that neither opens nor errors would otherwise leave the
// call stuck on "connecting" indefinitely.
const WEBSOCKET_CONNECT_TIMEOUT_MS = 10000;

const MICROPHONE_CONSTRAINTS: MediaTrackConstraints = {
    echoCancellation: true,
    noiseSuppression: true,
    autoGainControl: true,
    channelCount: 1,
};

const HANDLED_SERVICE_ERROR_TYPES = new Set([
    'quota_exceeded',
    'insufficient_credits',
    'invalid_service_key',
    'service_key_org_mismatch',
    'quota_check_failed',
]);

// Errors meaning this run can never be called again. Retrying reaches the same
// refusal, so the session is closed out as completed and the caller is left to
// start a fresh run rather than being offered a retry that cannot succeed.
const SPENT_RUN_ERROR_TYPES = new Set(['workflow_run_already_completed']);

export const useWebSocketRTC = ({ workflowId, workflowRunId, accessToken, initialContextVariables, onNodeTransition }: UseWebSocketRTCProps) => {
    const [connectionStatus, setConnectionStatus] = useState<ConnectionStatus>('idle');
    const [connectionActive, setConnectionActive] = useState(false);
    const [isCompleted, setIsCompleted] = useState(false);
    const [apiKeyModalOpen, setApiKeyModalOpen] = useState(false);
    const [apiKeyError, setApiKeyError] = useState<string | null>(null);
    const [apiKeyErrorCode, setApiKeyErrorCode] = useState<string | null>(null);
    const [workflowConfigModalOpen, setWorkflowConfigModalOpen] = useState(false);
    const [workflowConfigError, setWorkflowConfigError] = useState<string | null>(null);
    const [isStarting, setIsStarting] = useState(false);
    const initialContext = initialContextVariables || {};
    const { config: appConfig, loading: appConfigLoading, refresh: refreshAppConfig } = useAppConfig();
    const { feedbackMessages, handleFeedbackMessage } = useRealtimeFeedback(onNodeTransition);

    const {
        audioInputs,
        selectedAudioInput,
        setSelectedAudioInput,
        permissionError,
        setPermissionError,
        getAudioInputDevices
    } = useDeviceInputs();

    // TURN server credentials fetched at runtime from backend API
    // Uses time-limited credentials (TURN REST API) for security
    const turnCredentialsRef = useRef<TurnCredentialsResponse | null>(null);

    const audioRef = useRef<HTMLAudioElement>(null);
    const pcRef = useRef<RTCPeerConnection | null>(null);
    const wsRef = useRef<WebSocket | null>(null);
    const localStreamRef = useRef<MediaStream | null>(null);
    const connectionActiveRef = useRef(connectionActive);
    const isCompletedRef = useRef(isCompleted);
    const gracefulDisconnectRef = useRef(false);
    const disconnectTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
    const pcId = useRef(`PC-${createUuid()}`);

    useEffect(() => {
        connectionActiveRef.current = connectionActive;
    }, [connectionActive]);

    useEffect(() => {
        isCompletedRef.current = isCompleted;
    }, [isCompleted]);

    const closePeerConnection = useCallback((pc: RTCPeerConnection | null, delayClose = false) => {
        if (!pc) return;

        if (pc.getTransceivers) {
            pc.getTransceivers().forEach((transceiver) => {
                if (transceiver.stop) {
                    try {
                        transceiver.stop();
                    } catch (e) {
                        logger.debug('Failed to stop transceiver during cleanup:', e);
                    }
                }
            });
        }

        pc.getSenders().forEach((sender) => {
            if (sender.track) {
                sender.track.stop();
            }
        });

        const close = () => {
            if (pcRef.current === pc) {
                pcRef.current = null;
            }
            if (pc.signalingState !== 'closed') {
                pc.close();
            }
        };

        if (delayClose) {
            setTimeout(close, PEER_CLOSE_DELAY_MS);
        } else {
            close();
        }
    }, []);

    const stopLocalStream = useCallback(() => {
        // Release the microphone so the device is freed for a subsequent call.
        // Stopping the sender tracks via pc.getSenders() alone can leave the
        // browser holding the mic, blocking the next getUserMedia().
        if (localStreamRef.current) {
            localStreamRef.current.getTracks().forEach((track) => track.stop());
            localStreamRef.current = null;
        }
    }, []);

    const clearDisconnectTimer = useCallback(() => {
        if (disconnectTimerRef.current) {
            clearTimeout(disconnectTimerRef.current);
            disconnectTimerRef.current = null;
        }
    }, []);

    const cleanupConnection = useCallback((options: CleanupConnectionOptions = {}) => {
        const graceful = options.graceful ?? true;
        const status = options.status ?? (graceful ? 'idle' : 'failed');

        clearDisconnectTimer();

        gracefulDisconnectRef.current = graceful;
        connectionActiveRef.current = false;
        isCompletedRef.current = graceful;

        setConnectionActive(false);
        setIsCompleted(graceful);
        setConnectionStatus(status);

        if (options.closeWebSocket !== false) {
            const ws = wsRef.current;
            if (ws && ws.readyState !== WebSocket.CLOSED && ws.readyState !== WebSocket.CLOSING) {
                ws.close();
            }
            wsRef.current = null;
        }

        stopLocalStream();

        if (options.closePeerConnection !== false) {
            closePeerConnection(pcRef.current, options.delayPeerClose ?? false);
        }
    }, [clearDisconnectTimer, closePeerConnection, stopLocalStream]);

    const createPeerConnection = () => {
        const rtcConfiguration = buildRtcConfiguration({
            stunServerUrl: appConfig?.stunServerUrl,
            forceTurnRelay: Boolean(appConfig?.forceTurnRelay),
            turnCredentials: turnCredentialsRef.current,
        });
        if (appConfig?.forceTurnRelay) {
            logger.info('FORCE_TURN_RELAY is on — restricting browser ICE to relay candidates only');
        }

        const pc = new RTCPeerConnection(rtcConfiguration);

        // Set up ICE candidate trickling
        pc.addEventListener('icecandidate', (event) => {
            const ws = wsRef.current;
            if (ws?.readyState !== WebSocket.OPEN) return;

            ws.send(iceCandidateMessage(pcId.current, event.candidate));
            logger.debug(
                event.candidate
                    ? `Sending ICE candidate: ${event.candidate.candidate}`
                    : 'Sending end-of-candidates signal',
            );
        });

        const handlePeerStateChange = () => {
            logger.info(`Peer connection state changed: ${pc.connectionState}; ICE: ${pc.iceConnectionState}`);

            if (
                pc.connectionState === 'connected' ||
                pc.iceConnectionState === 'connected' ||
                pc.iceConnectionState === 'completed'
            ) {
                // Recovered from a transient drop.
                clearDisconnectTimer();
                setConnectionStatus('connected');
                return;
            }

            if (pc.connectionState === 'failed' || pc.iceConnectionState === 'failed') {
                cleanupConnection({ graceful: false, status: 'failed' });
                return;
            }

            if (pc.connectionState === 'closed' || pc.iceConnectionState === 'closed') {
                logger.info('Peer connection closed - cleaning up connection');
                cleanupConnection({ graceful: true, status: 'idle' });
                return;
            }

            if (
                (pc.connectionState === 'disconnected' || pc.iceConnectionState === 'disconnected') &&
                !disconnectTimerRef.current
            ) {
                logger.info('Peer connection disconnected - waiting for recovery');
                disconnectTimerRef.current = setTimeout(() => {
                    disconnectTimerRef.current = null;
                    if (pc.connectionState === 'disconnected' || pc.iceConnectionState === 'disconnected') {
                        logger.info('Peer connection did not recover - cleaning up connection');
                        cleanupConnection({ graceful: true, status: 'idle' });
                    }
                }, DISCONNECTED_GRACE_MS);
            }
        };

        pc.addEventListener('iceconnectionstatechange', handlePeerStateChange);
        pc.addEventListener('connectionstatechange', handlePeerStateChange);

        pc.addEventListener('track', (evt) => {
            if (evt.track.kind === 'audio' && audioRef.current) {
                audioRef.current.srcObject = evt.streams[0];
            }
        });

        pcRef.current = pc;
        return pc;
    };

    const handleServerError = useCallback((payload: { message?: string; error_type?: string }) => {
        const errorType = payload.error_type;

        if (errorType && HANDLED_SERVICE_ERROR_TYPES.has(errorType)) {
            // Handled business-logic case (quota / service key): log as info and
            // show the user a dialog instead of a generic failure.
            logger.info('Quota/service key error, showing user dialog:', payload.message);
            setApiKeyErrorCode(errorType);
            setApiKeyError(payload.message || 'Service quota exceeded');
            setApiKeyModalOpen(true);
            cleanupConnection({ graceful: false, status: 'failed' });
            return;
        }

        if (errorType && SPENT_RUN_ERROR_TYPES.has(errorType)) {
            logger.info('Run is no longer callable:', payload.message);
            setPermissionError(payload.message || 'This test run has already finished.');
            // Completed rather than failed: the run did its work, so the footer
            // offers a new test instead of a retry that would be refused again.
            cleanupConnection({ graceful: true, status: 'idle' });
            return;
        }

        logger.error('Server error:', payload);
        setPermissionError(payload.message || 'Server error');
        cleanupConnection({ graceful: false, status: 'failed' });
    }, [cleanupConnection, setPermissionError]);

    const connectWebSocket = useCallback(async () => {
        if (!accessToken) {
            throw new Error('Not authenticated');
        }

        // Single source of truth for the browser→API base URL: the centrally
        // resolved API client config (NEXT_PUBLIC_BACKEND_URL → the backend
        // endpoint reported by /health → window.location.origin).
        const wsUrl = buildSignalingUrl(
            client.getConfig().baseUrl || resolveBrowserBackendUrl(),
            workflowId,
            workflowRunId,
        );

        return new Promise<void>((resolve, reject) => {
            logger.info(`Connecting to WebSocket: ${wsUrl}`);

            const ws = new WebSocket(wsUrl, signalingProtocols(accessToken));

            const connectTimer = setTimeout(() => {
                ws.onopen = null;
                ws.onerror = null;
                ws.onclose = null;
                ws.close();
                reject(new Error(`WebSocket connection timed out at ${wsUrl}`));
            }, WEBSOCKET_CONNECT_TIMEOUT_MS);

            ws.onopen = () => {
                clearTimeout(connectTimer);
                logger.info('WebSocket connected');
                wsRef.current = ws;
                resolve();
            };

            ws.onerror = (error) => {
                clearTimeout(connectTimer);
                logger.error('WebSocket error:', error);
                reject(new Error(`WebSocket connection failed at ${wsUrl}`));
            };

            ws.onclose = (event) => {
                clearTimeout(connectTimer);
                logger.info('WebSocket closed');
                wsRef.current = null;
                if (event.reason === CALL_ENDED_CLOSE_REASON) {
                    cleanupConnection({
                        graceful: true,
                        status: 'idle',
                        closeWebSocket: false,
                    });
                    return;
                }
                // Don't set failed status if already completed (graceful disconnect)
                if (
                    connectionActiveRef.current &&
                    !isCompletedRef.current &&
                    !gracefulDisconnectRef.current
                ) {
                    setConnectionStatus('failed');
                }
            };

            ws.onmessage = async (event) => {
                const message = parseServerMessage(event.data);
                if (!message) {
                    logger.warn('Ignoring malformed signaling message');
                    return;
                }

                try {
                    switch (message.type) {
                        case 'answer': {
                            // Set remote description immediately (may have no candidates)
                            logger.debug('Received answer from server');
                            const pc = pcRef.current;
                            if (pc) {
                                await pc.setRemoteDescription({
                                    type: 'answer',
                                    sdp: message.payload.sdp,
                                });
                                connectionActiveRef.current = true;
                                setConnectionActive(true);
                                logger.info('Remote description set');
                            }
                            return;
                        }

                        case 'ice-candidate': {
                            const candidate = message.payload.candidate;
                            if (!candidate) {
                                logger.debug('Received end-of-candidates signal from server');
                                return;
                            }
                            try {
                                await pcRef.current?.addIceCandidate(candidate);
                                logger.debug(`Added remote ICE candidate: ${candidate.candidate}`);
                            } catch (e) {
                                logger.error('Failed to add ICE candidate:', e);
                            }
                            return;
                        }

                        case 'error':
                            handleServerError(message.payload);
                            return;

                        case 'call-ended':
                            logger.info('Call ended by server:', message.payload);
                            cleanupConnection({ graceful: true, status: 'idle' });
                            return;

                        default:
                            // Everything else is realtime feedback for the conversation view.
                            handleFeedbackMessage(message);
                    }
                } catch (e) {
                    logger.error('Failed to handle WebSocket message:', e);
                }
            };
        });
    }, [accessToken, workflowId, workflowRunId, cleanupConnection, handleServerError, handleFeedbackMessage]);

    const negotiate = async () => {
        const pc = pcRef.current;
        const ws = wsRef.current;

        if (!pc || !ws || ws.readyState !== WebSocket.OPEN) {
            throw new Error('Cannot negotiate: peer connection or WebSocket not ready');
        }

        // Create offer
        const offer = await pc.createOffer();
        await pc.setLocalDescription(offer);

        const localDescription = pc.localDescription;
        if (!localDescription) {
            throw new Error('Local description missing after createOffer');
        }

        // Send offer immediately via WebSocket (without waiting for ICE gathering)
        ws.send(offerMessage({
            sdp: localDescription.sdp,
            pcId: pcId.current,
            workflowId,
            workflowRunId,
            callContextVars: initialContext,
        }));
        logger.info('Sent offer via WebSocket (ICE trickling enabled)');
    };

    // Time-limited TURN credentials from the backend. Skipped when the server
    // reports no TURN server, which avoids a 503 on OSS local deployments that
    // don't run coturn. Never throws: the call can proceed on STUN alone.
    const fetchTurnCredentials = async () => {
        if (appConfig?.turnEnabled === false) {
            logger.info('TURN server disabled in app config, using STUN only');
            return;
        }
        try {
            const turnResponse = await getTurnCredentialsApiV1TurnCredentialsGet({
                headers: {
                    'Authorization': `Bearer ${accessToken}`,
                },
            });
            if (turnResponse.data) {
                turnCredentialsRef.current = turnResponse.data;
                logger.info(`TURN credentials obtained, TTL: ${turnResponse.data.ttl}s`);
            } else if (turnResponse.response?.status === 503) {
                // TURN not configured on server - this is OK, we'll use STUN only
                logger.info('TURN server not configured, using STUN only');
            } else {
                logger.warn(`Failed to fetch TURN credentials: ${turnResponse.response?.status}`);
            }
        } catch (e) {
            logger.warn('Failed to fetch TURN credentials, continuing without TURN:', e);
        }
    };

    const acquireMicrophone = async (): Promise<MediaStream> => {
        const audio: MediaTrackConstraints = selectedAudioInput
            ? { ...MICROPHONE_CONSTRAINTS, deviceId: { exact: selectedAudioInput } }
            : MICROPHONE_CONSTRAINTS;
        try {
            const stream = await navigator.mediaDevices.getUserMedia({ audio });
            // Release any stream still held from a prior attempt before
            // retaining the new one, so re-entry can't leak a device.
            stopLocalStream();
            localStreamRef.current = stream;
            return stream;
        } catch (err) {
            logger.error(`Could not acquire media: ${err}`);
            throw new Error('Could not acquire media');
        }
    };

    const start = async () => {
        if (isStarting || !accessToken) return;
        gracefulDisconnectRef.current = false;
        connectionActiveRef.current = false;
        isCompletedRef.current = false;
        setIsStarting(true);
        setConnectionActive(false);
        setIsCompleted(false);
        setPermissionError(null);
        setConnectionStatus('connecting');

        try {
            // The three pre-flight calls are independent, so run them together
            // instead of paying their round trips one after another.
            const authHeaders = { 'Authorization': `Bearer ${accessToken}` };
            const [, response, workflowResponse] = await Promise.all([
                fetchTurnCredentials(),
                validateUserConfigurationsApiV1UserConfigurationsUserValidateGet({
                    headers: authHeaders,
                }),
                validateWorkflowApiV1WorkflowWorkflowIdValidatePost({
                    path: {
                        workflow_id: workflowId,
                    },
                    headers: authHeaders,
                }),
            ]);

            // Validate API keys
            if (response.error) {
                const isServiceUnavailable = response.response?.status === 503;
                const message = detailFromError(
                    response.error,
                    isServiceUnavailable
                        ? 'Dograh is temporarily unavailable. Please try again later.'
                        : 'API Key Error',
                );

                if (isServiceUnavailable) {
                    // MPS is a Dograh-owned dependency. Do not tell the customer
                    // to change credentials when Dograh could not validate them.
                    setApiKeyModalOpen(false);
                    setApiKeyError(null);
                    setApiKeyErrorCode(null);
                    setPermissionError(message);
                    setConnectionStatus('failed');
                    return;
                }

                setApiKeyModalOpen(true);
                setApiKeyErrorCode('invalid_api_key');
                setApiKeyError(message);
                setConnectionStatus('failed');
                return;
            }

            // Validate workflow
            if (workflowResponse.error) {
                setWorkflowConfigModalOpen(true);
                let msg = 'Workflow validation failed';
                const errorDetail = workflowResponse.error as { detail?: { errors: WorkflowValidationError[] } };
                if (errorDetail?.detail?.errors) {
                    msg = errorDetail.detail.errors
                        .map(err => `${err.kind}: ${err.message}`)
                        .join('\n');
                }
                setWorkflowConfigError(msg);
                setConnectionStatus('failed');
                return;
            }

            // The signalling socket and the microphone are independent too.
            // allSettled (not all) so a late-resolving stream is always
            // retained in localStreamRef and released by the cleanup below.
            const [socketResult, micResult] = await Promise.allSettled([
                connectWebSocket(),
                acquireMicrophone(),
            ]);
            if (socketResult.status === 'rejected') throw socketResult.reason;
            if (micResult.status === 'rejected') throw micResult.reason;

            const pc = createPeerConnection();
            const stream = micResult.value;
            stream.getTracks().forEach((track) => {
                pc.addTrack(track, stream);
            });
            await negotiate();
        } catch (error) {
            logger.error('Failed to start connection:', error);
            if (error instanceof Error) {
                setPermissionError(error.message);
            }
            // Release whatever was already opened (socket, peer connection,
            // microphone) instead of leaving it dangling after a failed start.
            cleanupConnection({ graceful: false, status: 'failed' });
        } finally {
            setIsStarting(false);
        }
    };

    const stop = () => {
        cleanupConnection({ graceful: true, status: 'idle', delayPeerClose: true });
    };

    // Cleanup on unmount
    useEffect(() => {
        return () => {
            clearDisconnectTimer();
            stopLocalStream();
            // Detach handlers first: a late onclose/state event must not call
            // setState on an unmounted component.
            const ws = wsRef.current;
            if (ws) {
                ws.onopen = null;
                ws.onerror = null;
                ws.onclose = null;
                ws.onmessage = null;
                ws.close();
                wsRef.current = null;
            }
            const pc = pcRef.current;
            if (pc) {
                pc.close();
                pcRef.current = null;
            }
        };
    }, [clearDisconnectTimer, stopLocalStream]);

    return {
        audioRef,
        audioInputs,
        selectedAudioInput,
        setSelectedAudioInput,
        // Auto-starting callers must wait on both: /api/config/version resolves
        // 200 even when its backend healthcheck failed, defaulting forceTurnRelay
        // to false, so only a 'reachable' backendStatus confirms the real value.
        appConfig,
        appConfigLoading,
        refreshAppConfig,
        connectionActive,
        permissionError,
        isCompleted,
        apiKeyModalOpen,
        setApiKeyModalOpen,
        apiKeyError,
        apiKeyErrorCode,
        workflowConfigError,
        workflowConfigModalOpen,
        setWorkflowConfigModalOpen,
        connectionStatus,
        start,
        stop,
        isStarting,
        initialContext,
        getAudioInputDevices,
        feedbackMessages,
    };
};
