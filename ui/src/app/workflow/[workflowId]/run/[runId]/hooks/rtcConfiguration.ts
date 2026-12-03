import type { TurnCredentialsResponse } from '@/client/types.gen';

interface RtcConfigurationInputs {
    // STUN server reported by the backend (/health); null when STUN is disabled.
    stunServerUrl: string | null | undefined;
    // Diagnostic: restrict the browser to relay candidates so media must
    // traverse TURN. A TURN misconfiguration then surfaces as an ICE failure
    // instead of silently falling back to host/srflx.
    forceTurnRelay: boolean;
    // Time-limited credentials from the backend; null when TURN is unavailable.
    turnCredentials: TurnCredentialsResponse | null;
}

export function buildRtcConfiguration({
    stunServerUrl,
    forceTurnRelay,
    turnCredentials,
}: RtcConfigurationInputs): RTCConfiguration {
    const iceServers: RTCIceServer[] = [];

    // A `stun:` entry can only yield srflx, never relay — and srflx has been
    // seen leaking through iceTransportPolicy: 'relay', so skip it entirely.
    if (stunServerUrl && !forceTurnRelay) {
        iceServers.push({ urls: [stunServerUrl] });
    }

    if (turnCredentials?.uris && turnCredentials.uris.length > 0) {
        iceServers.push({
            urls: turnCredentials.uris,
            username: turnCredentials.username,
            credential: turnCredentials.password,
        });
    }

    return forceTurnRelay
        ? { iceServers, iceTransportPolicy: 'relay' }
        : { iceServers };
}
