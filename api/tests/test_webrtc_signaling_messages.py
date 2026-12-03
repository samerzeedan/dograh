"""Typed signaling messages, per-message error isolation and offer cleanup."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import ValidationError
from starlette.websockets import WebSocketDisconnect, WebSocketState

from api.routes.webrtc_signaling import (
    SignalingManager,
    SignalingSession,
    _parse_candidate,
)
from api.schemas.webrtc_signaling import (
    IceCandidateMessage,
    OfferMessage,
    OfferPayload,
    RenegotiateMessage,
    parse_signaling_message,
    to_wire,
    error_message,
)

_USER = SimpleNamespace(id=7, provider_id="user_x")


def _session(**overrides) -> SignalingSession:
    values = dict(
        workflow_id=1,
        workflow_run_id=2,
        user=_USER,
        organization_id=3,
        connection_key="conn-1",
    )
    values.update(overrides)
    return SignalingSession(**values)


def _ws() -> MagicMock:
    ws = MagicMock()
    ws.application_state = WebSocketState.CONNECTED
    ws.accept = AsyncMock()
    ws.send_json = AsyncMock()
    ws.close = AsyncMock()
    return ws


class TestParseSignalingMessage:
    def test_offer_ignores_informational_fields(self):
        message = parse_signaling_message(
            {
                "type": "offer",
                "payload": {
                    "pc_id": "PC-1",
                    "sdp": "v=0",
                    "type": "offer",
                    "workflow_id": 9,
                    "workflow_run_id": 10,
                    "call_context_vars": {"a": "b"},
                },
            }
        )
        assert isinstance(message, OfferMessage)
        assert message.payload.call_context_vars == {"a": "b"}

    def test_ice_candidate_null_is_end_of_candidates(self):
        message = parse_signaling_message(
            {"type": "ice-candidate", "payload": {"pc_id": "PC-1", "candidate": None}}
        )
        assert isinstance(message, IceCandidateMessage)
        assert message.payload.candidate is None

    def test_renegotiate_defaults_restart_pc_to_false(self):
        message = parse_signaling_message(
            {
                "type": "renegotiate",
                "payload": {"pc_id": "PC-1", "sdp": "v=0", "type": "offer"},
            }
        )
        assert isinstance(message, RenegotiateMessage)
        assert message.payload.restart_pc is False

    @pytest.mark.parametrize(
        "raw",
        [
            "not-a-dict",
            {"type": "unknown", "payload": {}},
            {"type": "offer", "payload": {"pc_id": "PC-1", "type": "offer"}},
            {"type": "offer", "payload": {"pc_id": "", "sdp": "v=0", "type": "offer"}},
            {"type": "ice-candidate", "payload": {"candidate": None}},
        ],
    )
    def test_invalid_messages_are_rejected(self, raw):
        with pytest.raises(ValidationError):
            parse_signaling_message(raw)

    def test_error_wire_format_omits_unset_fields(self):
        assert to_wire(error_message("boom")) == {
            "type": "error",
            "payload": {"message": "boom"},
        }
        assert to_wire(error_message("boom", error_type="x"))["payload"] == {
            "message": "boom",
            "error_type": "x",
        }


class TestParseCandidate:
    def test_parses_ip_and_type(self):
        candidate = _parse_candidate(
            "candidate:1 1 udp 2122260223 192.168.1.10 45406 typ host"
        )
        assert candidate.ip == "192.168.1.10"
        assert candidate.type == "host"

    @pytest.mark.parametrize("raw", ["", "garbage", "candidate:1 x udp"])
    def test_malformed_returns_none(self, raw):
        assert _parse_candidate(raw) is None


async def test_invalid_message_gets_error_and_nothing_is_dispatched():
    manager = SignalingManager()
    ws = _ws()

    with patch.object(manager, "_handle_offer", AsyncMock()) as handle_offer:
        await manager._handle_message(ws, {"type": "offer", "payload": {}}, _session())

    handle_offer.assert_not_called()
    ws.send_json.assert_awaited_once_with(
        {"type": "error", "payload": {"message": "Invalid signaling message"}}
    )


async def test_one_failing_message_does_not_end_the_signaling_loop():
    manager = SignalingManager()
    ws = _ws()
    ws.receive_json = AsyncMock(
        side_effect=[
            {"type": "renegotiate", "payload": {}},
            WebSocketDisconnect(),
        ]
    )

    with patch.object(
        manager, "_handle_message", AsyncMock(side_effect=RuntimeError("boom"))
    ) as handle_message:
        await manager.handle_websocket(ws, 1, 2, _USER, 3)

    # The loop survived the first failure and only ended on the disconnect.
    assert ws.receive_json.await_count == 2
    handle_message.assert_awaited_once()
    ws.send_json.assert_awaited_once_with(
        {"type": "error", "payload": {"message": "Signaling request failed"}}
    )


async def test_failed_initialize_closes_the_peer_connection_and_frees_the_slot():
    manager = SignalingManager()
    ws = _ws()
    concurrency = MagicMock()
    concurrency.acquire_org_slot = AsyncMock(return_value="slot")
    concurrency.bind_workflow_run = AsyncMock()
    concurrency.release_workflow_run_slot = AsyncMock()

    with (
        patch("api.routes.webrtc_signaling.call_concurrency", concurrency),
        patch(
            "api.routes.webrtc_signaling.authorize_workflow_run_start",
            AsyncMock(return_value=SimpleNamespace(has_quota=True)),
        ),
        patch(
            "api.routes.webrtc_signaling.db_client.get_workflow_run",
            AsyncMock(return_value=SimpleNamespace(is_completed=False)),
        ),
        patch(
            "api.routes.webrtc_signaling.get_ice_servers", MagicMock(return_value=[])
        ),
        patch("api.routes.webrtc_signaling.SmallWebRTCConnection") as pc_cls,
    ):
        pc = pc_cls.return_value
        pc.initialize = AsyncMock(side_effect=RuntimeError("bad sdp"))
        pc.disconnect = AsyncMock()

        with pytest.raises(RuntimeError):
            await manager._handle_offer(
                ws,
                OfferPayload(pc_id="PC-1", sdp="v=0", type="offer"),
                _session(enforce_call_concurrency=True),
            )

    pc.disconnect.assert_awaited_once()
    concurrency.release_workflow_run_slot.assert_awaited_once_with(2)
    assert manager._peer_connections == {}
    assert manager._peer_connection_owners == {}


class TestWebSocketSubprotocolAuth:
    @staticmethod
    def _ws_with(subprotocols):
        return SimpleNamespace(scope={"subprotocols": subprotocols})

    def test_token_follows_the_marker(self):
        from api.services.auth.depends import (
            WS_AUTH_SUBPROTOCOL,
            token_from_ws_subprotocols,
        )

        ws = self._ws_with([WS_AUTH_SUBPROTOCOL, "jwt.value"])
        assert token_from_ws_subprotocols(ws) == "jwt.value"

    @pytest.mark.parametrize(
        "subprotocols", [[], None, ["other", "x"], ["dograh.bearer"]]
    )
    def test_no_token_without_marker_or_value(self, subprotocols):
        from api.services.auth.depends import token_from_ws_subprotocols

        assert token_from_ws_subprotocols(self._ws_with(subprotocols)) is None

    async def test_server_selects_the_auth_subprotocol_it_was_offered(self):
        from api.services.auth.depends import WS_AUTH_SUBPROTOCOL

        manager = SignalingManager()
        ws = _ws()
        ws.scope = {"subprotocols": [WS_AUTH_SUBPROTOCOL, "jwt.value"]}
        ws.receive_json = AsyncMock(side_effect=WebSocketDisconnect())

        await manager.handle_websocket(ws, 1, 2, _USER, 3)

        ws.accept.assert_awaited_once_with(subprotocol=WS_AUTH_SUBPROTOCOL)

    async def test_no_subprotocol_selected_when_none_offered(self):
        manager = SignalingManager()
        ws = _ws()
        ws.scope = {}
        ws.receive_json = AsyncMock(side_effect=WebSocketDisconnect())

        await manager.handle_websocket(ws, 1, 2, _USER, 3)

        ws.accept.assert_awaited_once_with(subprotocol=None)
