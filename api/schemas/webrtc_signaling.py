"""Wire format of the WebRTC signaling WebSocket (``/ws/signaling``).

Every message is ``{"type": <str>, "payload": {...}}``. Inbound messages are a
discriminated union on ``type``, so the handler dispatches on the model class
instead of comparing strings and a malformed payload is rejected in one place
rather than discovered field by field. Outbound messages have typed builders so
the shape the browser relies on is defined once.

The browser-side counterpart lives in
``ui/src/app/workflow/[workflowId]/run/[runId]/hooks/signalingMessages.ts``.
"""

from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter


class _SignalingModel(BaseModel):
    # Clients also send informational fields (e.g. workflow_id in an offer);
    # ignore what the server does not use rather than rejecting the message.
    model_config = ConfigDict(extra="ignore")


# --------------------------------------------------------------------------- #
# Inbound (browser -> server)
# --------------------------------------------------------------------------- #


class OfferPayload(_SignalingModel):
    pc_id: str = Field(min_length=1)
    sdp: str = Field(min_length=1)
    type: str = Field(min_length=1)
    call_context_vars: dict[str, Any] | None = None


class IceCandidateInit(_SignalingModel):
    candidate: str = ""
    sdpMid: str | None = None
    sdpMLineIndex: int | None = None


class IceCandidatePayload(_SignalingModel):
    pc_id: str = Field(min_length=1)
    # null is the browser's end-of-candidates marker.
    candidate: IceCandidateInit | None = None


class RenegotiatePayload(_SignalingModel):
    pc_id: str = Field(min_length=1)
    sdp: str = Field(min_length=1)
    type: str = Field(min_length=1)
    restart_pc: bool = False


class OfferMessage(_SignalingModel):
    type: Literal["offer"]
    payload: OfferPayload


class IceCandidateMessage(_SignalingModel):
    type: Literal["ice-candidate"]
    payload: IceCandidatePayload


class RenegotiateMessage(_SignalingModel):
    type: Literal["renegotiate"]
    payload: RenegotiatePayload


SignalingMessage = Annotated[
    Union[OfferMessage, IceCandidateMessage, RenegotiateMessage],
    Field(discriminator="type"),
]

_signaling_message_adapter: TypeAdapter[SignalingMessage] = TypeAdapter(
    SignalingMessage
)


def parse_signaling_message(raw: object) -> SignalingMessage:
    """Validate a decoded JSON message. Raises ``pydantic.ValidationError``."""
    return _signaling_message_adapter.validate_python(raw)


# --------------------------------------------------------------------------- #
# Outbound (server -> browser)
# --------------------------------------------------------------------------- #


class ErrorPayload(_SignalingModel):
    message: str | None = None
    error_type: str | None = None


class AnswerPayload(_SignalingModel):
    sdp: str
    type: str = "answer"
    pc_id: str


class CallEndedPayload(_SignalingModel):
    workflow_run_id: int
    pc_id: str
    reason: str


class ErrorMessage(_SignalingModel):
    type: Literal["error"] = "error"
    payload: ErrorPayload


class AnswerMessage(_SignalingModel):
    type: Literal["answer"] = "answer"
    payload: AnswerPayload


class CallEndedMessage(_SignalingModel):
    type: Literal["call-ended"] = "call-ended"
    payload: CallEndedPayload


OutboundMessage = Union[ErrorMessage, AnswerMessage, CallEndedMessage]


def error_message(message: str | None, error_type: str | None = None) -> ErrorMessage:
    return ErrorMessage(payload=ErrorPayload(message=message, error_type=error_type))


def to_wire(message: OutboundMessage) -> dict:
    """Serialize for ``WebSocket.send_json``; unset optional fields are omitted."""
    return message.model_dump(exclude_none=True)
