"""L0 -- the ``video`` payload: a clip as the frames a model reads, at a fixed frame rate.

A video rides as its sampled frames, each a base64 JPEG, plus the rate they were sampled at:
frame ``k`` is the picture at ``k / fps`` seconds into the clip. Sampling is the dataset's, done
once at provision time, so the server and the reference read the same pictures rather than each
decoding a container file with its own sampler (two uniform samplers seldom pick the same frames).
On the OpenAI chat wire it is a ``video_url`` part whose URL is ``data:video/jpeg;base64,`` followed
by the frames joined with commas, the multi-frame form vLLM reads.
"""

from __future__ import annotations

from hls.core.payloads import Payload, register_payload


@register_payload("video")
class VideoPayload(Payload):
    modality: str = "video"
    #: The frames, each base64 JPEG bytes, in time order.
    frames_b64: list[str]
    #: Frames per second they were sampled at.
    fps: float
    width: int | None = None
    height: int | None = None

    def data_uri(self) -> str:
        return "data:video/jpeg;base64," + ",".join(self.frames_b64)


__all__ = ["VideoPayload"]
