"""Source adapters: stream transport lives here, analysis does not.

Adapters yield ``SampledFrame`` sequences; feeding them through a
detection pipeline is the session's job (``sources.session``), so RTSP,
recorded clips and future integrations (Frigate events, MediaMTX) share
one analysis contract.
"""

from .rtsp import RTSPSource
from .session import SessionSummary, SourceSession

__all__ = ["RTSPSource", "SessionSummary", "SourceSession"]
