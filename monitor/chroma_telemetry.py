"""Disable Chroma 0.6.3 event batching as well as remote product telemetry."""

from chromadb.telemetry.product import ProductTelemetryClient, ProductTelemetryEvent
from overrides import override


class DisabledTelemetry(ProductTelemetryClient):
    # The stock Posthog client batches events even with anonymized_telemetry=False.
    # Its shared buffer can raise KeyError during concurrent get/query operations.
    @override
    def capture(self, event: ProductTelemetryEvent) -> None:
        pass
