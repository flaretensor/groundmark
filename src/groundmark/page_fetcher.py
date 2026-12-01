from typing import Protocol

from groundmark.evidence_units import FetchFailure, SourceRevision


class PageFetcher(Protocol):
    def fetch(self, urls: list[str]) -> list[SourceRevision | FetchFailure]:
        """Acquire a document revision or report a failure for each requested URL."""
        ...
