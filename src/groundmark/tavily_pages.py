import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from groundmark.budget import BudgetRefused
from groundmark.evidence_units import FetchFailure, SourceRevision, make_revision
from groundmark.providers import ProviderFailure
from groundmark.runtime import Calls
from groundmark.sources import canonical_url, private_json


class TavilyPageFetcher:
    def __init__(self, calls: Calls, *, use_cache: bool):
        self.calls = calls
        self.use_cache = use_cache
        self.cache_dir = calls.settings.cache_dir / "extract"

    def _cache_key(self, url: str) -> Path:
        # Keep Markdown revisions independent of old plain-text snapshots.
        digest = hashlib.sha256((canonical_url(url) or url).encode()).hexdigest()
        return self.cache_dir / f"markdown-basic-{digest}.json"

    def _cached(self, url: str) -> SourceRevision | None:
        if not self.use_cache:
            return None
        try:
            metadata = json.loads(self._cache_key(url).read_bytes())
            digest = metadata["exact_content_sha256"]
            if (
                not isinstance(digest, str)
                or len(digest) != 64
                or not all(char in "0123456789abcdef" for char in digest)
            ):
                return None
            text = json.loads((self.cache_dir / "revisions" / f"{digest}.json").read_bytes())
            if hashlib.sha256(text.encode()).hexdigest() != digest:
                return None
            revision = make_revision(url, text, metadata["retrieved_at"], url=url)
            if metadata["completeness_status"] == "truncated":
                # Entries written before whole-unit truncation stored an already cut page.
                revision.completeness_status = "truncated"
                revision.truncated_at_chars = (
                    revision.truncated_at_chars or metadata["truncated_at_chars"]
                )
                revision.raw_chars = metadata.get("raw_chars") or revision.raw_chars
            return revision
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return None

    def _remember(self, revision: SourceRevision) -> None:
        path = self.cache_dir / "revisions" / f"{revision.exact_content_sha256}.json"
        if not path.is_file():
            private_json(path, revision.content)
        private_json(
            self._cache_key(revision.url), revision.model_dump(exclude={"units", "content"})
        )

    def fetch(self, urls: list[str]) -> list[SourceRevision | FetchFailure]:
        outcomes: dict[str, SourceRevision | FetchFailure] = {}
        pending = {}
        for url in urls:
            cached = self._cached(url)
            if cached is None:
                pending[canonical_url(url)] = url
            else:
                outcomes[url] = cached
        if pending:
            try:
                response = self.calls.extract(list(pending.values()))
            except (ProviderFailure, BudgetRefused) as error:
                reason = f"Extract unavailable ({error.kind})"
                outcomes.update(
                    {url: FetchFailure(url=url, reason=reason) for url in pending.values()}
                )
            else:
                retrieved_at = datetime.now(UTC).isoformat()
                for item in response.pages:
                    if not isinstance(item, dict):
                        continue
                    url = pending.get(canonical_url(str(item.get("url", ""))))
                    text = item.get("raw_content")
                    if url is None or not isinstance(text, str) or not text.strip():
                        continue
                    if self.calls.credentials.redact(text) != text:
                        continue
                    revision = make_revision(url, text, retrieved_at, url=url)
                    try:
                        self._remember(revision)
                    except OSError:
                        # Provider receipts are collected independently of the replay cache.
                        pass
                    outcomes[url] = revision
                for item in response.failures:
                    if isinstance(item, dict):
                        url = pending.get(canonical_url(str(item.get("url", ""))))
                        if url is not None:
                            outcomes.setdefault(
                                url,
                                FetchFailure(url=url, reason="Extract reported a failed result"),
                            )
        return [
            outcomes.get(url) or FetchFailure(url=url, reason="Extract returned no usable page")
            for url in urls
        ]
