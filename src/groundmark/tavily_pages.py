import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from groundmark.budget import BudgetRefused
from groundmark.evidence_units import (
    EvidenceCoverageError,
    FetchFailure,
    SourceRevision,
    make_revision,
)
from groundmark.models import ResearchFailure
from groundmark.providers import ProviderFailure
from groundmark.runtime import Calls
from groundmark.sources import canonical_url, private_json


class _CachedRevision(BaseModel):
    exact_content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    retrieved_at: str = Field(min_length=1)
    completeness_status: Literal["complete", "truncated"]
    truncated_at_chars: int | None = Field(default=None, ge=0)
    raw_chars: int | None = Field(default=None, ge=0)
    dropped_units: int = Field(default=0, ge=0)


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
        path = self._cache_key(url)
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            return None
        except OSError:
            raise ResearchFailure("invalid_cache_entry") from None
        try:
            metadata = _CachedRevision.model_validate_json(raw, strict=True)
            digest = metadata.exact_content_sha256
            text = self._revision_text(self.cache_dir / "revisions" / f"{digest}.json", digest)
        except (OSError, ValueError):
            raise ResearchFailure("invalid_cache_entry") from None
        raw_chars = len(text) if metadata.raw_chars is None else metadata.raw_chars
        truncated = metadata.completeness_status == "truncated"
        cut = metadata.truncated_at_chars if truncated else len(text)
        if raw_chars < len(text) or cut is None or cut > len(text):
            raise ResearchFailure("invalid_cache_entry")
        revision = make_revision(url, text, metadata.retrieved_at, url=url)
        if truncated:
            units = [unit for unit in revision.units if unit.end <= cut]
            revision.completeness_status = "truncated"
            revision.truncated_at_chars = units[-1].end if units else 0
            revision.raw_chars = raw_chars
            revision.dropped_units = max(
                metadata.dropped_units, revision.dropped_units + len(revision.units) - len(units)
            )
            revision.units = units
        return revision

    @staticmethod
    def _revision_text(path: Path, digest: str) -> str:
        text = json.loads(path.read_bytes())
        if not isinstance(text, str) or hashlib.sha256(text.encode()).hexdigest() != digest:
            raise ValueError("Invalid cached revision")
        return text

    def _remember(self, revision: SourceRevision) -> None:
        digest = revision.exact_content_sha256
        path = self.cache_dir / "revisions" / f"{digest}.json"
        try:
            self._revision_text(path, digest)
        except FileNotFoundError:
            private_json(path, revision.content)
        except (OSError, ValueError):
            raise ResearchFailure("invalid_cache_entry") from None
        private_json(
            self._cache_key(revision.url), revision.model_dump(exclude={"units", "content"})
        )

    def fetch(self, urls: list[str]) -> list[SourceRevision | FetchFailure]:
        outcomes: dict[str, SourceRevision | FetchFailure] = {}
        pending = {}
        for url in urls:
            try:
                cached = self._cached(url)
            except EvidenceCoverageError as error:
                outcomes[url] = FetchFailure(url=url, reason=str(error))
                continue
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
                    try:
                        revision = make_revision(url, text, retrieved_at, url=url)
                    except EvidenceCoverageError as error:
                        outcomes[url] = FetchFailure(url=url, reason=str(error))
                        continue
                    self._remember(revision)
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
