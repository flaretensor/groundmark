import re
from collections.abc import Callable
from datetime import UTC, date, datetime
from email.utils import parsedate_to_datetime
from html import escape as html_escape
from importlib.resources import files
from pathlib import Path
from threading import Lock
from urllib.parse import quote, urlsplit

import streamlit as st

from groundmark.client import HttpClient, LocalClient, ResearchClient, RunError
from groundmark.config import MAX_QUESTION_CHARS, Settings
from groundmark.models import ClaimResult, Progress, ResearchResult, Sentence, Source
from groundmark.research import EXAMPLES
from groundmark.sources import canonical_url
from groundmark.verification import sentence_paragraphs, sentence_sources

TITLE = "Groundmark"
FAVICON = Path(str(files("groundmark") / "assets" / "favicon.png"))
SUBTITLE = (
    "Groundmark answers questions from a live web search. Sentences taken from sources link "
    "to them and are checked against the source pages."
)
HEADER_HELP = (
    "Groundmark searches the live web with Tavily. Nemotron-3.5-Super-VL on Nebius Token "
    "Factory chooses what to search and which pages to read, then writes the answer sentence "
    "by sentence and lists the claims each sentence takes from its sources. The same model "
    "checks every claim against the pages it cites and any other pages read during the run. "
    "Answers are in English.\n\n"
    "The underline under a sentence shows the result of its check. Click a sentence to "
    "jump to its claims, each source's verdict and the evidence."
)
ANSWER_HELP = {
    "synthesized": (
        "Written by the model from the sources it was shown, using its own knowledge where they "
        "fall short. Numbers link a sentence to its sources. A sentence without numbers comes "
        "from the model's own knowledge and isn't checked."
    ),
    "supported_only": (
        "Built only from claims that passed the check. Numbers link each sentence to its sources."
    ),
}
CONFLICTS_HELP = {
    "synthesized": "Points where sources disagree.",
    "supported_only": "Points where sources disagree. They are shown here and kept out of the answer.",
}
CLAIMS_HELP = (
    "Each sentence taken from sources, split into the claims it makes. Every claim is checked "
    "against the pages it cites and any other pages read during the run."
)
CONTRADICTED = (
    "A source contradicts part of this answer. Click a sentence underlined in red or orange "
    "to jump to the evidence."
)
NO_UNDERLINE = "No underline: not checked"
NO_CHECKS = "No sentences checked"
NOT_CHECKED = "Not checked"
OWN_KNOWLEDGE = "From the model's own knowledge, not checked"
PLACEHOLDER = "Ask a question about anything on the web"
EMPTY = "Enter a question first."
LENGTH = f"Questions are limited to {MAX_QUESTION_CHARS:,} characters."
BUSY = "Another question is being answered. Groundmark runs one at a time, so try again soon."
DAILY_LIMIT = (
    "The demo has reached its limit of {limit} questions a day. Try again after midnight UTC."
)
CONFIGURATION = (
    "Groundmark isn't configured. Add NEBIUS_API_KEY and TAVILY_API_KEY to .env and restart."
)
FAILED = "Something went wrong. Try again in a moment."
INSUFFICIENT = "The retrieved sources don't fully answer this question."
NO_SOURCES = "Search returned no usable sources for this question."
BUDGET = "Stopped early because the run budget was reached."
TRUNCATED = "The model ran out of output tokens before finishing."
PROVIDER = "A search or model call failed. See the Search details tab."
GAPS = "Not settled by the sources:"

PROGRESS = {
    "plan": "Planning the first search…",
    "search": "Searching the web…",
    "assess": "Deciding what to do next…",
    "extract": "Reading full pages…",
    "synthesize": "Writing the answer…",
    "verify": "Checking each claim against the pages…",
    "finalize": "Finishing up…",
}
FOLLOW_UP = "Running a follow-up search…"
STATUS = {
    "supported": ("blue", "Supported"),
    "conflicting": ("orange", "Conflicting evidence"),
    "refuted": ("red", "Refuted"),
    "not_enough_evidence": ("gray", "Not enough evidence"),
    "not_checked": ("gray", NOT_CHECKED),
}
VERDICT = {
    "supports": "Supports the claim",
    "refutes": "Refutes the claim",
    "not_enough_info": "Not enough information",
}
UNCHECKED = {
    "evidence_unavailable": "No page text was available for this source.",
    "provider_error": "The checking request failed.",
    "budget_exhausted": "The run budget ran out before this check.",
    "parse_error": "The checker's response couldn't be read.",
    "multiple_verdicts": "The checker returned more than one verdict.",
}
STOPS = {
    "completed": "the agent chose to finish",
    "max_searches": "it reached the search limit",
    "max_steps": "it reached the step limit",
    "max_extract_calls": "it reached the page-reading limit",
    "no_sources": "search returned no usable sources",
    "budget": "the run budget was reached",
    "provider_error": "a search or model call failed",
}
ACTIONS = {"search": "Search", "extract": "Read pages", "finish": "Finish"}
NOT_RUN = {
    "duplicate": "Not run: the query repeated an earlier search.",
    "invalid": "Not run: the action was missing a query or source.",
    "cap": "Not run: the limit for this action was reached.",
    "failed": "No page could be read.",
}
STAGES = {
    "decide": "Decide next step",
    "act": "Search and read",
    "synthesize": "Write answer",
    "verify": "Check claims",
    "finalize": "Finalize",
}
CITATION = re.compile(r"([ \t]*)\[(S[0-9]+)\]")
CITATIONS = re.compile(r"(?:[ \t]*\[S[0-9]+\])+")
MENTION = re.compile(r"\[?\b(S[0-9]+)\b\]?")

STYLES = """<style>
    :root{font-synthesis:none}
    b,strong{font-weight:500!important}
    [data-testid="stMainBlockContainer"]{padding:48px 24px 32px}
    [data-testid="stHeading"] h1{font-size:24px;line-height:32px;font-weight:400}
    [data-testid="stHeading"] h3{font-size:16px;line-height:24px;font-weight:500}
    [data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p,
    [data-testid="stTooltipIcon"],[data-testid="stTooltipIcon"] button{
        color:#474747;opacity:1}
    [data-testid="stCaptionContainer"] p{font-size:12px;line-height:16px}
    [data-testid="stMarkdownContainer"] :is(p,li),
    [data-testid="stExpander"] summary p,[data-testid="stExpander"] [data-testid="stText"]{
        font-size:14px;line-height:20px}
    .st-key-answer_text [data-testid="stMarkdownContainer"] p{
        font-size:16px;line-height:24px;margin-bottom:8px}
    [role="tooltip"]{color:#1B1B1B}
    [role="tooltip"] p{margin-bottom:0}
    [role="tooltip"] [data-testid="stMarkdownContainer"]{margin-bottom:0}
    [role="tooltip"] p+p{margin-top:8px}
    [data-testid="stForm"] [data-testid="stHorizontalBlock"]{
        flex-wrap:nowrap;align-items:center}
    [data-testid="stForm"] [data-testid="stColumn"]:first-child{
        flex:1 1 0;width:auto;min-width:0}
    [data-testid="stForm"] [data-testid="stColumn"]:last-child{flex:0 0 80px;width:80px;min-width:0}
    .st-key-question [data-testid="stTextInputRootElement"]{
        height:56px;border:0;box-shadow:none;border-radius:9999px;background:#E8E8E8}
    .st-key-question [data-testid="stTextInputRootElement"]:focus-within{
        outline:2px solid #BA0E06;outline-offset:4px}
    .st-key-question [data-testid="InputInstructions"]{display:none}
    .st-key-question input{background:transparent}
    .st-key-question input{
        height:56px;min-width:0;padding:0 16px;color:#1B1B1B;font-size:16px;line-height:24px}
    .st-key-question input::placeholder{color:#474747;opacity:1}
    [data-testid="stFormSubmitButton"] button,[data-testid="stButton"] button{
        height:40px;min-height:40px;border-radius:9999px}
    [data-testid="stFormSubmitButton"] button{background:#BA0E06;color:#FFFFFF}
    [data-testid="stFormSubmitButton"] button:hover{background:#BA0E06;color:#FFFFFF}
    [data-testid="stFormSubmitButton"] button p,[data-testid="stButton"] button p,[role="tab"] p{
        font-size:14px;line-height:20px;font-weight:500}
    [role="tab"]{color:#474747}
    [role="tab"][aria-selected="true"]{color:#BA0E06}
    [data-testid="stTabs"] [role="tablist"]{border-bottom-color:#C6C6C6}
    [data-testid="stMarkdownContainer"] a{
        background:#E8E8E8;color:#BA0E06;border-radius:8px;text-decoration:none}
    [data-testid="stMarkdownContainer"] a:hover{background:#E2E2E2}
    :is(.st-key-answer_text,[class*="st-key-claim_"],.st-key-conflicts)
        [data-testid="stMarkdownContainer"] a,
    [class*="st-key-source_"] summary a{
        display:inline-block;font-size:11px;line-height:16px;font-weight:500;
        padding:0 8px;white-space:nowrap}
    [class*="st-key-source_"] summary a{
        background:#E8E8E8;color:#BA0E06;border-radius:8px;text-decoration:none}
    [class*="st-key-source_"] summary a:hover{background:#E2E2E2}
    .st-key-answer_text [data-testid="stMarkdownContainer"] a.groundmark-sentence{
        display:inline;background:transparent;color:#1B1B1B;border-radius:0;
        font:inherit;padding:0;white-space:normal}
    [data-check-status]:is([data-check-status="supported"],[data-check-status="refuted"],
        [data-check-status="conflicting"],[data-check-status="not_enough_evidence"]){
        text-decoration:underline var(--check-style,solid) var(--check-color) 2px;
        text-underline-offset:4px}
    [data-check-status="supported"]{--check-color:#0060A0}
    [data-check-status="refuted"]{--check-color:#BA1A1A}
    [data-check-status="conflicting"]{--check-color:#FE7C69}
    [data-check-status="not_enough_evidence"]{--check-color:#777777;--check-style:dotted}
    [data-testid="stExpander"] details{
        border:1px solid #C6C6C6;background:#F9F9F9;border-radius:12px}
    [data-testid="stExpander"] details[open] > summary{border-bottom-color:#C6C6C6}
    [data-testid="stExpander"] [data-testid="stText"]{
        font-family:inherit;white-space:pre-wrap;overflow-wrap:anywhere}
    [data-testid="stMarkdownContainer"] blockquote{
        border-left:3px solid #BA0E06;margin:4px 0;padding:4px 12px}
    [data-testid="stMarkdownContainer"] blockquote,
    [data-testid="stMarkdownContainer"] blockquote :is(p,span){color:#1B1B1B}
    [data-testid="stExpanderDetails"] [data-testid="stVerticalBlock"]{gap:8px}
    [data-testid="stExpander"] [data-testid="stMarkdownContainer"],
    [data-testid="stExpander"] [data-testid="stMarkdownContainer"] p{margin-bottom:0}
    [data-testid="stExpanderDetails"] hr{margin:8px 0}
    hr{border-color:#C6C6C6}
    [data-testid="stAlert"] [role="alert"]{border-radius:12px}
    [data-testid="stAlert"] [role="alert"]:has([data-testid="stAlertContentError"]){
        background:#FFDAD6;color:#93000A}
    [data-testid="stAlert"] [role="alert"]:has(
        :is([data-testid="stAlertContentWarning"],[data-testid="stAlertContentInfo"])){
        background:#E8E8E8;color:#1B1B1B}
    .st-key-examples .stButton button{
        height:auto;min-height:32px;padding:4px 12px;background:transparent;color:#474747;
        border:1px solid #C6C6C6;border-radius:8px;text-align:left;white-space:normal}
    .st-key-examples .stButton button:hover{
        background:transparent;color:#474747;border-color:#777777}
    @keyframes groundmark-spin{to{transform:rotate(360deg)}}
    .groundmark-phase{display:flex;align-items:center;gap:8px;font-size:14px;line-height:20px}
    .groundmark-phase::before{content:"";width:14px;height:14px;border:2px solid #C6C6C6;
        border-top-color:#BA0E06;border-radius:50%;animation:groundmark-spin .8s linear infinite}
    @media (width < 600px){
        [data-testid="stMainBlockContainer"]{padding:24px 16px 32px}
        [data-testid="stForm"] [data-testid="stHorizontalBlock"]{
            flex-direction:column;align-items:stretch}
        [data-testid="stForm"] [data-testid="stColumn"]:is(:first-child,:last-child){
            flex:0 0 auto;width:100%}
    }
    </style>"""


def _escape(value: str) -> str:
    value = re.sub(r"([\\\[\]*_()~:#<>$|\-+=!{}])", r"\\\1", value)
    return value.replace(chr(96), "\\" + chr(96))


def _plural(count: int, word: str) -> str:
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def _domain(url: str) -> str:
    host = urlsplit(url).hostname or ""
    return host.removeprefix("www.")


def _link(label: str, source: Source | None, url: str | None = None) -> str:
    label = _escape(label)
    url = url or (source.url if source else "")
    if not canonical_url(url):
        return label
    destination = quote(url, safe=":/?&=%#;+@,[]~!$'")
    if source is None:
        return f"[{label}]({destination})"
    title = re.sub(r"\s+", " ", source.title).replace("\\", "\\\\").replace('"', '\\"')
    return f'[{label}]({destination} "{title}")'


def _numbers(result: ResearchResult) -> dict[str, int]:
    known = [source.source_id for source in result.sources]
    read = set(result.trace.synthesis_source_ids)
    cited = [match[2] for match in CITATION.finditer(result.summary) if match[2] in known]
    order = [
        *dict.fromkeys(cited),
        *(source_id for source_id in known if source_id in read),
        *known,
    ]
    return {source_id: number for number, source_id in enumerate(dict.fromkeys(order), 1)}


def _plain(text: str, numbers: dict[str, int]) -> str:

    def replace(match: re.Match) -> str:
        if match[1] not in numbers:
            return match[0]
        before = text[: match.start()].rstrip()
        word = "Source" if not before or before[-1] in ".!?" else "source"
        return f"{word} {numbers[match[1]]}"

    return MENTION.sub(replace, text)


def _date(value: str | None) -> str:
    if not value:
        return ""
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        try:
            moment = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return value
    text = f"{moment:%b} {moment.day}, {moment.year}"
    if moment.tzinfo is not None:
        text += f", {moment.astimezone(UTC):%H:%M} UTC"
    return text


def _chip(source_id: str, sources: dict[str, Source], numbers: dict[str, int]) -> str:
    if source_id not in numbers:
        return _escape(source_id)
    return _link(str(numbers[source_id]), sources[source_id])


def _cited(text: str, sources: dict[str, Source], numbers: dict[str, int]) -> str:
    fragments = []
    at = 0
    for run in CITATIONS.finditer(text):
        fragments.append(_escape(_plain(text[at : run.start()], numbers)))
        matches = list(CITATION.finditer(run[0]))
        known = sorted(
            dict.fromkeys(match[2] for match in matches if match[2] in numbers), key=numbers.get
        )
        if known:
            space = "\u00a0" if matches[0][1] else ""
            fragments.append(space + " ".join(_chip(ref, sources, numbers) for ref in known))
        fragments.extend(_escape(match[0]) for match in matches if match[2] not in numbers)
        at = run.end()
    fragments.append(_escape(_plain(text[at:], numbers)))
    return "".join(fragments)


def _phase(slot, text: str) -> None:
    slot.html(f'<div class="groundmark-phase" role="status">{html_escape(text)}</div>')


def _render_notices(result: ResearchResult, numbers: dict[str, int]) -> None:
    trace = result.trace
    kinds = {error.kind for error in trace.errors if not error.retried}
    if not result.sources and trace.stop_reason == "no_sources":
        st.info(NO_SOURCES)
    elif result.insufficient_evidence and result.sources:
        st.info(INSUFFICIENT)
    if result.missing_information:
        bullets = "\n".join(
            f"- {_escape(_plain(item, numbers))}" for item in result.missing_information
        )
        st.markdown(f"**{GAPS}**\n\n{bullets}")
    if trace.stop_reason == "budget":
        st.warning(BUDGET)
    if "truncation" in kinds:
        st.warning(TRUNCATED)
    if kinds - {"budget", "truncation"}:
        st.warning(PROVIDER)


def _render_claim_evidence(
    row: ClaimResult, sources: dict[str, Source], numbers: dict[str, int]
) -> None:
    if row.reason:
        st.caption(_escape(_plain(row.reason, numbers)))
    if not row.pairs:
        st.caption("No source was checked for this claim.")
    pairs = sorted(row.pairs, key=lambda pair: numbers.get(pair.source_id, len(numbers) + 1))
    for number, pair in enumerate(pairs):
        if number:
            st.divider()
        chip = _chip(pair.source_id, sources, numbers)
        if pair.execution_status == "invalid_reference":
            said = {"supports": "supports", "refutes": "refutes"}.get(pair.raw_verdict)
            st.markdown(f"{chip} **Verdict not counted**")
            st.markdown(_escape(_plain(pair.reason, numbers)))
            problem = (
                "named no evidence"
                if pair.reference_integrity == "missing"
                else "pointed to evidence it wasn't shown"
            )
            st.caption(
                (f"The checker said this source {said} the claim but" if said else "The checker")
                + f" {problem}, so the verdict doesn't count."
            )
            continue
        if pair.execution_status != "ok":
            st.markdown(f"{chip} **{NOT_CHECKED}**")
            detail = UNCHECKED.get(pair.execution_status, pair.execution_status)
            if pair.reason:
                detail += f" Detail: {pair.reason}"
            st.caption(_escape(detail))
            continue
        st.markdown(f"{chip} **{VERDICT[pair.verdict]}**")
        if pair.evidence_quote:
            st.markdown(f"> {_escape(pair.evidence_quote)}")
        st.markdown(_escape(_plain(pair.reason, numbers)))
        if not pair.cited:
            st.caption("Not cited for this claim. Checked because its page was read.")


def _render_source(key: str, number: int, source: Source, status: str, page_read: bool) -> None:
    title = f"{_link(str(number), source)} {_escape(source.title)}"
    if domain := _domain(source.url):
        title += f" · {_escape(domain)}"
    with st.expander(title, key=key):
        details = [status, f"retrieved {_date(source.retrieved_at)}"]
        if page_read:
            details.append("page read")
        st.caption(" · ".join(_escape(item) for item in details))
        text = source.content if len(source.content) <= 650 else source.content[:650] + "…"
        st.text(text)
        st.markdown(_link("Open page ↗", None, source.url))


def _sentence_anchor(run_id: str, index: int) -> str:
    return f"check-{run_id}-{index}"


def _sentence_html(sentence: Sentence, anchor: str) -> str:
    text = html_escape(sentence.text)
    if not sentence.claim_ids:
        return f'<span title="{html_escape(OWN_KNOWLEDGE)}">{text}</span>'
    title = html_escape(STATUS[sentence.status][1])
    return (
        f'<a class="groundmark-sentence" href="#{html_escape(anchor)}" '
        f'data-check-status="{sentence.status}" title="{title}">{text}</a>'
    )


def _source_chip_html(source: Source, number: int) -> str:
    if not canonical_url(source.url):
        return str(number)
    return (
        f'<a href="{html_escape(source.url)}" title="{html_escape(source.title)}" '
        f'target="_blank" rel="noopener noreferrer">{number}</a>'
    )


def _render_answer(
    result: ResearchResult, sources: dict[str, Source], numbers: dict[str, int]
) -> None:
    with st.container(key="answer_text"):
        if not result.sentences:
            st.markdown(_cited(result.summary, sources, numbers))
            return
        claims = {row.claim.claim_id: row for row in result.claims}
        supported_only = result.trace.answer_mode == "supported_only"
        index = 0
        for paragraph in sentence_paragraphs(result.sentences):
            fragments = []
            for sentence in paragraph:
                index += 1
                label = _sentence_html(sentence, _sentence_anchor(result.trace.run_id, index))
                chips = [
                    _source_chip_html(sources[source_id], numbers[source_id])
                    for source_id in sentence_sources(
                        sentence, claims, supported_only=supported_only
                    )
                    if source_id in sources
                ]
                fragments.append(" ".join([label, *chips]))
            st.markdown(f"<p>{' '.join(fragments)}</p>", unsafe_allow_html=True)


def _render_claims(
    result: ResearchResult, sources: dict[str, Source], numbers: dict[str, int]
) -> None:
    run_id = result.trace.run_id
    if not result.sentences:
        for index, row in enumerate(result.claims, 1):
            color, label = STATUS[row.status]
            title = f":{color}-badge[{label}] {_escape(row.claim.text)}"
            with st.expander(title, key=f"claim_{run_id}_{index}"):
                _render_claim_evidence(row, sources, numbers)
        return
    claims = {row.claim.claim_id: row for row in result.claims}
    for index, sentence in enumerate(result.sentences, 1):
        if not sentence.claim_ids:
            continue
        anchor = html_escape(_sentence_anchor(run_id, index))
        st.html(f'<span id="{anchor}"></span>')
        color, label = STATUS[sentence.status]
        title = f":{color}-badge[{label}] {_escape(sentence.text)}"
        with st.expander(title, key=f"claim_{run_id}_{index}"):
            for number, claim_id in enumerate(sentence.claim_ids):
                if number:
                    st.divider()
                row = claims.get(claim_id)
                if row is None:
                    st.caption(f":gray-badge[{NOT_CHECKED}] No source was checked for this claim.")
                    continue
                color, label = STATUS[row.status]
                st.markdown(f":{color}-badge[{label}] {_escape(row.claim.text)}")
                _render_claim_evidence(row, sources, numbers)


def _render_result(result: ResearchResult) -> None:
    sources = {source.source_id: source for source in result.sources}
    numbers = _numbers(result)
    trace = result.trace
    st.subheader("Answer", anchor=False, help=ANSWER_HELP[trace.answer_mode])
    if result.summary:
        _render_answer(result, sources, numbers)
    sentences_with_claims = [sentence for sentence in result.sentences if sentence.claim_ids]
    statuses = {sentence.status for sentence in result.sentences}
    stats = [NO_CHECKS]
    if statuses & {"supported", "refuted", "conflicting", "not_enough_evidence"}:
        supported = sum(sentence.status == "supported" for sentence in result.sentences)
        stats = [f"{supported} of {_plural(len(result.sentences), 'sentence')} supported"]
    elif not result.sentences and result.claims:
        supported = sum(row.status == "supported" for row in result.claims)
        stats = []
        stats.append(f"{supported} of {_plural(len(result.claims), 'claim')} supported")
    stats.append(f"{trace.total_latency_ms / 1000:.1f} s")
    answered = bool(result.summary)
    if not answered:
        _render_notices(result, numbers)
    with st.container(key="answer_stats"):
        st.caption(" · ".join(stats))
        legend = [
            f'<span data-check-status="{status}">{html_escape(label)}</span>'
            for status, (_, label) in STATUS.items()
            if status in statuses and status != "not_checked"
        ]
        if statuses & {"own_knowledge", "not_checked"}:
            legend.append(html_escape(NO_UNDERLINE))
        if legend:
            st.caption(" · ".join(legend), unsafe_allow_html=True)
    if answered:
        if not result.sentences:
            statuses = {row.status for row in result.claims}
        contradicted = bool(statuses & {"refuted", "conflicting"})
        if trace.answer_mode == "synthesized" and contradicted:
            st.warning(CONTRADICTED)
        _render_notices(result, numbers)

    if sentences_with_claims or (not result.sentences and result.claims):
        st.subheader("Claims", anchor=False, help=CLAIMS_HELP)
        _render_claims(result, sources, numbers)

    if result.conflicts:
        st.subheader("Conflicts", anchor=False, help=CONFLICTS_HELP[trace.answer_mode])
        with st.container(key="conflicts"):
            for conflict in result.conflicts:
                st.caption(
                    "Found by checking claims against the pages"
                    if conflict.origin == "verification"
                    else "Noted by the model while writing the answer, not checked"
                )
                topic = _plain(conflict.topic, numbers)
                description = _plain(conflict.description, numbers)
                if description.startswith(topic):
                    text = _escape(description)
                else:
                    text = f"**{_escape(topic)}** · {_escape(description)}"
                ordered = sorted(conflict.source_ids, key=lambda ref: numbers.get(ref, 0))
                refs = " ".join(_chip(ref, sources, numbers) for ref in ordered)
                st.markdown(f"{text} {refs}".strip())

    if result.sources:
        shown_ids = set(trace.synthesis_source_ids)
        read_ids = set(trace.extracted_source_ids)
        st.subheader(
            "Sources",
            anchor=False,
            help=(
                "Every search result kept for this run. Only sources shown to the model could "
                "inform the answer, and claims were checked only against pages that were read."
            ),
        )
        shown_status = "Shown to the model"
        other_status = "Retrieved, not shown to the model"
        shown = sum(source.source_id in shown_ids for source in result.sources)
        other = len(result.sources) - shown
        st.caption(f"{shown} shown to the model · {other} retrieved only")
        ordered = sorted(result.sources, key=lambda source: numbers[source.source_id])
        for index, source in enumerate(ordered):
            status = shown_status if source.source_id in shown_ids else other_status
            _render_source(
                f"source_{trace.run_id}_{index}",
                numbers[source.source_id],
                source,
                status,
                source.source_id in read_ids,
            )


def _render_trace(result: ResearchResult | None) -> None:
    if result is None:
        st.write("Ask a question first. This tab shows how its answer was found.")
        return
    trace = result.trace
    numbers = _numbers(result)
    read_ids = set(trace.extracted_source_ids)
    agent_reads = {
        source_id
        for step in trace.trajectory
        if step.action == "extract"
        for source_id in step.result_source_ids
    }
    check_reads = len(read_ids - agent_reads)
    pages = f"{_plural(len(read_ids), 'page')} read"
    if check_reads:
        pages += f", {check_reads} to check claims"
    st.write(
        f"{_plural(len(trace.rounds), 'search')} · {pages} · "
        f"stopped because {STOPS.get(trace.stop_reason, trace.stop_reason)}"
    )

    st.subheader(
        "Steps",
        anchor=False,
        help="Each action the agent chose, in order, with the reason it gave.",
    )
    for number, step in enumerate(trace.trajectory, 1):
        parts = [f"**{number}. {ACTIONS.get(step.action, step.action)}**"]
        if step.action == "search" and step.query:
            parts.append(f'"{_escape(step.query)}"')
        refs = [str(numbers[ref]) for ref in step.source_ids if ref in numbers]
        if step.action == "extract" and refs:
            parts.append(("sources " if len(refs) > 1 else "source ") + ", ".join(refs))
        if step.status in {"executed", "partial"} and step.action != "finish":
            noun = "new source" if step.action == "search" else "page"
            parts.append(_plural(len(step.result_source_ids), noun))
        st.markdown(" · ".join(parts))
        if step.status in NOT_RUN:
            st.caption(NOT_RUN[step.status])
        if step.rationale:
            st.caption(_escape(_plain(step.rationale, numbers)))

    st.subheader("Timing", help="Wall-clock time of each stage in this run.", anchor=False)
    rows = [
        {"Stage": STAGES.get(name, name), "Time": f"{trace.stage_latency_ms[name] / 1000:.2f} s"}
        for name in [*STAGES, *sorted(set(trace.stage_latency_ms) - set(STAGES))]
        if name in trace.stage_latency_ms
    ]
    rows.append({"Stage": "Total", "Time": f"{trace.total_latency_ms / 1000:.2f} s"})
    st.dataframe(rows, hide_index=True, width="content")

    st.subheader(
        "Usage",
        anchor=False,
        help=(
            "Tavily credits and model tokens for this run. The cost is estimated from the "
            "token counts and list prices, not taken from an invoice."
        ),
    )
    tokens = trace.tokens
    st.dataframe(
        [
            {"Item": "Tavily credits", "Value": str(trace.tavily_credits)},
            {"Item": "Input tokens", "Value": f"{tokens.input:,}"},
            {"Item": "Cached input tokens", "Value": f"{tokens.cached_input:,}"},
            {"Item": "Output tokens, including reasoning", "Value": f"{tokens.output:,}"},
            {"Item": "Reasoning tokens", "Value": f"{tokens.reasoning:,}"},
            {"Item": "Estimated model cost", "Value": f"${trace.estimated_usd:.4f}"},
        ],
        hide_index=True,
        width="content",
    )
    st.download_button(
        "Download trace (JSON)",
        trace.model_dump_json(indent=2),
        file_name=f"groundmark-{trace.run_id}.json",
        mime="application/json",
        type="tertiary",
        help=(
            "The full record of this run: run ID, queries, decisions, timings, tokens, errors "
            "and spans. API keys, hidden reasoning and page text are left out."
        ),
    )


def _select_example(question: str) -> None:
    st.session_state.question = question
    st.session_state.submit_example = True
    st.session_state.asked_once = True


def _begin() -> None:
    if (st.session_state.get("question") or "").strip():
        st.session_state.asked_once = True


class _VisitorQuestions:
    def __init__(self, now: Callable[[], datetime] = lambda: datetime.now(UTC)):
        self._now = now
        self._lock = Lock()
        self._day: date | None = None
        self._count = 0

    def admit(self, limit: int, *, internet: bool) -> tuple[bool, date | None]:
        if not internet:
            return True, None
        with self._lock:
            day = self._now().date()
            if day != self._day:
                self._day = day
                self._count = 0
            if self._count >= limit:
                return False, None
            self._count += 1
            return True, day

    def release_rejection(self, day: date | None, failure: str | None) -> None:
        if day is not None and failure in {"busy", "configuration", "invalid_question"}:
            with self._lock:
                if day == self._day:
                    self._count -= 1


@st.cache_resource(show_spinner=False)
def _visitor_questions() -> _VisitorQuestions:
    return _VisitorQuestions()


def _run(client: ResearchClient, question: str) -> None:
    st.session_state.asked_once = True
    st.session_state.pop("result", None)
    st.session_state.pop("failure", None)
    slot = st.empty()
    _phase(slot, PROGRESS["plan"])
    try:
        for event in client.stream(question):
            if isinstance(event, ResearchResult):
                st.session_state.result = event
            elif isinstance(event, RunError):
                st.session_state.failure = event.kind
            elif isinstance(event, Progress) and event.node in PROGRESS:
                follow_up = event.node == "search" and event.round > 1
                _phase(slot, FOLLOW_UP if follow_up else PROGRESS[event.node])
    finally:
        slot.empty()


def _render_research(client: ResearchClient | None) -> None:
    settings = Settings()
    with st.form("ask_form", border=False):
        question_col, submit_col = st.columns([6, 1], vertical_alignment="bottom", gap="small")
        with question_col:
            question = st.text_input(
                "Question",
                placeholder=PLACEHOLDER,
                max_chars=MAX_QUESTION_CHARS,
                key="question",
                label_visibility="collapsed",
            )
        with submit_col:
            submitted = st.form_submit_button(
                "Ask", type="primary", on_click=_begin, width="stretch"
            )

    if not st.session_state.get("asked_once"):
        with st.container(key="examples"):
            st.caption("Try an example:")
            for number, example in enumerate(EXAMPLES):
                st.button(
                    example,
                    key=f"example_{number}",
                    on_click=_select_example,
                    args=(example,),
                )

    submitted = submitted or st.session_state.pop("submit_example", False)
    question = question or ""
    if submitted and not question.strip():
        st.warning(EMPTY)
    elif submitted and len(question) > MAX_QUESTION_CHARS:
        st.session_state.pop("result", None)
        st.session_state.failure = "invalid_question"
    elif submitted:
        questions = _visitor_questions() if settings.public_demo else None
        admitted, day = (
            questions.admit(
                settings.demo_daily_questions, internet="CF-Connecting-IP" in st.context.headers
            )
            if questions is not None
            else (True, None)
        )
        if not admitted:
            st.session_state.pop("result", None)
            st.session_state.failure = "daily_limit"
        else:
            if client is None:
                client = HttpClient(settings.api_url) if settings.api_url else LocalClient()
            _run(client, question.strip())
            if questions is not None:
                questions.release_rejection(day, st.session_state.get("failure"))

    if failure := st.session_state.get("failure"):
        messages = {
            "invalid_question": LENGTH,
            "busy": BUSY,
            "configuration": CONFIGURATION,
            "daily_limit": DAILY_LIMIT.format(limit=settings.demo_daily_questions),
        }
        st.error(messages.get(failure, FAILED))
    if result := st.session_state.get("result"):
        _render_result(result)


def main(client: ResearchClient | None = None) -> None:
    st.set_page_config(
        page_title=TITLE,
        page_icon=FAVICON,
        layout="centered",
        initial_sidebar_state="collapsed",
    )
    st.html(STYLES)
    st.title(TITLE, anchor=False)
    st.caption(SUBTITLE, help=HEADER_HELP)
    ask_tab, details_tab = st.tabs(["Ask", "Search details"])
    with ask_tab:
        _render_research(client)
    with details_tab:
        _render_trace(st.session_state.get("result"))


if __name__ == "__main__":
    main()
