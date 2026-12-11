import re


def test_escape_blocks_markdown_structure():
    from groundmark.models import Sentence
    from groundmark.ui import _escape, _sentence_html

    assert _escape("Title\n===\n- item\n+ more!") == "Title\n\\=\\=\\=\n\\- item\n\\+ more\\!"
    sentence = Sentence(
        text='<em title="example">A & B</em>',
        starts_paragraph=True,
        claim_ids=[],
        status="own_knowledge",
    )
    assert _sentence_html(sentence, "unused") == (
        '<span title="From the model&#x27;s own knowledge, not checked">'
        "&lt;em title=&quot;example&quot;&gt;A &amp; B&lt;/em&gt;</span>"
    )
    linked = sentence.model_copy(update={"status": "supported", "claim_ids": ["C1"]})
    assert 'href="#check-&quot;x"' in _sentence_html(linked, 'check-"x')


def test_sources_are_numbered_in_answer_order(outcome):
    from groundmark.ui import _numbers, _plain

    first = outcome.sources[0]
    outcome.sources = [
        first.model_copy(update={"source_id": "S1"}),
        first.model_copy(update={"source_id": "S2"}),
        first.model_copy(update={"source_id": "S3"}),
        first.model_copy(update={"source_id": "S4"}),
    ]
    outcome.summary = "First. [S3]\n\nSecond. [S2] [S3]"
    outcome.trace.synthesis_source_ids = ["S4", "S3", "S2"]
    numbers = _numbers(outcome)
    assert numbers == {"S3": 1, "S2": 2, "S4": 3, "S1": 4}
    assert _plain("S4 and [S1] differ; S9 and SS2 are unknown. S3 too.", numbers) == (
        "Source 3 and source 4 differ; S9 and SS2 are unknown. Source 1 too."
    )


def test_adjacent_citations_are_sorted_and_deduplicated(outcome):
    from groundmark.ui import _cited, _numbers

    first = outcome.sources[0]
    outcome.sources = [first.model_copy(update={"source_id": f"S{n}"}) for n in (1, 2, 3)]
    outcome.summary = "First. [S1] [S2]\n\nSecond. [S3][S1] [S2] [S1] [S9]"
    outcome.trace.synthesis_source_ids = ["S1", "S2", "S3"]
    numbers = _numbers(outcome)
    sources = {source.source_id: source for source in outcome.sources}
    text = _cited(outcome.summary, sources, numbers)
    second = text.split("\n\n")[1]
    assert [int(n) for n in re.findall(r"\[([0-9]+)\]\(", second)] == [1, 2, 3]
    assert second.startswith("Second. [1](")
    assert second.endswith("\\[S9\\]")
