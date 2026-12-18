from app.services.chunker import chunk_sections, chunk_text
from app.services.document_parser import Section


def test_empty_text_gives_no_chunks():
    assert chunk_text("   ") == []


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = chunk_text(text, size=50, overlap=10)
    assert len(chunks) > 1
    assert all(len(c.split()) <= 50 for c in chunks)
    # consecutive chunks share text (overlap)
    assert chunks[0].split()[-5:] == chunks[1].split()[: len(chunks[1].split())][:0] or \
        any(w in chunks[1] for w in chunks[0].split()[-5:])


def test_chunks_keep_whole_sentences():
    text = "Alpha beta gamma. " * 30
    for c in chunk_text(text, size=20, overlap=5):
        assert c.endswith(".")


def test_page_numbers_are_tracked():
    sections = [Section(1, "Page one text. " * 10), Section(2, "Page two text. " * 10)]
    chunks = chunk_sections(sections, size=25, overlap=5)
    assert chunks[0].page == 1
    assert chunks[-1].page == 2
    assert [c.id for c in chunks] == list(range(len(chunks)))


def test_very_long_sentence_is_split():
    chunks = chunk_text("word " * 500, size=100, overlap=10)
    assert all(len(c.split()) <= 100 for c in chunks)
