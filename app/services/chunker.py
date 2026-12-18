"""Sentence-aware chunking with overlap that remembers which page each chunk came from."""

import re
from dataclasses import dataclass
from typing import Iterable, List, Tuple

from app.services.document_parser import Section

# Split after ., ! or ? followed by whitespace + capital/digit/bracket, or on blank lines / bullet starts.
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])|\n{2,}|\n(?=\s*(?:[-•*]|\d+[.)]|[a-z][.)])\s)")


@dataclass
class Chunk:
    id: int
    text: str
    page: int


def _sentences(sections: Iterable[Section]) -> List[Tuple[str, int]]:
    out: List[Tuple[str, int]] = []
    for section in sections:
        for sentence in _SENTENCE_SPLIT.split(section.text):
            sentence = " ".join(sentence.split())
            if sentence:
                out.append((sentence, section.page))
    return out


def _split_long(sentence: str, size: int) -> List[str]:
    words = sentence.split()
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)]


def chunk_sections(sections: List[Section], size: int = 220, overlap: int = 40) -> List[Chunk]:
    """
    Pack whole sentences into chunks of about `size` words. Each new chunk starts with the
    last ~`overlap` words of the previous one so a clause cut at a boundary is still found.
    Chunks may span pages; a chunk's page is where it starts.
    """
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")

    units: List[Tuple[str, int]] = []
    for sentence, page in _sentences(sections):
        if len(sentence.split()) > size:
            units.extend((piece, page) for piece in _split_long(sentence, size))
        else:
            units.append((sentence, page))

    chunks: List[Chunk] = []
    current: List[Tuple[str, int]] = []
    count = 0
    for sentence, page in units:
        n = len(sentence.split())
        if current and count + n > size:
            chunks.append(Chunk(len(chunks), " ".join(s for s, _ in current), current[0][1]))
            # Carry trailing sentences forward as overlap.
            carried: List[Tuple[str, int]] = []
            carried_words = 0
            for s, p in reversed(current):
                w = len(s.split())
                if carried_words + w > overlap:
                    break
                carried.insert(0, (s, p))
                carried_words += w
            current, count = carried, carried_words
        current.append((sentence, page))
        count += n
    if current:
        text = " ".join(s for s, _ in current)
        if not chunks or text != chunks[-1].text:
            chunks.append(Chunk(len(chunks), text, current[0][1]))
    return chunks


def chunk_text(text: str, size: int = 220, overlap: int = 40) -> List[str]:
    """Backwards-compatible helper: chunk a plain string, return just the texts."""
    return [c.text for c in chunk_sections([Section(page=1, text=text)], size, overlap)]
