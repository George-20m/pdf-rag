import pytest

from app.chunking import Chunk, chunk_pages, split_text

WORDS = " ".join(f"word{i}" for i in range(500))


def test_short_text_is_one_chunk():
    assert split_text("Hello\n  world") == ["Hello world"]


def test_empty_text_gives_no_chunks():
    assert split_text("   ") == []


def test_chunks_respect_size_and_keep_words_whole():
    chunks = split_text(WORDS, size=100, overlap=20)
    assert all(len(chunk) <= 100 for chunk in chunks)
    assert all(word in WORDS.split() for chunk in chunks for word in chunk.split())


def test_no_word_is_lost_and_neighbours_overlap():
    chunks = split_text(WORDS, size=100, overlap=20)
    found = {word for chunk in chunks for word in chunk.split()}
    assert found == set(WORDS.split())
    for first, second in zip(chunks, chunks[1:]):
        assert second.split()[0] in first.split()


def test_text_without_spaces_is_still_split():
    chunks = split_text("x" * 250, size=100, overlap=20)
    assert all(len(chunk) <= 100 for chunk in chunks)
    assert len(chunks) == 3


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        split_text("hello", size=10, overlap=10)


def test_chunks_keep_their_page_number():
    chunks = chunk_pages([(2, "Second page"), (5, "Fifth page")])
    assert chunks == [Chunk(2, "Second page"), Chunk(5, "Fifth page")]
