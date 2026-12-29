from app import answering
from evaluation.run import contains, gold_pages, score, squash
from tests.test_documents import make_pdf, upload


def test_squash_ignores_line_breaks_and_hyphens():
    assert squash("English- to-\nGerman") == squash("English-to-German")


def test_numbers_match_as_whole_words_only():
    assert contains("It uses 8 heads.", "8")
    assert not contains("Published in 2018.", "8")


def test_gold_page_is_found_from_evidence(client):
    upload(client, "report", make_pdf("Intro", "Sales were 10"))
    assert gold_pages("report", "sales were") == {("report", 2)}


def test_page_number_in_prefix_does_not_count_as_answer(client, monkeypatch):
    upload(client, "report", make_pdf("", "Sales were 10"))
    monkeypatch.setattr(
        answering,
        "_chat",
        lambda messages: '{"found": true, "answer": "Unknown.", "sources": [1]}',
    )
    item = {"doc": "report", "question": "Sales?", "expect": [["2"]]}
    row = score(item, {("report", 2)})

    assert row["citation"] and not row["answer"] and not row["passed"]
