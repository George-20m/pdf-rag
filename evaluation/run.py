"""Score /ask on a fixed question set. Run from the project root: python -m evaluation.run"""

import json
import re
import unicodedata
from pathlib import Path

from fastapi import HTTPException

from app import answering, documents, embeddings, store

QUESTIONS = Path(__file__).with_name("questions.json")


def squash(text: str) -> str:
    """Keep only letters and digits, so line breaks and hyphens don't matter."""
    return re.sub(r"[\W_]", "", unicodedata.normalize("NFKC", text).casefold())


def contains(answer: str, phrase: str) -> bool:
    """Whole-word match, so '8' does not match '2018'."""
    pattern = rf"(?<!\w){re.escape(phrase.casefold())}(?!\w)"
    return re.search(pattern, answer.casefold()) is not None


def gold_pages(name: str, evidence: str) -> set[tuple[str, int]]:
    """Find which pages hold the evidence, instead of typing page numbers by hand."""
    path = documents.DATA_DIR / f"{name}.pdf"
    if not path.exists():
        raise SystemExit(f"Upload '{name}' first")
    pages, _ = documents.extract_pages(path.read_bytes())
    found = {(name, number) for number, text in pages if squash(evidence) in squash(text)}
    if not found:
        raise SystemExit(f"Bad question: '{evidence}' is not on any page of {name}")
    return found


def score(item: dict, gold: set) -> dict:
    question = item["question"]
    try:
        result = answering.answer(question)
    except HTTPException as error:
        result = {"found": None, "answer": f"ERROR {error.status_code}", "sources": []}

    row = {"question": question, "reply": result["answer"]}
    if not item["doc"]:
        row["passed"] = result["found"] is False
        return row

    matches = store.search(embeddings.embed_question(question), limit=answering.TOP_K)
    row["retrieval"] = any((name, page) in gold for name, page, _ in matches)
    # Ignore the "According to ..." prefix, or its page number could count as the answer
    body = result["answer"]
    for source in result["sources"]:
        body = body.replace(f"{source['name']}, page {source['page']}", "")
    row["answer"] = bool(result["found"]) and all(
        any(contains(body, phrase) for phrase in group) for group in item["expect"]
    )
    row["citation"] = any((s["name"], s["page"]) in gold for s in result["sources"])
    row["passed"] = row["answer"] and row["citation"]
    return row


def main() -> None:
    items = json.loads(QUESTIONS.read_text())
    # Check every question before spending time on the model
    golds = [gold_pages(i["doc"], i["evidence"]) if i["doc"] else set() for i in items]

    rows = []
    for number, (item, gold) in enumerate(zip(items, golds), start=1):
        row = score(item, gold)
        rows.append(row)
        print(f"{number:2}. {'PASS' if row['passed'] else 'FAIL'}  {row['question']}")
        if not row["passed"]:
            checks = {k: row[k] for k in ("retrieval", "answer", "citation") if k in row}
            print(f"      {checks}\n      reply: {row['reply']}")

    answerable = [row for row in rows if "retrieval" in row]
    refusals = [row for row in rows if "retrieval" not in row]
    print(f"\nModel: {answering.MODEL}")
    for key in ("retrieval", "answer", "citation"):
        print(f"{key.capitalize():10} {sum(r[key] for r in answerable)}/{len(answerable)}")
    print(f"{'Refusals':10} {sum(r['passed'] for r in refusals)}/{len(refusals)}")
    print(f"{'Overall':10} {sum(r['passed'] for r in rows)}/{len(rows)}")


if __name__ == "__main__":
    main()
