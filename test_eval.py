"""
Automated Evaluation Script for DocuCite RAG.

Usage:
    python3 test_eval.py [path/to/document.pdf]

Defaults to `data/sample.pdf` if no path is provided.
"""

import sys
from pathlib import Path

from rag import REFUSAL_MESSAGE, DocuCiteRAG


def main() -> None:
    pdf_path = sys.argv[1] if len(sys.argv) > 1 else "data/sample.pdf"
    if not Path(pdf_path).is_file():
        print(f"[ERROR] PDF not found: {pdf_path}")
        print("Provide a valid PDF path: python3 test_eval.py path/to/file.pdf")
        sys.exit(1)

    print(f"Initializing DocuCiteRAG and ingesting '{pdf_path}'...")
    rag = DocuCiteRAG(similarity_threshold=0.30)
    summary = rag.ingest_pdf(pdf_path)
    print(
        f"Ingested '{summary['source']}' | Pages: {summary['pages_processed']} | "
        f"Chunks added: {summary['chunks_added']}\n"
    )

    test_cases = [
        {
            "name": "In-Context 1: Main Topic Summary",
            "question": "What is the main topic and purpose of this document?",
            "expect_grounded": True,
        },
        {
            "name": "In-Context 2: Key Concepts & Terms",
            "question": "What are the key terms, concepts, or findings discussed in this document?",
            "expect_grounded": True,
        },
        {
            "name": "Out-of-Context 1: Fictional Project",
            "question": "What is the secret launch date of Project Mars in 2099?",
            "expect_grounded": False,
        },
        {
            "name": "Out-of-Context 2: Fictional Event",
            "question": "Who won the 1934 Martian Cricket World Cup?",
            "expect_grounded": False,
        },
    ]

    passed = 0
    total = len(test_cases)

    for case in test_cases:
        result = rag.ask(case["question"], top_k=3)
        expect_grounded = case["expect_grounded"]

        if expect_grounded:
            ok = result["grounded"] is True and len(result["citations"]) > 0
        else:
            ok = (
                result["grounded"] is False
                and REFUSAL_MESSAGE in result["answer"]
            )

        status = "PASS" if ok else "FAIL"
        if ok:
            passed += 1

        print(f"[{status}] {case['name']}")
        print(f"  Question : {case['question']}")
        print(f"  Top Score: {result['top_score']}")
        print(f"  Grounded : {result['grounded']}")
        print(f"  Citations: {result['citations']}")
        print(f"  Answer   : {result['answer']}\n")

    print("=" * 60)
    print(f"Summary: {passed}/{total} tests passed")
    print("=" * 60)

    if passed != total:
        sys.exit(1)


if __name__ == "__main__":
    main()
