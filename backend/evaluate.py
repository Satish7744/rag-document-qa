"""
Evaluation harness for the RAG Document Q&A system.

Measures two things that matter for a RAG system, separately:
  1. Retrieval quality  -- did we fetch the chunk that actually contains the answer?
  2. Citation grounding -- did the model's answer actually cite a source that
     backs up its claim, rather than citing something irrelevant or nothing at all?

Usage:
    1. Upload your test document(s) through the running API first.
    2. Fill in eval_dataset.json with question/answer pairs and which page
       the answer should come from.
    3. Run:  python evaluate.py

Outputs precision/recall-style numbers you can quote on a resume, e.g.:
  "Retrieval hit-rate: 90% (top-4) across a 20-question labeled eval set"
"""

import json
import sys
import requests

API_BASE = "http://localhost:8000"


def load_dataset(path: str) -> list:
    with open(path, "r") as f:
        return json.load(f)


def run_query(question: str, top_k: int = 4, document_id: str | None = None) -> dict:
    payload = {"question": question, "top_k": top_k}
    if document_id:
        payload["document_id"] = document_id
    res = requests.post(f"{API_BASE}/query", json=payload, timeout=60)
    res.raise_for_status()
    return res.json()


def retrieval_hit(sources: list, expected_page: int, expected_filename: str | None) -> bool:
    """Did any retrieved chunk come from the expected page (and file, if given)?"""
    for s in sources:
        page_match = s["page"] == expected_page
        file_match = (expected_filename is None) or (s["filename"] == expected_filename)
        if page_match and file_match:
            return True
    return False


def citation_present(answer: str) -> bool:
    """Did the model cite at least one source at all?"""
    return "[Source" in answer


def keyword_grounded(answer: str, expected_keywords: list) -> bool:
    """Loose check: does the answer actually mention the expected keywords,
    as a proxy for 'did it answer correctly' without needing a judge LLM."""
    answer_lower = answer.lower()
    return all(kw.lower() in answer_lower for kw in expected_keywords)


def run_eval(dataset_path: str = "eval_dataset.json", top_k: int = 4):
    dataset = load_dataset(dataset_path)
    results = []

    for item in dataset:
        question = item["question"]
        expected_page = item["expected_page"]
        expected_filename = item.get("expected_filename")
        expected_keywords = item.get("expected_keywords", [])

        try:
            response = run_query(question, top_k=top_k, document_id=item.get("document_id"))
        except Exception as e:
            results.append({"question": question, "error": str(e)})
            continue

        answer = response.get("answer", "")
        sources = response.get("sources", [])

        results.append({
            "question": question,
            "retrieval_hit": retrieval_hit(sources, expected_page, expected_filename),
            "cited_something": citation_present(answer),
            "keyword_grounded": keyword_grounded(answer, expected_keywords) if expected_keywords else None,
            "answer_preview": answer[:150],
        })

    # --- Aggregate metrics ---
    total = len(results)
    valid = [r for r in results if "error" not in r]
    errored = total - len(valid)

    retrieval_hits = sum(1 for r in valid if r["retrieval_hit"])
    citation_hits = sum(1 for r in valid if r["cited_something"])
    keyword_checks = [r for r in valid if r["keyword_grounded"] is not None]
    keyword_hits = sum(1 for r in keyword_checks if r["keyword_grounded"])

    print(f"\n{'='*60}")
    print(f"EVALUATION RESULTS  ({total} questions, {errored} errored)")
    print(f"{'='*60}")
    if valid:
        print(f"Retrieval hit-rate (top-{top_k}):  {retrieval_hits}/{len(valid)}  ({100*retrieval_hits/len(valid):.0f}%)")
        print(f"Citation presence:            {citation_hits}/{len(valid)}  ({100*citation_hits/len(valid):.0f}%)")
        if keyword_checks:
            print(f"Keyword-grounded answers:      {keyword_hits}/{len(keyword_checks)}  ({100*keyword_hits/len(keyword_checks):.0f}%)")
    print(f"{'='*60}\n")

    print("Per-question detail:")
    for r in results:
        if "error" in r:
            print(f"  [ERROR] {r['question']}: {r['error']}")
            continue
        mark = "✓" if r["retrieval_hit"] else "✗"
        print(f"  [{mark}] {r['question']}")
        print(f"       → {r['answer_preview']}...")

    # Save full results for later reference
    with open("eval_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nFull results saved to eval_results.json")

    return results


if __name__ == "__main__":
    dataset_path = sys.argv[1] if len(sys.argv) > 1 else "eval_dataset.json"
    run_eval(dataset_path)
