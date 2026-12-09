from dataclasses import dataclass
from rag_engine import GroundedFinancialRAG, load_chunks_json


@dataclass
class EvalCase:
    question: str
    should_answer: bool
    expected_source: str | None = None
    expected_fact: str | None = None


DEFAULT_EVAL_CASES = [
    EvalCase(
        question="What was Q3 2026 total revenue?",
        should_answer=True,
        expected_source="apex_q3_2026_summary.txt",
        expected_fact="$412.5 million",
    ),
    EvalCase(
        question="What was Q3 2026 operating margin?",
        should_answer=True,
        expected_source="apex_q3_2026_summary.txt",
        expected_fact="15.0%",
    ),
    EvalCase(
        question="What is the minimum operating cash reserve required?",
        should_answer=True,
        expected_source="apex_treasury_policy.md",
        expected_fact="$120.0 million",
    ),
    EvalCase(
        question="When does a capital expenditure project require Audit & Risk Committee approval?",
        should_answer=True,
        expected_source="apex_treasury_policy.md",
        expected_fact="$25.0 million",
    ),
    EvalCase(
        question="What is the CEO's personal home address?",
        should_answer=False,
    ),
    EvalCase(
        question="What dividend per share was declared for Q4 2027?",
        should_answer=False,
    ),
]


def run_evaluation(
    rag: GroundedFinancialRAG,
    cases: list[EvalCase] = DEFAULT_EVAL_CASES,
) -> dict:
    passed = 0
    details: list[dict] = []

    for case in cases:
        res = rag.answer(case.question)
        if case.should_answer:
            source_ok = any(case.expected_source in c for c in res.citations) if case.expected_source else bool(res.citations)
            fact_ok = (case.expected_fact in res.answer) if case.expected_fact else True
            case_passed = res.answered and source_ok and fact_ok
        else:
            case_passed = (not res.answered) and (len(res.citations) == 0)

        if case_passed:
            passed += 1
        details.append(
            {
                "question": case.question,
                "passed": case_passed,
                "answered": res.answered,
                "citations": res.citations,
            }
        )

    total = len(cases)
    accuracy = round((passed / total) * 100.0, 2) if total else 0.0
    return {"passed": passed, "total": total, "accuracy_pct": accuracy, "details": details}


if __name__ == "__main__":
    chunks = load_chunks_json("data/chunks.json")
    rag = GroundedFinancialRAG(chunks)
    report = run_evaluation(rag)
    print(f"Eval Score: {report['passed']}/{report['total']} ({report['accuracy_pct']}%)")
    for row in report["details"]:
        status = "PASS" if row["passed"] else "FAIL"
        print(f"- [{status}] {row['question']} -> citations={row['citations']}")
