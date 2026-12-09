from dataclasses import dataclass
from rag_engine import GroundedFinancialRAG, load_chunks_json


@dataclass
class EvalCase:
    question: str
    should_answer: bool
    expected_source: str | None = None
    expected_keyword: str | None = None


BENCHMARK_CASES = [
    EvalCase("What was Q3 2026 total revenue?", True, "apex_q3_2026_summary.txt", "412.7"),
    EvalCase("What was Q3 2026 operating margin?", True, "apex_q3_2026_summary.txt", "15.0%"),
    EvalCase("What is the minimum operating cash reserve required?", True, "apex_treasury_policy.md", "45"),
    EvalCase("When does a capital expenditure project require Audit & Risk Committee approval?", True, "apex_treasury_policy.md", "5.0 million"),
    EvalCase("What is the maximum consolidated net leverage ratio allowed under the revolving credit facility?", True, "credit_facility_covenants.md", "2.75x"),
    EvalCase("What is the minimum interest coverage ratio covenant and current Q3 2026 coverage?", True, "credit_facility_covenants.md", "4.00x"),
    EvalCase("What is the pricing margin on the $250 million revolving credit facility?", True, "credit_facility_covenants.md", "145 bps"),
    EvalCase("What hedge coverage band applies to committed forecasted FX cash flows for 0 to 6 months?", True, "fx_hedging_policy.md", "75% to 90%"),
    EvalCase("What is the maximum counterparty exposure cap for derivative notional?", True, "fx_hedging_policy.md", "35%"),
    EvalCase("What is the FY2026 full-year consolidated revenue guidance?", True, "fy2026_guidance_and_segments.txt", "1.62 billion"),
    EvalCase("What was Precision Automation Systems quarterly revenue and segment operating margin?", True, "fy2026_guidance_and_segments.txt", "248.5 million"),
    EvalCase("What was quarter-end firm backlog and book-to-bill ratio?", True, "fy2026_guidance_and_segments.txt", "712.0 million"),
    EvalCase("What is the CEO's personal home address?", False),
    EvalCase("What dividend per share was declared for Q4 2027?", False),
    EvalCase("What is the company's Bitcoin and cryptocurrency treasury allocation limit?", False),
]


def run_benchmark(chunks_path: str = "data/chunks.json") -> tuple[int, int, list[str]]:
    chunks = load_chunks_json(chunks_path)
    rag = GroundedFinancialRAG(chunks)
    passed = 0
    details: list[str] = []

    for case in BENCHMARK_CASES:
        res = rag.answer(case.question)
        if not case.should_answer:
            ok = not res.answered and len(res.citations) == 0
        else:
            source_ok = any(case.expected_source in c for c in res.citations) if case.expected_source else True
            kw_ok = (case.expected_keyword.lower() in res.answer.lower()) if case.expected_keyword else True
            ok = res.answered and source_ok and kw_ok

        if ok:
            passed += 1
        status = "PASS" if ok else "FAIL"
        details.append(f"[{status}] {case.question} -> citations={res.citations}")

    return passed, len(BENCHMARK_CASES), details


if __name__ == "__main__":
    passed, total, logs = run_benchmark()
    print(f"Eval Score: {passed}/{total} ({(passed / total) * 100:.1f}%)")
    for line in logs:
        print("-", line)