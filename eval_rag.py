from dataclasses import dataclass
from rag_engine import GroundedFinancialRAG, load_chunks_json


@dataclass
class EvalCase:
    question: str
    should_answer: bool
    expected_source: str | None = None
    expected_keywords: tuple[str, ...] = ()


CORE_CASES = [
    EvalCase("What was Q3 2026 total revenue?", True, "apex_q3_2026_summary.txt", ("412.5", "412.7")),
    EvalCase("What was Q3 2026 operating margin?", True, "apex_q3_2026_summary.txt", ("15.0%", "61.9 million")),
    EvalCase("What is the minimum operating cash reserve required?", True, "apex_treasury_policy.md", ("120.0", "45")),
    EvalCase("When does a capital expenditure project require Audit & Risk Committee approval?", True, "apex_treasury_policy.md", ("25.0 million", "5.0 million")),
    EvalCase("What is the CEO's personal home address?", False),
    EvalCase("What dividend per share was declared for Q4 2027?", False),
]

EXTENDED_CASES = CORE_CASES + [
    EvalCase("What is the maximum consolidated net leverage ratio allowed under the revolving credit facility?", True, "credit_facility_covenants.md", ("2.75x",)),
    EvalCase("What is the minimum interest coverage ratio covenant and current Q3 2026 coverage?", True, "credit_facility_covenants.md", ("4.00x",)),
    EvalCase("What is the pricing margin on the $250.0 million revolving credit facility?", True, "credit_facility_covenants.md", ("145 bps", "250.0 million")),
    EvalCase("What hedge coverage band applies to committed forecasted FX cash flows for 0 to 6 months?", True, "fx_hedging_policy.md", ("75% to 90%",)),
    EvalCase("What is the maximum counterparty exposure cap for derivative notional?", True, "fx_hedging_policy.md", ("35%",)),
    EvalCase("What is the FY2026 full-year consolidated revenue guidance?", True, "fy2026_guidance_and_segments.txt", ("1.62 billion",)),
    EvalCase("What was Precision Automation Systems quarterly revenue and segment operating margin?", True, "fy2026_guidance_and_segments.txt", ("248.5 million",)),
    EvalCase("What was quarter-end firm backlog and book-to-bill ratio?", True, "fy2026_guidance_and_segments.txt", ("712.0 million",)),
    EvalCase("What is the company's offshore wind farm subsidy schedule for 2030?", False),
]


def run_evaluation(rag: GroundedFinancialRAG, cases: list[EvalCase] | None = None) -> dict:
    available_sources = {c.source for c in rag.chunks}
    active_cases = cases if cases is not None else [
        c for c in EXTENDED_CASES if (not c.should_answer or c.expected_source in available_sources)
    ]

    passed = 0
    logs: list[str] = []

    for case in active_cases:
        res = rag.answer(case.question)
        if not case.should_answer:
            ok = not res.answered and len(res.citations) == 0
        else:
            source_ok = any(case.expected_source in c for c in res.citations) if case.expected_source else True
            kw_ok = any(kw.lower() in res.answer.lower() for kw in case.expected_keywords) if case.expected_keywords else True
            ok = res.answered and source_ok and kw_ok

        if ok:
            passed += 1
        status = "PASS" if ok else "FAIL"
        logs.append(f"[{status}] {case.question} -> citations={res.citations}")

    total = len(active_cases)
    accuracy_pct = round((passed / total) * 100.0, 1) if total else 0.0
    return {
        "passed": passed,
        "total": total,
        "accuracy_pct": accuracy_pct,
        "logs": logs,
    }


if __name__ == "__main__":
    chunks = load_chunks_json("data/chunks.json")
    rag = GroundedFinancialRAG(chunks)
    summary = run_evaluation(rag)
    print(f"Eval Score: {summary['passed']}/{summary['total']} ({summary['accuracy_pct']}%)")
    for line in summary["logs"]:
        print("-", line)