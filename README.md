---
title: Contract Risk Reviewer
emoji: 📑
colorFrom: blue
colorTo: red
sdk: streamlit
sdk_version: "1.36.0"
python_version: "3.11"
app_file: streamlit_app.py
pinned: false
---

# 📑 Contract Risk Reviewer

[![CI](https://github.com/Karthik0809/contract-risk-reviewer/actions/workflows/ci.yml/badge.svg)](https://github.com/Karthik0809/contract-risk-reviewer/actions/workflows/ci.yml)
[![AI models](https://www.versyka.com/api/badge/Karthik0809/contract-risk-reviewer)](https://www.versyka.com/model-retirements#badge)
![Python](https://img.shields.io/badge/python-3.10%20|%203.11%20|%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

An **agentic contract-review assistant**. Upload a contract and get a **risk report in seconds** — every risky or non-standard clause flagged with a **severity**, a plain-English rationale, a suggested redline, and the **exact cited text** it's based on.

The output is a *risk report, not a chatbot answer*. It's aimed at the people who actually review contracts by hand: small businesses and freelancers reviewing client paper, and lean legal/procurement teams.

![Contract Risk Reviewer — risk report with severity, citations, and side-by-side redline](assets/demo.png)

## Research: does the reviewer actually read the clause it flags?

[`eval/research/PAPER.md`](eval/research/PAPER.md) evaluates LLM contract review on the CUAD test split (102 real contracts, expert labels) with a local model (`qwen3:8b`), scoring both contract-level detection and **grounded recall**, which only counts a detection when the passage the model cites overlaps the expert-labeled clause.

| System | Precision | Recall | F1 | Grounded recall |
|---|---|---|---|---|
| Rules (precision-first) | 0.80 | 0.38 | 0.515 | — |
| Single-prompt LLM, first 18K chars | 0.77 | 0.64 | 0.702 | 34.5% |
| Retrieval-targeted LLM (whole contract) | 0.64 | 0.60 | 0.623 | 46.7% |
| Rules ∪ single-prompt LLM | 0.73 | 0.75 | 0.742 | — |
| Rules ∪ retrieval-targeted LLM | 0.65 | 0.74 | 0.689 | — |

* 51.8% of labeled risk clauses lie beyond the 18K-character window a single prompt reads, yet that design still "finds" about half of them, which is consistent with guessing from priors.
* The single-prompt LLM wins on contract-level F1, but retrieval-targeted verification cites the right passage far more often (grounded recall 46.7% vs. 34.5%).
* Retrieval finds the labeled clause in its top 3 about 88% of the time, so the LLM verifier is the bottleneck. Reproduce: `python eval/research_cuad.py --systems rules,llm_trunc,rt_llm,llm_trunc_ev,rt_llm_v2 && python eval/write_paper.py`.

## What it does

1. **Ingest** a PDF/TXT contract.
2. **Extract clauses** — split the contract into logical sections.
3. **Check risks** — a deterministic rule catalog *plus* an optional Gemini pass that catches non-standard clauses the rules miss.
4. **Report** — a typed `RiskReport`: overall risk rollup, executive summary, and per-clause findings with verbatim citations, **page/section anchors** (e.g. *p. 4 · §7*), and a **side-by-side redline** (current clause vs suggested change).

Runs **fully offline** with the rule engine (no API key needed). Add a Gemini key to enable the LLM pass. Reports export to **PDF, Word (DOCX), or JSON**.

## Agent pipeline

```
extract_clauses ──▶ rule_check ──▶ llm_check ──▶ build_report
```

Built with **LangGraph** ([`contract_agent.py`](contract_agent.py)); falls back to an equivalent linear run if LangGraph isn't installed. Every finding is validated against a **Pydantic schema** ([`contract_schema.py`](contract_schema.py)), so the report is always well-formed.

## Design: graceful degradation

A contract reviewer that fails closed is worse than useless — if the LLM is down, the user needs a report, not an error page. So the LLM is an **enhancement layer, never a dependency**. Every failure mode degrades to a complete, citation-backed report:

| Failure | Behavior |
|---|---|
| No API key | Rule engine runs fully offline; report is complete |
| Invalid key | Sidebar says so explicitly; falls back to rules |
| LLM quota / rate limit (429) | Retries on an alternate model (quota is metered per model), then falls back to rules with a plain-English notice |
| LLM returns malformed JSON | Findings are validated **item-by-item** — one bad item is dropped, the rest are kept |
| LLM unreachable or errors | Reason surfaced in the UI; rule report still rendered |
| LangGraph not installed | Agent runs the same nodes in an equivalent linear pipeline |

The corollary is that **the deterministic layer carries the guarantees**: it's the part that's reproducibly evaluated (100% precision, 0% false positives on hard negatives), runs with no network, and never returns an uncited finding. The LLM adds recall on non-standard wording — the [CUAD results](#real-world-recall--cuad-510-real-contracts) quantify exactly how much headroom that is.

The UI always states which engine produced the report (`rule` vs `llm+rule`), so a degraded run is never silently passed off as a full one.

## Detected risk categories

Auto-renewal · Unlimited liability · Indemnification · Unilateral termination · IP assignment · Non-compete · Payment terms · Governing law / venue · Confidentiality · Warranty disclaimer

See [`risk_rules.py`](risk_rules.py) for the full catalog and patterns.

## Quickstart

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Upload a contract, or tick **"Use built-in sample contract"** for an instant demo. Optionally paste a Google Gemini API key in the sidebar to enable the LLM pass.

Or run it in Docker:

```bash
docker build -t contract-risk-reviewer . && docker run -p 7860:7860 contract-risk-reviewer
```

## Evaluation

The reviewer is evaluated two ways: a **curated set** for precision (with hard negatives) and the **real-world CUAD corpus** for an honest recall number.

### Real-world recall — CUAD (510 real contracts)

Scoring only your own hand-written clauses is circular. So the reviewer is also evaluated against **[CUAD](https://www.atticusprojectai.org/cuad)** — 510 real commercial contracts with expert clause annotations (The Atticus Project, CC BY 4.0). Six of our categories map faithfully onto CUAD's; we measure recall on those:

```bash
python eval/run_cuad_eval.py --split full   # downloads ~18 MB, runs offline after that
```

Rule-engine results after the August 2026 rule rewrite ([`eval/cuad_results.json`](eval/cuad_results.json); the first version scored 26.9%):

| Category | Recall | Gold clauses | CUAD match |
|---|---|---|---|
| Non-compete | 60% | 119 | good |
| IP assignment | 58% | 124 | excellent |
| Auto-renewal | 49% | 176 | good |
| Unilateral termination | 43% | 183 | excellent |
| Governing law / venue | 24% | 437 | partial (we only flag *exclusive* venue) |
| Unlimited liability | 10% | 111 | excellent |
| **Overall** | **36.7%** | **1,150** | — |

**This is the honest headline, not a flaw to hide.** The deterministic rules are precision-first, so on real, diversely-worded paper they form a **high-precision / low-recall baseline**. Rewriting the patterns around real contract wording raised recall from 27% to 37% at unchanged precision; the rest is the gap the optional **LLM pass exists to close** (see the research study above). (Indemnification, payment terms, confidentiality, and warranty disclaimer have no faithful CUAD category, so they're reported but not scored.)

### Precision — curated set with hard negatives

A labeled set ([`eval/labeled_contracts.json`](eval/labeled_contracts.json)) of **53 clauses**: varied-phrasing positives, **hard negatives** (clauses that look risky lexically but are standard — e.g. *capped* liability, *mutual for-cause* termination, *time-bound* confidentiality, *Net 30* — and must **not** be flagged), and clean boilerplate. A reproducible harness measures detection rate:

```bash
python eval/run_eval.py          # rule engine only (offline, reproducible)
python eval/run_eval.py --llm    # also run the Gemini pass (needs GOOGLE_API_KEY)
```

Current rule-engine results on the labeled set:

| Metric | Value |
|---|---|
| Detection rate (recall) | **100%** |
| Precision | **100%** |
| F1 | **1.00** |
| Clean-clause false-positive rate | **0%** |
| Hard-negative false-positive rate (n=16) | **0%** |

The eval reports **per-category recall** and gates CI (`--min-recall`, `--min-precision`) so a rule change that regresses detection or starts firing on hard negatives fails the build. The hard negatives are what keep the rules honest — they're why precision is a real number, not just an artifact of easy positives.

## Tests

```bash
python -m pytest test_contract_reviewer.py -q
```

## Project layout

| File | Role |
|---|---|
| `contract_schema.py` | Pydantic models: `Severity`, `RiskFinding`, `Clause`, `RiskReport` |
| `risk_rules.py` | Deterministic risk catalog (offline baseline + LLM taxonomy) |
| `contract_agent.py` | LangGraph agent: extract → rule check → LLM check → report (+ page anchors) |
| `streamlit_app.py` | Upload → analyze → color-coded report with redline + PDF/DOCX/JSON export |
| `report_export.py` | Renders a `RiskReport` to a branded PDF or Word document |
| `eval/run_eval.py` | Curated-set harness (precision, hard negatives, CI gate) |
| `eval/run_cuad_eval.py` | Real-world recall harness against the CUAD corpus (510 contracts) |
| `.github/workflows/ci.yml` | Runs tests + eval gate on Python 3.10–3.12 |
| `document_processor.py`, `rag_engine.py`, `llm_interface.py` | Ingestion / hybrid retrieval / Gemini core |

## Ask-anything retrieval (bonus)

The bundled hybrid retrieval stack (FAISS + BM25 + TF-IDF + reranking) can also answer free-form questions about a contract (*"what's the notice period?"*) via the optional Gradio interface. This needs the **full** dependency set (torch, transformers, faiss, gradio, …), kept separate so the reviewer app stays lightweight:

```bash
pip install -r requirements-full.txt
python run.py
```

> The deployed Streamlit app installs only `requirements.txt` — a slim set (streamlit, pydantic, langgraph, pypdf, reportlab, python-docx, google-generativeai) so it builds fast and reliably on Streamlit Cloud / HF Spaces.

## License

See [LICENSE](LICENSE).
