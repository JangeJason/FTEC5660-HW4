# FTEC5660 Homework 4

## Homework 4 solution

### Pipeline Architecture

```
HTML Document ──► [table_to_text] ──► [chunk_document] (<=1500 chars + metadata: source, company, fiscal_year, doc_type)
                                              │
                                              ▼
                                      [build_index]: Global BM25Okapi + Company Inverted Index
                                              │
Question ──► [parse_query] (LLM + regex guard: companies, fiscal_year, doc_type)
                  │
                  ▼
     [Metadata Filter & Early Abstention]
       ├── Unknown company / out-of-range year ──────────────────────► [] (NOT_FOUND)
       └── Valid pool(s):
             ├── 1 company  ──► BM25 Top-8 (financial tokenizer, synonyms, company-stripped)
             └── 2 companies ─► Per-company BM25 Top-4 each, interleaved (8 candidates)
                                              │
                                              ▼
                          [_llm_rerank_and_verify] (up to 5 chunks or [] if undisclosed)
                                              │
                                              ▼
                                 [generate] (fixed deepseek-v4-flash)
```

```mermaid
flowchart LR
    D[HTML Documents] --> T[table_to_text]
    T --> C[chunk_document<br/>Section & Table Chunks + Metadata]
    C --> I[build_index<br/>Global BM25Okapi + Company Index]
    Q[Analyst Question] --> P[parse_query<br/>LLM + Regex Guard]
    P --> F{Metadata & Year<br/>Range Check}
    F -- Missing company or year --> A1[Return empty list -> NOT_FOUND]
    F -- Valid --> R[BM25 Candidate Retrieval<br/>Top-8 or Per-Company 4+4]
    R --> V{LLM Reranker &<br/>Answerability Gate}
    V -- Undisclosed / Missing side --> A1
    V -- Evidence found <= 5 chunks --> G[Fixed Generator LLM]
```

Our retrieval pipeline separates structural document normalization from lexical retrieval and semantic verification. During ingestion, `table_to_text` converts every HTML `<table>` into caption-prefixed, row-oriented lines where each cell retains its row label and column header (respecting the 400-character line limit), and `chunk_document` splits documents along `<h2>`/`<h3>`/table boundaries with `[section]` context headers and exact metadata (`source`, `company`, `fiscal_year`, `doc_type`) under 1,500 characters—preventing tables from being torn apart across arbitrary character windows. At query time, `parse_query` uses `deepseek-v4-flash` (with a regex safeguard for `FY20xx` / `20xx` years and deterministic `doc_type` checks) to extract target companies (excluding brokers/auditors), fiscal year, and document type. `build_index` builds a single global `BM25Okapi` index over financially tokenized chunks (preserving decimal numbers, removing stopwords, stemming plurals/tenses, and expanding domain synonyms) alongside a `company_key` inverted map. In `retrieve`, metadata filtering first eliminates wrong-company/wrong-year noise and immediately abstains (`[]`) when a requested company or fiscal year is absent from the corpus; remaining candidates are scored via company-stripped BM25 (retrieved separately per company for comparisons), and `_llm_rerank_and_verify` selects up to 5 evidence chunks from the Top-8 pool—or returns `[]` if the requested metric is undisclosed.

---

### Ablation Study (`public_test`)

Measured via `ablation.py` on the 40 documents and 60 questions of `public_test`, changing **one component per row** from the `B0` baseline to `V6` (which matches `hw4.py` and `results.csv`):

| Variant | T1.1 | T1.2 | Parse | Recall@5 | Kept | Rejected | Accuracy | Total (/75) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0: Naive RAG | 0.0% | 100.0% | 0.0% | 34.8% | 100.0% | 0.0% | 45.0% | 21.00 |
| V1: + table_to_text | 100.0% | 100.0% | 0.0% | 32.6% | 100.0% | 0.0% | 46.7% | 29.33 |
| V2: + Section chunking | 100.0% | 100.0% | 0.0% | 21.7% | 100.0% | 0.0% | 41.7% | 28.33 |
| V3: + parse_query & filter | 100.0% | 100.0% | 100.0% | 67.4% | 100.0% | 71.4% | 78.3% | 59.33 |
| V4: + Smart tokenizer | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 71.4% | 100.0% | 72.14 |
| V5: + Per-company compare | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 71.4% | 100.0% | 72.14 |
| V6: + LLM rerank & gate | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 75.00 |

#### Component-by-Component Analysis

1. **B0 → V1 (`+8.33` pts; T1.1 `0.0% → 100.0%`, Acc `45.0% → 46.7%`)**: Replacing raw `get_text()` with `table_to_text` binds every table value to its row label and column header, earning full Task 1.1 points and making retrieved table chunks far less ambiguous for the generator. Recall@5 dipped slightly (`34.8% → 32.6%`) because repeating column labels (`2025:`, `2024:`) altered chunk lengths and BM25 term frequencies across the unfiltered 40-document corpus.
2. **V1 → V2 (`-1.00` pt; Recall@5 `32.6% → 21.7%`, Acc `46.7% → 41.7%`)**: Isolating tables into dedicated, clean chunks *without* metadata filtering temporarily hurt BM25 recall! In `V1`, fixed-size chunks sometimes merged tables with adjacent narrative text that repeated the company name, whereas in `V2` pure table chunks did not repeat the company name—so global BM25 matched narrative sections of the right company (or tables of wrong companies) instead. This demonstrates that structural chunking requires metadata filtering to unlock its benefit.
3. **V2 → V3 (`+31.00` pts; Parse `100.0%`, Recall@5 `21.7% → 67.4%`, Rejected `0.0% → 71.4%`, Acc `41.7% → 78.3%`)**: Adding `parse_query` and metadata filtering (`company`, `doc_type`, valid `fiscal_year` range `{Y, Y+1}` for annual reports) produced the single largest jump. It eliminated cross-company confusion (e.g., *Brightwater Energy* vs. *Brightwater Software*) and immediately abstained on all 10 out-of-corpus-company and out-of-range-year questions (`71.4%` rejected).
4. **V3 → V4 (`+12.81` pts; Recall@5 `67.4% → 100.0%`, Acc `78.3% → 100.0%`)**: Simple whitespace splitting in `V3` left punctuation attached to tokens (`"2024:"`, `"revenue?"`), failed on singular/plural mismatches (`borrowing` vs. `borrowings`), and allowed company names in the query to bias BM25 toward cover/letter narrative chunks. Switching to `_tokenize` (punctuation stripping, stemming, synonym expansion, and stripping company names from the query) pushed Recall@5 and end-to-end Accuracy to **100.0%**.
5. **V4 → V5 (`0.00` pts on `public_test`; structural safeguard)**: Although `V4` already reached 100% Recall@5 on `public_test` once company names were stripped from the query, a single merged BM25 ranking over two companies' pools can still let one company occupy all 5 slots if it has more matching paragraphs. `V5` retrieves per company separately and interleaves results, guaranteeing both companies appear in the retrieved set for comparison questions.
6. **V5 → V6 (`+2.86` pts; Rejected `71.4% → 100.0%`, Total `75.00 / 75`)**: Rule-based metadata filtering cannot catch questions that ask about a real company and valid year for an *undisclosed metric*. Expanding BM25 candidates to Top-8 (or 4+4) and applying `_llm_rerank_and_verify` successfully rejected the remaining 4 undisclosed-metric questions without dropping a single answerable question (`Kept = 100.0%`).

---

### Error Analysis

* **Naive Table & Whitespace Failures (`B0`–`V3`)**: In `B0`, `table_to_text` was absent, so multi-column tables collapsed into streams of numbers (`q016`, `q020`), causing the generator to confuse `2024` and `2025` columns. In `V3`, `q012` (*"long-term borrowing"* vs. *"Long-term borrowings"*), `q024` (*"FY2023"* in `doc_001.html` where `"2023:"` carried a colon), and `q015` (*"audited"* vs. *"Independent auditor"*) were missed by whitespace tokenization before `_tokenize` resolved morphology and synonyms in `V4`.
* **Comparison & Lookalike Traps (`B0`–`V3`)**: In `B0`–`V2`, lookalike companies like *Northgate Robotics* vs. *Northgate Payments* (`q003`, `q021`) and *Brightwater Software* vs. *Brightwater Energy* (`q017`, `q031`) polluted each other's top-5 results. Similarly, non-existent lookalikes (`q001` *Northgate Robotic Systems*, `q011` *Halcyon Air Cargo*) caused the retriever to return real lookalike reports until `V3` enforced exact `company_key` membership checks.
* **Undisclosed Metrics (`V3`–`V5`)**: Questions `q019` (lobbying expenses), `q025` (carbon offset purchases), `q033` (largest single customer revenue), and `q039` (customer churn rate) matched existing companies and valid `FY2025` reports. Even though the generator properly output `NOT_FOUND` from the chunks in `V4`–`V5`, `retrieve()` returned non-empty chunks (penalizing Task 3). `V6`'s LLM verification gate accurately returned `[]` on all four.
* **Potential Private-Set Risks**: On an unseen corpus, a subtle company name variation or hyphenation not handled by `company_key` could trigger a false abstention, or an unexpected wording in `research_report` vs. `annual_report` could affect `doc_type`. Our Top-8 BM25 + LLM reranking buffer mitigates ranking shifts, and keeping `parse_query` regex overrides minimal preserves LLM flexibility.

---

## Reflection (Task 6)

1. **What kind of person would you want to be in that world?**
   When AI agents can handle nearly all routine execution, speed and output volume stop being differentiating traits. I want to be someone defined by intellectual curiosity, moral clarity, and genuine care for people—someone who uses AI to free up time for deeper thinking, honest relationships, and creative exploration rather than merely accelerating a treadmill of busywork.

2. **Which of your current ambitions would still matter?**
   Ambitions tied purely to prestige, credentials, or being "faster at technical execution" would lose much of their meaning. What would still matter are ambitions centered on building things that genuinely help communities, understanding how complex human and financial systems behave in the real world, and living an intentional life where I keep learning for the joy of understanding.

3. **What would you want to be known for beyond your productivity and professional achievements?**
   I would want to be known as someone trustworthy, calm under uncertainty, and generous with time and empathy—a person whose presence makes friends, teammates, and family feel listened to and supported, and who keeps promises even when no one is keeping score.

4. **What are you willing to struggle for, even when an AI agent could make the struggle unnecessary?**
   I am willing to struggle for things where the struggle *is* the point: mastering hard foundational ideas from first principles so my judgment stays sharp; physical and mental endurance through sport and disciplined habits; creative expression (writing or building something from scratch); and navigating difficult, vulnerable conversations with people I care about.

5. **What skills, qualities, or experiences would still make you valuable?**
   Problem framing (knowing *which* question is worth asking before an agent runs), taste and critical judgment (spotting subtle hallucinations, misaligned incentives, or second-order risks in AI outputs), accountability (standing behind decisions when stakes are real), and lived interpersonal trust built through shared real-world experiences.

6. **If your value is no longer determined primarily by what you can do, how will you define who you are?**
   By *what I choose to care about, commit to, and take responsibility for*. Utility is what tools have; identity comes from values, curiosity, relationships, and the choices we make when convenience tempts us to outsource our agency.

7. **What should you start doing differently tomorrow?**
   First, stop treating AI as a shortcut to skip thinking—use it to challenge my assumptions and force myself to verify from primary sources (just like checking evidence in RAG instead of trusting fluent answers). Second, invest deliberately in human-only areas: deeper face-to-face conversations, reading slowly without summaries, and practicing independent judgment before asking a model for an answer.