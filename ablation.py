"""Task 5: Ablation study on public_test (one component changed per variant)."""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from bs4 import BeautifulSoup, NavigableString
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

import hw4

DATA_FOLDER = Path("public_test")


def whitespace_tokens(text: str) -> list[str]:
    return text.lower().split()


def naive_chunks(file_name: str, html: str, use_table_to_text: bool) -> list[Document]:
    soup = BeautifulSoup(html, "html.parser")
    meta = hw4._extract_doc_metadata(file_name, soup)
    for tag in soup(["style", "script", "nav"]):
        tag.decompose()
    if use_table_to_text:
        for tbl in soup.find_all("table"):
            t_txt = hw4.table_to_text(str(tbl))
            tbl.replace_with(NavigableString(f"\n{t_txt}\n"))
    text = soup.get_text("\n", strip=True)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=hw4.MAX_CHUNK_CHARS,
        chunk_overlap=150,
    )
    return [
        Document(page_content=piece[:hw4.MAX_CHUNK_CHARS], metadata=dict(meta))
        for piece in splitter.split_text(text)
        if piece.strip()
    ]


def eval_variant(
    name: str,
    corpus: dict[str, str],
    questions: dict[str, str],
    ground_truth: dict[str, dict],
    docs_meta: dict[str, dict],
    tables: list[dict] | None,
    use_table_score: bool,
    chunk_fn: Callable[[str, str], list[Document]],
    use_parse: bool,
    filter_meta: bool,
    use_smart_tok: bool,
    split_comparison: bool,
    use_llm_rerank: bool,
) -> dict[str, Any]:
    # Task 1.1
    t11 = 0.0
    if use_table_score and tables:
        t11 = sum(hw4.table_score(hw4.table_to_text(t["html"]), t) for t in tables) / len(tables)

    # Task 1.2
    chunks_by_file = {f: chunk_fn(f, html) for f, html in corpus.items()}
    t12 = sum(
        not hw4.document_problems(chunks_by_file[f], None, m, f)
        for f, m in docs_meta.items()
    ) / len(docs_meta)

    all_chunks = [c for f in sorted(chunks_by_file) for c in chunks_by_file[f]]

    # Build index
    tok_fn = (lambda t, exp=False: hw4._tokenize(t, expand_synonyms=exp)) if use_smart_tok else (lambda t, exp=False: whitespace_tokens(t))
    tokenized = [tok_fn(c.page_content, False) for c in all_chunks]
    bm25 = BM25Okapi(tokenized)
    by_company: dict[str, list[int]] = {}
    for idx, c in enumerate(all_chunks):
        ck = hw4.company_key(c.metadata.get("company", ""))
        if ck:
            by_company.setdefault(ck, []).append(idx)

    index_obj = {"chunks": all_chunks, "bm25": bm25, "by_company": by_company}

    # Parse & retrieve
    parse_scores = []
    retrieved: dict[str, list[Document]] = {}
    for qid, q in questions.items():
        gold = ground_truth[qid]
        if use_parse:
            parsed = hw4.parse_query(q)
            parse_scores.append(hw4.parse_score(parsed, gold))
        else:
            parsed = {"companies": [], "fiscal_year": None, "doc_type": "annual_report"}
            parse_scores.append(0.0)

        if not filter_meta:
            q_toks = tok_fn(q, True)
            scores = bm25.get_scores(q_toks)
            top_idx = sorted(range(len(all_chunks)), key=lambda i: scores[i], reverse=True)[:hw4.MAX_RETRIEVED]
            retrieved[qid] = [all_chunks[i] for i in top_idx]
            continue

        companies = parsed.get("companies") or []
        fiscal_year = parsed.get("fiscal_year")
        doc_type = parsed.get("doc_type") or "annual_report"
        if not companies:
            retrieved[qid] = []
            continue

        company_pools: list[tuple[str, list[int]]] = []
        abstain = False
        for comp in companies:
            ck = hw4.company_key(comp)
            if ck not in by_company:
                abstain = True
                break
            pool = [i for i in by_company[ck] if all_chunks[i].metadata.get("doc_type") == doc_type]
            if doc_type == "annual_report" and fiscal_year is not None:
                pool = [i for i in pool if all_chunks[i].metadata.get("fiscal_year") in (fiscal_year, fiscal_year + 1)]
            elif doc_type in ("earnings_call", "research_report") and fiscal_year is not None:
                max_yr = max((all_chunks[i].metadata.get("fiscal_year") or 0 for i in pool), default=0)
                min_yr = min((all_chunks[i].metadata.get("fiscal_year") or 9999 for i in pool), default=9999)
                if fiscal_year < min_yr - 1 or fiscal_year > max_yr + 2:
                    abstain = True
                    break
            if not pool:
                abstain = True
                break
            company_pools.append((comp, pool))

        if abstain:
            retrieved[qid] = []
            continue

        cleaned_q = hw4._strip_company_from_query(q, companies) if use_smart_tok else q

        def rank_pool(pool_ids: list[int], k: int) -> list[Document]:
            if use_smart_tok:
                return hw4._rank_candidates(index_obj, pool_ids, cleaned_q, fiscal_year, doc_type, k)
            q_toks = whitespace_tokens(cleaned_q)
            sc = bm25.get_batch_scores(q_toks, pool_ids)
            order = sorted(zip(sc, pool_ids), key=lambda x: x[0], reverse=True)[:k]
            return [all_chunks[i] for _, i in order]

        if not split_comparison or len(company_pools) == 1:
            combined_pool = [i for _, pool in company_pools for i in pool]
            k = 8 if use_llm_rerank else hw4.MAX_RETRIEVED
            cands = rank_pool(combined_pool, k)
        else:
            per_k = 4 if use_llm_rerank else 3
            per_docs = [rank_pool(pool, per_k) for _, pool in company_pools]
            cands = []
            seen = set()
            for r in range(per_k):
                for docs in per_docs:
                    if r < len(docs) and docs[r].page_content not in seen:
                        cands.append(docs[r])
                        seen.add(docs[r].page_content)
            if not use_llm_rerank:
                cands = cands[:hw4.MAX_RETRIEVED]

        if use_llm_rerank:
            retrieved[qid] = hw4._llm_rerank_and_verify(q, cands, companies)
        else:
            retrieved[qid] = cands[:hw4.MAX_RETRIEVED]

    # Generate answers
    with ThreadPoolExecutor(max_workers=8) as pool:
        answers = dict(zip(questions, pool.map(lambda qid: hw4.generate(questions[qid], retrieved[qid]), questions)))

    answerable = [qid for qid, g in ground_truth.items() if g["evidence"]]
    unanswerable = [qid for qid, g in ground_truth.items() if not g["evidence"]]

    parse_mean = sum(parse_scores) / len(questions)
    non_empty = sum(bool(retrieved[qid]) for qid in answerable) / len(answerable)
    recall = sum(hw4.retrieval_hit(retrieved[qid], ground_truth[qid]) for qid in answerable) / len(answerable)
    kept = non_empty
    rejected = sum(not retrieved[qid] for qid in unanswerable) / len(unanswerable)
    acc = sum(hw4.answer_correct(answers[qid], ground_truth[qid]) for qid in questions) / len(questions)

    pts = (
        hw4.POINTS["1.1"] * t11
        + hw4.POINTS["1.2"] * t12
        + hw4.POINTS["2.1"] * non_empty
        + hw4.POINTS["2.2"] * parse_mean
        + hw4.POINTS["2.3"] * hw4.clip((recall - hw4.RECALL_ZERO) / (hw4.RECALL_FULL - hw4.RECALL_ZERO))
        + hw4.POINTS["3"] * hw4.clip(kept + rejected - 1)
        + hw4.POINTS["4"] * acc
    )

    misses = [
        qid for qid in questions
        if not hw4.answer_correct(answers[qid], ground_truth[qid])
        or (qid in answerable and not hw4.retrieval_hit(retrieved[qid], ground_truth[qid]))
    ]
    return {
        "name": name,
        "t11": t11,
        "t12": t12,
        "parse": parse_mean,
        "recall": recall,
        "kept": kept,
        "rejected": rejected,
        "acc": acc,
        "pts": pts,
        "misses": misses,
    }


def main() -> None:
    corpus = hw4.load_corpus(DATA_FOLDER / "corpus")
    questions = hw4.load_json(DATA_FOLDER / "questions.json")
    ground_truth = hw4.load_json(DATA_FOLDER / "ground_truth.json")
    docs_meta = hw4.load_json(DATA_FOLDER / "docs.json")
    tables = hw4.load_json(DATA_FOLDER / "tables.json")

    configs = [
        ("B0: Naive RAG", dict(use_table_score=False, chunk_fn=lambda f, h: naive_chunks(f, h, False), use_parse=False, filter_meta=False, use_smart_tok=False, split_comparison=False, use_llm_rerank=False)),
        ("V1: + table_to_text", dict(use_table_score=True, chunk_fn=lambda f, h: naive_chunks(f, h, True), use_parse=False, filter_meta=False, use_smart_tok=False, split_comparison=False, use_llm_rerank=False)),
        ("V2: + Section chunking", dict(use_table_score=True, chunk_fn=hw4.chunk_document, use_parse=False, filter_meta=False, use_smart_tok=False, split_comparison=False, use_llm_rerank=False)),
        ("V3: + parse_query & filter", dict(use_table_score=True, chunk_fn=hw4.chunk_document, use_parse=True, filter_meta=True, use_smart_tok=False, split_comparison=False, use_llm_rerank=False)),
        ("V4: + Smart tokenizer", dict(use_table_score=True, chunk_fn=hw4.chunk_document, use_parse=True, filter_meta=True, use_smart_tok=True, split_comparison=False, use_llm_rerank=False)),
        ("V5: + Per-company compare", dict(use_table_score=True, chunk_fn=hw4.chunk_document, use_parse=True, filter_meta=True, use_smart_tok=True, split_comparison=True, use_llm_rerank=False)),
        ("V6: + LLM rerank & gate", dict(use_table_score=True, chunk_fn=hw4.chunk_document, use_parse=True, filter_meta=True, use_smart_tok=True, split_comparison=True, use_llm_rerank=True)),
    ]

    results = []
    for name, kwargs in configs:
        res = eval_variant(name, corpus, questions, ground_truth, docs_meta, tables, **kwargs)
        results.append(res)
        print(f"{name:<28} | T1.1={res['t11']:.1%} T1.2={res['t12']:.1%} Parse={res['parse']:.1%} Recall={res['recall']:.1%} Kept={res['kept']:.1%} Rej={res['rejected']:.1%} Acc={res['acc']:.1%} | Pts={res['pts']:.2f}/75 | misses({len(res['misses'])})={res['misses'][:8]}")

    print("\nMarkdown Table:")
    print("| Variant | T1.1 | T1.2 | Parse | Recall@5 | Kept | Rejected | Accuracy | Total (/75) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in results:
        print(f"| {r['name']} | {r['t11']:.1%} | {r['t12']:.1%} | {r['parse']:.1%} | {r['recall']:.1%} | {r['kept']:.1%} | {r['rejected']:.1%} | {r['acc']:.1%} | {r['pts']:.2f} |")


if __name__ == "__main__":
    main()