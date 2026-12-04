"""FTEC5660 Homework 4: the retrieval half of a RAG assistant over company reports.

Fill in the five functions marked ### YOUR CODE HERE. You may add imports, constants and helper
functions above them, but do not change the provided code below them (the models, the generator,
the loaders, the runner and the scoring).

    python3 hw4.py --data-folder public_test
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import threading
import time
import traceback
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_deepseek import ChatDeepSeek

load_dotenv()


# =============================================================================
# Your code: add imports, constants and helper functions here.
# =============================================================================
from bs4 import BeautifulSoup, Tag
from rank_bm25 import BM25Okapi

_PARSE_CACHE: dict[str, dict] = {}

_STOPWORDS = {
    "a", "an", "the", "is", "was", "were", "are", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "what", "which", "who",
    "whom", "whose", "where", "when", "how", "why", "in", "on", "at",
    "to", "for", "of", "by", "with", "from", "as", "into", "about",
    "and", "or", "its", "their", "this", "that", "these", "those",
    "much", "many", "more", "most", "less", "higher", "lower", "than",
    "usd", "million", "millions", "percent", "percentage", "company",
    "companies", "hold", "held", "report", "reported", "generate", "earn",
    "earned", "end", "value", "fy", "year", "set", "give", "does",
}

_SYNONYMS: dict[str, list[str]] = {
    "borrowing": ["borrowings", "debt"],
    "borrowings": ["borrowing", "debt"],
    "employee": ["employees", "function", "people", "headcount"],
    "employees": ["employee", "function", "people", "headcount"],
    "audit": ["auditor", "audited", "independent"],
    "audited": ["auditor", "audit", "independent"],
    "auditor": ["audited", "audit", "independent"],
    "headquarter": ["headquarters"],
    "headquartered": ["headquarters"],
    "headquarters": ["headquartered"],
    "cfo": ["chief", "financial", "officer"],
    "ceo": ["chief", "executive", "officer"],
    "repurchase": ["buyback", "programme"],
    "receivable": ["receivables"],
    "receivables": ["receivable"],
    "inventory": ["inventories"],
    "inventories": ["inventory"],
    "cash": ["equivalents"],
    "guide": ["guidance", "outlook"],
    "forecast": ["estimates", "estimate"],
}


def _stem(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 5 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 5 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 4 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def _tokenize(text: str, expand_synonyms: bool = False) -> list[str]:
    text = unicodedata.normalize("NFKC", text).lower()
    # Join thousands separators inside numbers: 2,710.4 -> 2710.4
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    raw = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text)
    tokens: list[str] = []
    for w in raw:
        if w in _STOPWORDS:
            continue
        tokens.append(w)
        st = _stem(w)
        if st != w:
            tokens.append(st)
        if expand_synonyms and w in _SYNONYMS:
            for syn in _SYNONYMS[w]:
                tokens.append(syn)
                tokens.append(_stem(syn))
    return tokens


_PARSE_PROMPT = """Extract structured query metadata from the financial question below.
Return ONLY valid JSON with keys: "companies", "fiscal_year", "doc_type".

Rules:
1. "companies": list of company names the question asks about, exactly as written in the question.
   - Include a company even if it might not exist in the database.
   - Do NOT include brokerage / equity research firms (e.g. firms issuing a rating, target price, forecast, or results review) or audit firms.
2. "fiscal_year": integer year explicitly mentioned in the question (e.g. "FY2024" -> 2024, "31 December 2025" -> 2025, "FY2026" -> 2026), or null if no year is named.
3. "doc_type":
   - "earnings_call" if the question asks about an earnings call or conference call.
   - "research_report" if the question asks about a broker's rating, target price, forecast, or results review.
   - "annual_report" otherwise.

Examples:
Q: "What 12-month target price does Alpha Securities set for Apex Motors in its FY2025 results review, in USD?"
-> {"companies": ["Apex Motors"], "fiscal_year": 2025, "doc_type": "research_report"}
Q: "Which company held more cash at 31 December 2024: Beta Robotics or Beta Payments?"
-> {"companies": ["Beta Robotics", "Beta Payments"], "fiscal_year": 2024, "doc_type": "annual_report"}
Q: "In which city is Apex Motors headquartered?"
-> {"companies": ["Apex Motors"], "fiscal_year": null, "doc_type": "annual_report"}
Q: "On its Q4 earnings call, what revenue growth did Apex Motors guide for FY2026?"
-> {"companies": ["Apex Motors"], "fiscal_year": 2026, "doc_type": "earnings_call"}

Question: {question}
JSON:"""

_parse_llm = None


def parse_query(question: str) -> dict:
    """Task 2.2: {"companies": [names], "fiscal_year": int or None, "doc_type": one of DOC_TYPES}."""
    if question in _PARSE_CACHE:
        return _PARSE_CACHE[question]

    global _parse_llm
    if _parse_llm is None:
        _parse_llm = make_llm(temperature=0.0, thinking=False, max_tokens=160)

    base_prompt = _PARSE_PROMPT.split("Question:")[0].rstrip()
    prompt = f"{base_prompt}\n\nQuestion: {question}\nJSON:"
    raw = str(_parse_llm.invoke(prompt).content).strip()

    m = re.search(r"\{.*\}", raw, re.S)
    data: dict[str, Any] = {}
    if m:
        try:
            data = json.loads(m.group(0))
        except Exception:
            data = {}

    companies = data.get("companies")
    if isinstance(companies, str):
        companies = [companies]
    elif not isinstance(companies, list):
        companies = []
    companies = [re.sub(r"(?:'s|’s|['’])$", "", str(c).strip()).strip() for c in companies if str(c).strip()]

    # Deterministic check for fiscal_year from question text
    fy = as_year(data.get("fiscal_year"))
    year_matches = re.findall(r"(?<!\d)(20\d{2})(?!\d)", question)
    if year_matches:
        fy = int(year_matches[-1])
    else:
        fy = None

    # Validate doc_type
    doc_type = data.get("doc_type")
    q_low = question.lower()
    if "earnings call" in q_low or "conference call" in q_low:
        doc_type = "earnings_call"
    elif any(k in q_low for k in ("results review", "target price", "investment rating", "rating does", "forecast")):
        doc_type = "research_report"
    elif doc_type not in DOC_TYPES:
        doc_type = "annual_report"

    result = {"companies": companies, "fiscal_year": fy, "doc_type": doc_type}
    _PARSE_CACHE[question] = result
    return result


def build_index(chunks: list[Document]) -> Any:
    """Task 2: index the chunks of the whole corpus (the output of chunk_document), once per run."""
    tokenized_corpus = [_tokenize(c.page_content, expand_synonyms=False) for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus)

    by_company: dict[str, list[int]] = {}
    for idx, c in enumerate(chunks):
        ck = company_key(c.metadata.get("company", ""))
        if ck:
            by_company.setdefault(ck, []).append(idx)

    return {
        "chunks": chunks,
        "bm25": bm25,
        "by_company": by_company,
    }


def _strip_company_from_query(question: str, companies: list[str]) -> str:
    q = question
    for comp in companies:
        q = re.sub(re.escape(comp), " ", q, flags=re.I)
    return q


def _rank_candidates(
    index: dict[str, Any],
    cand_indices: list[int],
    query_text: str,
    fiscal_year: int | None,
    doc_type: str,
    top_k: int,
) -> list[Document]:
    if not cand_indices:
        return []
    chunks: list[Document] = index["chunks"]
    bm25: BM25Okapi = index["bm25"]
    q_tokens = _tokenize(query_text, expand_synonyms=True)
    if not q_tokens:
        q_tokens = _tokenize(query_text, expand_synonyms=False)

    scores = bm25.get_batch_scores(q_tokens, cand_indices)
    scored: list[tuple[float, int]] = []
    for idx, score in zip(cand_indices, scores):
        c = chunks[idx]
        s = float(score)
        # Mildly boost exact fiscal_year document when searching annual reports
        if doc_type == "annual_report" and fiscal_year is not None:
            if c.metadata.get("fiscal_year") == fiscal_year:
                s += 0.5
        scored.append((s, idx))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [chunks[idx] for _, idx in scored[:top_k]]


_RERANK_PROMPT = """You are a strict retrieval reranker and answerability checker for financial QA.
Given a question and numbered candidate passages, select up to 5 passage numbers (most relevant first) that ACTUALLY contain the exact information needed to answer the question for the specified company(ies), metric, and fiscal year.

Rules:
1. Only keep passages that state the specific requested number, name, or fact.
2. Do NOT keep passages that only discuss a topic qualitatively (e.g., general risk factors without the asked figure) or give a different metric, wrong company, or wrong year.
3. For a comparison between two companies, evidence for BOTH companies must be present; if either company's requested metric is missing, return {"keep": []}.
4. If the requested metric or fact is NOT disclosed in any of the candidate passages, return {"keep": []}.
5. Return ONLY valid JSON in this exact format: {"keep": [1, 3]} or {"keep": []}."""

_rerank_llm = None


def _llm_rerank_and_verify(
    question: str,
    candidates: list[Document],
    companies: list[str],
) -> list[Document]:
    if not candidates:
        return []
    global _rerank_llm
    if _rerank_llm is None:
        _rerank_llm = make_llm(temperature=0.0, thinking=False, max_tokens=100)

    context = format_context(candidates)
    prompt = f"{_RERANK_PROMPT}\n\nQuestion: {question}\n\nCandidate passages:\n{context}\n\nJSON:"
    raw = str(_rerank_llm.invoke(prompt).content).strip()

    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return candidates[:MAX_RETRIEVED]
    try:
        data = json.loads(m.group(0))
    except Exception:
        return candidates[:MAX_RETRIEVED]

    keep = data.get("keep")
    if not isinstance(keep, list):
        return candidates[:MAX_RETRIEVED]

    selected: list[Document] = []
    seen: set[int] = set()
    for idx in keep:
        if isinstance(idx, int) and 1 <= idx <= len(candidates) and idx not in seen:
            seen.add(idx)
            selected.append(candidates[idx - 1])
            if len(selected) >= MAX_RETRIEVED:
                break

    if not selected:
        return []

    # For comparison queries, make sure both companies are represented if chunks were kept
    if len(companies) >= 2:
        kept_companies = {company_key(c.metadata.get("company", "")) for c in selected}
        expected_companies = {company_key(c) for c in companies}
        if not expected_companies.issubset(kept_companies):
            return []

    return selected


def retrieve(index: Any, question: str) -> list[Document]:
    """Tasks 2 and 3: at most MAX_RETRIEVED of the chunks given to build_index, best first."""
    parsed = parse_query(question)
    companies: list[str] = parsed.get("companies") or []
    fiscal_year: int | None = parsed.get("fiscal_year")
    doc_type: str = parsed.get("doc_type") or "annual_report"

    chunks: list[Document] = index["chunks"]
    by_company: dict[str, list[int]] = index["by_company"]

    if not companies:
        return []

    # Check every requested company exists in corpus (exact match on company_key)
    company_pools: list[tuple[str, list[int]]] = []
    for comp in companies:
        ck = company_key(comp)
        if ck not in by_company:
            return []  # Company not in corpus -> abstain

        pool = [i for i in by_company[ck] if chunks[i].metadata.get("doc_type") == doc_type]

        if doc_type == "annual_report" and fiscal_year is not None:
            pool = [
                i for i in pool
                if chunks[i].metadata.get("fiscal_year") in (fiscal_year, fiscal_year + 1)
            ]
        elif doc_type in ("earnings_call", "research_report") and fiscal_year is not None:
            max_doc_yr = max((chunks[i].metadata.get("fiscal_year") or 0 for i in pool), default=0)
            min_doc_yr = min((chunks[i].metadata.get("fiscal_year") or 9999 for i in pool), default=9999)
            if fiscal_year < min_doc_yr - 1 or fiscal_year > max_doc_yr + 2:
                return []

        if not pool:
            return []  # Year or doc_type not covered -> abstain
        company_pools.append((comp, pool))

    cleaned_q = _strip_company_from_query(question, companies)

    if len(company_pools) == 1:
        _, pool = company_pools[0]
        candidates = _rank_candidates(index, pool, cleaned_q, fiscal_year, doc_type, 8)
    else:
        # Multi-company comparison: top 4 per company -> interleave 8 candidates
        per_company_docs = [
            _rank_candidates(index, pool, cleaned_q, fiscal_year, doc_type, 4)
            for _, pool in company_pools
        ]
        candidates = []
        seen_texts: set[str] = set()
        for rank in range(4):
            for docs in per_company_docs:
                if rank < len(docs) and docs[rank].page_content not in seen_texts:
                    candidates.append(docs[rank])
                    seen_texts.add(docs[rank].page_content)

    return _llm_rerank_and_verify(question, candidates, companies)
def table_to_text(table_html: str) -> str:
    """Task 1.1: turn one HTML <table> into text that keeps every value with its row and its column."""
    soup = BeautifulSoup(table_html, "html.parser")
    table = soup.find("table") or soup

    lines: list[str] = []
    cap = table.find("caption")
    if cap:
        cap_text = " ".join(cap.get_text(" ", strip=True).split())
        if cap_text:
            lines.append(cap_text)

    # Extract column headers from <thead>, or fallback to first <tr> with <th>
    headers: list[str] = []
    thead = table.find("thead")
    header_rows = thead.find_all("tr") if thead else []
    if not header_rows:
        first_tr = table.find("tr")
        if first_tr and first_tr.find("th"):
            header_rows = [first_tr]

    if header_rows:
        last_hr = header_rows[-1]
        headers = [" ".join(c.get_text(" ", strip=True).split())
                   for c in last_hr.find_all(["th", "td"], recursive=False)]

    tbody = table.find("tbody")
    body_rows = tbody.find_all("tr") if tbody else [
        tr for tr in table.find_all("tr") if tr not in header_rows
    ]

    for tr in body_rows:
        cells = tr.find_all(["th", "td"], recursive=False)
        if not cells:
            continue
        texts = [" ".join(c.get_text(" ", strip=True).split()) for c in cells]

        # Section divider row (e.g. <tr class="section"><th colspan="3">Assets</th></tr>)
        is_section = (
            "section" in (tr.get("class") or [])
            or len(cells) == 1
            or any(c.has_attr("colspan") for c in cells)
        )
        if is_section:
            sec_text = " ".join(t for t in texts if t)
            if sec_text:
                lines.append(f"[{sec_text}]"[:MAX_LINE_CHARS])
            continue

        row_label = texts[0]
        values = texts[1:]
        col_headers = headers[1:] if len(headers) > 1 else [f"Col{i}" for i in range(1, len(texts))]

        pairs = [f"{col}: {val}" for col, val in zip(col_headers, values)]
        row_line = f"{row_label} | " + " | ".join(pairs)
        if len(row_line) <= MAX_LINE_CHARS:
            lines.append(row_line)
        else:
            # Fallback if a table has many columns and one row exceeds 400 chars:
            # group columns or put one cell per line so every cell stays <= MAX_LINE_CHARS.
            cur = row_label
            for pair in pairs:
                candidate = f"{cur} | {pair}"
                if len(candidate) <= MAX_LINE_CHARS:
                    cur = candidate
                else:
                    if cur != row_label:
                        lines.append(cur)
                    single = f"{row_label} | {pair}"
                    lines.append(single[:MAX_LINE_CHARS])
                    cur = row_label
            if cur != row_label:
                lines.append(cur)

    return "\n".join(lines)


def _extract_doc_metadata(file_name: str, soup: BeautifulSoup) -> dict[str, Any]:
    title_text = " ".join(soup.title.get_text(" ", strip=True).split()) if soup.title else ""
    h1_text = " ".join(soup.h1.get_text(" ", strip=True).split()) if soup.h1 else ""
    h2_text = " ".join(soup.h2.get_text(" ", strip=True).split()) if soup.h2 else ""
    has_broker = soup.find("div", class_="broker") is not None

    # 1. doc_type
    low_title = title_text.lower()
    low_h2 = h2_text.lower()
    if "earnings call" in low_title or "earnings conference call" in low_h2:
        doc_type = "earnings_call"
    elif "results review" in low_title or "results review" in low_h2 or has_broker:
        doc_type = "research_report"
    else:
        doc_type = "annual_report"

    # 2. company (strip trailing "(TICKER)" or "(EXCHANGE: TICKER)")
    company = re.sub(r"\s*\([^)]*\)\s*$", "", h1_text).strip()
    if not company and title_text:
        if doc_type == "research_report" and "|" in title_text:
            parts = [p.strip() for p in title_text.split("|")]
            if len(parts) >= 2:
                company = re.sub(r"\s*\([^)]*\)\s*$", "", parts[1]).strip()
        elif "|" in title_text:
            company = title_text.split("|")[0].strip()

    # 3. fiscal_year
    fiscal_year: int | None = None
    search_pool = f"{title_text} | {h2_text}"
    if doc_type == "annual_report":
        m = re.search(r"Annual Report\s+(20\d{2})", search_pool, re.I)
        if not m:
            cover = soup.find("div", class_="cover")
            cover_txt = cover.get_text(" ", strip=True) if cover else ""
            m = re.search(r"(?:Annual Report|fiscal year ended[^0-9]*)\s*(20\d{2})", cover_txt, re.I)
    elif doc_type == "earnings_call":
        m = re.search(r"(?:Full Year|FY)\s*(20\d{2})", search_pool, re.I)
    else:  # research_report
        m = re.search(r"\bFY\s*(20\d{2})\b", search_pool, re.I)

    if not m:
        m = re.search(r"\b(20\d{2})\b", search_pool)
    if m:
        fiscal_year = int(m.group(1))

    return {
        "source": file_name,
        "company": company,
        "fiscal_year": fiscal_year,
        "doc_type": doc_type,
    }


def _split_long_text(text: str, max_len: int) -> list[str]:
    """Split a single long block cleanly without losing any words."""
    if len(text) <= max_len:
        return [text]
    parts: list[str] = []
    # Try splitting by lines first, then sentences, then words
    lines = text.splitlines()
    cur = ""
    for line in lines:
        if len(line) > max_len:
            if cur:
                parts.append(cur)
                cur = ""
            sentences = re.split(r"(?<=[.!?])\s+", line)
            s_cur = ""
            for sent in sentences:
                if len(sent) > max_len:
                    if s_cur:
                        parts.append(s_cur)
                        s_cur = ""
                    words = sent.split()
                    w_cur = ""
                    for w in words:
                        cand = f"{w_cur} {w}".strip()
                        if len(cand) <= max_len:
                            w_cur = cand
                        else:
                            if w_cur:
                                parts.append(w_cur)
                            w_cur = w[:max_len]
                    if w_cur:
                        parts.append(w_cur)
                else:
                    cand = f"{s_cur} {sent}".strip()
                    if len(cand) <= max_len:
                        s_cur = cand
                    else:
                        if s_cur:
                            parts.append(s_cur)
                        s_cur = sent
            if s_cur:
                parts.append(s_cur)
        else:
            cand = f"{cur}\n{line}".strip() if cur else line
            if len(cand) <= max_len:
                cur = cand
            else:
                if cur:
                    parts.append(cur)
                cur = line
    if cur:
        parts.append(cur)
    return parts


def _split_table_chunk(table_text: str, section_prefix: str, max_len: int) -> list[str]:
    """Keep a table in one chunk if possible; if > max_len, split at row boundaries and repeat caption."""
    full = f"{section_prefix}\n{table_text}".strip() if section_prefix else table_text
    if len(full) <= max_len:
        return [full]

    lines = table_text.splitlines()
    caption = lines[0] if lines else ""
    body_lines = lines[1:] if len(lines) > 1 else []

    header_prefix = "\n".join(p for p in (section_prefix, caption) if p)
    chunks: list[str] = []
    cur_lines: list[str] = [header_prefix] if header_prefix else []
    cur_len = len(header_prefix)

    for line in body_lines:
        add_len = (1 if cur_lines else 0) + len(line)
        if cur_len + add_len <= max_len:
            cur_lines.append(line)
            cur_len += add_len
        else:
            if len(cur_lines) > (1 if header_prefix else 0):
                chunks.append("\n".join(cur_lines))
                cur_lines = [header_prefix] if header_prefix else []
                cur_len = len(header_prefix)
            # If single line with header still fits
            if cur_len + (1 if cur_lines else 0) + len(line) <= max_len:
                cur_lines.append(line)
                cur_len += (1 if cur_lines else 0) + len(line)
            else:
                # Extreme fallback: split without header_prefix
                chunks.extend(_split_long_text(line, max_len))

    if cur_lines and (not header_prefix or len(cur_lines) > 1 or not chunks):
        chunks.append("\n".join(cur_lines))
    return chunks


def chunk_document(file_name: str, html: str) -> list[Document]:
    """Task 1.2: split one document into chunks of at most MAX_CHUNK_CHARS characters."""
    soup = BeautifulSoup(html, "html.parser")
    meta = _extract_doc_metadata(file_name, soup)

    # Remove navigation and non-content tags
    for tag in soup(["style", "script", "nav"]):
        tag.decompose()

    body = soup.body or soup
    # Collect sequential items: ("heading", level, text) | ("table", text) | ("text", text)
    items: list[tuple[str, str]] = []

    def walk(node: Tag) -> None:
        for child in node.children:
            if not isinstance(child, Tag):
                txt = " ".join(str(child).split())
                if txt:
                    items.append(("text", txt))
                continue
            name = child.name.lower()
            if name in ("h1", "h2", "h3", "h4"):
                txt = " ".join(child.get_text(" ", strip=True).split())
                if txt:
                    items.append((name, txt))
            elif name == "table":
                t_txt = table_to_text(str(child))
                if t_txt:
                    items.append(("table", t_txt))
            elif name in ("ul", "ol"):
                li_texts = []
                for li in child.find_all("li", recursive=False):
                    t = " ".join(li.get_text(" ", strip=True).split())
                    if t:
                        li_texts.append(f"- {t}")
                if li_texts:
                    items.append(("text", "\n".join(li_texts)))
            elif name == "p":
                txt = " ".join(child.get_text(" ", strip=True).split())
                if txt:
                    items.append(("text", txt))
            elif name in ("div", "section", "article", "main", "header", "footer"):
                walk(child)
            else:
                txt = " ".join(child.get_text(" ", strip=True).split())
                if txt:
                    items.append(("text", txt))

    walk(body)

    chunks_text: list[str] = []
    h2_ctx = ""
    h3_ctx = ""
    buf: list[str] = []

    def section_header() -> str:
        parts = [p for p in (h2_ctx, h3_ctx) if p]
        return " | ".join(parts)

    def flush_buf() -> None:
        nonlocal buf
        if not buf:
            return
        sec = section_header()
        body_text = "\n".join(buf)
        full = f"[{sec}]\n{body_text}" if sec and not body_text.startswith(sec) else body_text
        if len(full) <= MAX_CHUNK_CHARS:
            chunks_text.append(full)
        else:
            prefix = f"[{sec}]\n" if sec else ""
            max_body = MAX_CHUNK_CHARS - len(prefix)
            if max_body < 200:
                prefix = ""
                max_body = MAX_CHUNK_CHARS
            for piece in _split_long_text(body_text, max_body):
                chunks_text.append(f"{prefix}{piece}" if prefix else piece)
        buf = []

    for kind, content in items:
        if kind == "h1":
            buf.append(content)
        elif kind == "h2":
            flush_buf()
            h2_ctx = content
            h3_ctx = ""
            buf.append(content)
        elif kind == "h3":
            # Flush if current buffer is already substantial; otherwise keep small subsections grouped
            cur_len = sum(len(x) + 1 for x in buf)
            if cur_len > 600:
                flush_buf()
            h3_ctx = content
            buf.append(content)
        elif kind == "h4":
            buf.append(content)
        elif kind == "table":
            flush_buf()
            sec = section_header()
            prefix = f"[{sec}]" if sec else ""
            chunks_text.extend(_split_table_chunk(content, prefix, MAX_CHUNK_CHARS))
        else:  # "text"
            sec = section_header()
            prefix_len = len(sec) + 3 if sec else 0  # "[sec]\n"
            candidate_len = prefix_len + sum(len(x) + 1 for x in buf) + len(content)
            if buf and candidate_len > MAX_CHUNK_CHARS:
                # Keep 1-block overlap if it's a narrative continuation and fits comfortably
                last_block = buf[-1]
                flush_buf()
                if len(last_block) <= 350 and len(last_block) + len(content) + prefix_len + 2 <= MAX_CHUNK_CHARS:
                    buf.append(last_block)
            buf.append(content)

    flush_buf()

    docs: list[Document] = []
    for txt in chunks_text:
        txt = txt.strip()
        if not txt:
            continue
        # Safety assert-free guard: never exceed MAX_CHUNK_CHARS
        for piece in _split_long_text(txt, MAX_CHUNK_CHARS):
            chunk_meta = dict(meta)
            docs.append(Document(page_content=piece, metadata=chunk_meta))
    return docs



# =============================================================================
# Provided code below. Do not change it.
# =============================================================================

LLM_MODEL = "deepseek-v4-flash"
DOC_TYPES = ("annual_report", "earnings_call", "research_report")

MAX_CHUNK_CHARS = 1500  # characters per chunk
MAX_RETRIEVED = 5       # chunks per question
TIME_LIMIT_SECONDS = 30 * 60

# USD per 1M tokens, only for the cost estimate that the runner prints.
PRICE_LLM_INPUT, PRICE_LLM_OUTPUT = 0.15, 0.60

# Points (Section 2 of the handout).
POINTS = {"1.1": 8, "1.2": 7, "2.1": 5, "2.2": 10, "2.3": 15, "3": 10, "4": 20}
RECALL_ZERO, RECALL_FULL = 0.50, 0.90  # Task 2.3: 0 points at or below RECALL_ZERO, full points from RECALL_FULL
MAX_LINE_CHARS = 400                   # Task 1.1
MIN_PROBES_FOUND = 0.9                 # Task 1.2


class UsageTracker(BaseCallbackHandler):
    """Counts LLM tokens, for the cost estimate. There is no budget."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.llm_calls = self.llm_input_tokens = self.llm_output_tokens = 0

    def on_llm_end(self, response, **kwargs) -> None:
        tokens_in = tokens_out = 0
        for generations in response.generations:
            for generation in generations:
                usage = getattr(getattr(generation, "message", None), "usage_metadata", None) or {}
                tokens_in += usage.get("input_tokens", 0)
                tokens_out += usage.get("output_tokens", 0)
        with self._lock:
            self.llm_calls += 1
            self.llm_input_tokens += tokens_in
            self.llm_output_tokens += tokens_out

    def cost(self) -> float:
        return (self.llm_input_tokens * PRICE_LLM_INPUT + self.llm_output_tokens * PRICE_LLM_OUTPUT) / 1e6

    def summary(self) -> dict:
        return {"llm_calls": self.llm_calls, "llm_input_tokens": self.llm_input_tokens,
                "llm_output_tokens": self.llm_output_tokens, "cost_usd": round(self.cost(), 4)}


USAGE = UsageTracker()            # your calls
GENERATOR_USAGE = UsageTracker()  # the generator's calls


def _chat(usage: UsageTracker, temperature: float, thinking: bool, max_tokens: int | None) -> ChatDeepSeek:
    return ChatDeepSeek(
        model=LLM_MODEL,
        api_key=os.environ["DEEPSEEK_API_KEY"],
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=3,
        # Thinking mode ignores `temperature` and its tokens count as output.
        extra_body={"thinking": {"type": "enabled" if thinking else "disabled"}},
        callbacks=[usage],
    )


def make_llm(temperature: float = 0.0, thinking: bool = False, max_tokens: int | None = None) -> ChatDeepSeek:
    """deepseek-v4-flash. Use it for every LLM call you make (only in parse_query, build_index and retrieve)."""
    return _chat(USAGE, temperature, thinking, max_tokens)


# ----------------------------------------------------------------------------- the generator

GENERATOR_PROMPT = """You answer questions about company reports, using only the context below.

Context:
{context}

Question: {question}

Rules:
- Use only the context. The header of each passage says which document it comes from.
- Check that the passage you use is about the company and the fiscal year that the question asks about.
- If the context does not contain the answer, reply exactly NOT_FOUND.
- For a number, reply with that one number only, in the unit the question asks for, without units, words or other numbers (for example: 1913.4).
- For a name (a person, a company, a city, an audit firm or a rating), reply with the name only.

Answer:"""

_generator: ChatDeepSeek | None = None


def format_context(chunks: list[Document]) -> str:
    """The retrieved chunks as the generator sees them: a header from the metadata, then the text."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk.metadata or {}
        header = " | ".join(f"{key}: {str(meta[key])[:100]}"
                            for key in ("source", "company", "fiscal_year", "doc_type") if meta.get(key) not in (None, ""))
        parts.append(f"[{i}] {header}\n{chunk.page_content}")
    return "\n\n".join(parts)


def generate(question: str, chunks: list[Document]) -> str:
    """The fixed generator: deepseek-v4-flash answers from the retrieved chunks only."""
    global _generator
    if not chunks:
        return "NOT_FOUND"
    if _generator is None:
        _generator = _chat(GENERATOR_USAGE, 0.0, False, 64)
    prompt = GENERATOR_PROMPT.format(context=format_context(chunks), question=question)
    return str(_generator.invoke(prompt).content).strip()


# ----------------------------------------------------------------------------- loaders

def load_corpus(folder: str | Path) -> dict[str, str]:
    """{file name: raw HTML} for every .html file in the folder."""
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(Path(folder).glob("*.html"))}


def load_json(path: str | Path) -> Any:
    """The parsed file, or None if it does not exist (the private set has no answers)."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------- scoring

# One number: optional minus sign, optional thousands separators, optional decimals.
NUMBER_RE = re.compile(r"(?<![\d.,])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
TITLES = {"mr", "mrs", "ms", "dr", "prof", "professor", "sir"}
LEGAL_SUFFIXES = {"inc", "corp", "corporation", "ltd", "limited", "plc", "llc", "co"}


def parse_number(text: str) -> float | None:
    """The single number in the text, or None if there is not exactly one."""
    found = NUMBER_RE.findall(text.replace("\u2212", "-"))
    if len(found) != 1:
        return None
    return float(found[0].replace(",", ""))


def normalize(text: str) -> str:
    """Lower case, no punctuation, no titles, padded with spaces for whole-word matching."""
    text = unicodedata.normalize("NFKC", str(text)).lower().replace("_", " ")
    words = [w for w in re.sub(r"[^a-z0-9]+", " ", text).split() if w not in TITLES]
    return " " + " ".join(words) + " "


def company_key(name: Any) -> str:
    """A company name without case, punctuation or legal suffix: 'Northgate Robotics Inc.' -> 'northgate robotics'."""
    return " ".join(w for w in normalize(name).split() if w not in LEGAL_SUFFIXES)


def squash(text: Any) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text))).strip().casefold()


def as_year(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def answer_correct(answer: str, gold: dict) -> bool:
    answer = str(answer or "")
    said_not_found = " not found " in normalize(answer)
    if gold["type"] == "not_found":
        return said_not_found
    if said_not_found:
        return False
    if gold["type"] == "number":
        value = parse_number(answer)
        if value is None:
            return False
        return abs(value - gold["answer"]) <= max(0.01 * abs(gold["answer"]), 0.05)
    names = [gold["answer"], *gold.get("aliases", [])]
    if not any(normalize(name) in normalize(answer) for name in names):
        return False
    return not any(normalize(other) in normalize(answer) for other in gold.get("reject", []))


def table_score(output: Any, table: dict) -> float:
    """Task 1.1, one table: the share of cells found on a line with their row and column labels and
    without the label of another row, halved if the caption is missing."""
    if not isinstance(output, str) or not table["cells"]:
        return 0.0
    lines = [squash(line) for line in output.splitlines()]
    lines = [line for line in lines if line and len(line) <= MAX_LINE_CHARS]
    labels = {squash(row) for row, _, _ in table["cells"]}

    def kept(row: str, col: str, value: str) -> bool:
        row, col, value = squash(row), squash(col), squash(value)
        others = [o for o in labels if o not in row]  # e.g. "total liabilities" may be in "total liabilities and equity"
        return any(row in line and col in line and value in line and not any(o in line for o in others)
                   for line in lines)

    share = sum(kept(*cell) for cell in table["cells"]) / len(table["cells"])
    return share if squash(table["caption"]) in squash(output) else share / 2


def document_problems(chunks: Any, error: str | None, meta: dict, file_name: str) -> list[str]:
    """Task 1.2, one document: why its chunks fail the checks (an empty list means they pass)."""
    if error:
        return [f"error: {error}"]
    if not isinstance(chunks, list) or not chunks:
        return ["no chunks"]
    if not all(isinstance(c, Document) for c in chunks):
        return ["not a list of Document"]
    problems = []
    longest = max(len(c.page_content) for c in chunks)
    if longest > MAX_CHUNK_CHARS:
        problems.append(f"a chunk has {longest} characters")
    for key, ok in (("source", lambda v: v == file_name),
                    ("company", lambda v: company_key(v) == company_key(meta["company"])),
                    ("fiscal_year", lambda v: as_year(v) == meta["fiscal_year"]),
                    ("doc_type", lambda v: v == meta["doc_type"])):
        wrong = [c.metadata.get(key) for c in chunks if not ok(c.metadata.get(key))]
        if wrong:
            problems.append(f"{key} {wrong[0]!r} (expected {meta.get(key, file_name)!r}) on {len(wrong)} chunk(s)")
    text = squash("\n".join(c.page_content for c in chunks))
    missing = [p for p in meta["probes"] if squash(p) not in text]
    if len(missing) > (1 - MIN_PROBES_FOUND) * len(meta["probes"]):
        problems.append(f"text missing from the chunks: {missing[:3]}")
    return problems


def parse_score(parsed: Any, gold: dict) -> float:
    """Task 2.2, one question: the share of the three fields that are right."""
    if not isinstance(parsed, dict):
        return 0.0
    expected = gold["query"]
    companies = parsed.get("companies")
    if isinstance(companies, str):
        companies = [companies]
    right = 0
    if isinstance(companies, (list, tuple)) and {company_key(c) for c in companies} == {company_key(c) for c in expected["companies"]}:
        right += 1
    if "fiscal_year" in parsed and as_year(parsed["fiscal_year"]) == expected["fiscal_year"] and \
            (parsed["fiscal_year"] is None) == (expected["fiscal_year"] is None):
        right += 1
    if parsed.get("doc_type") == expected["doc_type"]:
        right += 1
    return right / 3


def contains(chunk_text: str, printed: str) -> bool:
    """The fact as printed in the document is in the chunk (a number only as a whole number)."""
    text, printed = squash(chunk_text), squash(printed)
    if re.fullmatch(r"[\d,.%-]+", printed):
        return re.search(rf"(?<![\d.,]){re.escape(printed)}(?![\d]|[.,]\d)", text) is not None
    return printed in text


def retrieval_hit(chunks: list[Document], gold: dict) -> bool:
    """For every fact the question needs, a retrieved chunk of a document that states it contains it."""
    return bool(gold["evidence"]) and all(
        any(c.metadata.get("source") == file and contains(c.page_content, printed)
            for c in chunks for file, printed in group)
        for group in gold["evidence"])


def clip(x: float) -> float:
    return max(0.0, min(1.0, x))


# ----------------------------------------------------------------------------- runner

def main() -> None:
    parser = argparse.ArgumentParser(description="FTEC5660 HW4: retrieval for RAG over company reports")
    parser.add_argument("--data-folder", default="public_test",
                        help="folder with corpus/, questions.json and (optionally) the answer files")
    parser.add_argument("--output", default="results.csv")
    args = parser.parse_args()

    folder = Path(args.data_folder)
    corpus = load_corpus(folder / "corpus")
    questions = load_json(folder / "questions.json")
    ground_truth = load_json(folder / "ground_truth.json")
    docs_meta = load_json(folder / "docs.json")
    tables = load_json(folder / "tables.json")
    print(f"{len(corpus)} documents, {len(questions)} questions")
    start = time.perf_counter()
    points: dict[str, float] = {}

    # Task 1.1: tables (no model calls allowed)
    if tables:
        before = USAGE.llm_calls
        scores = []
        for table in tables:
            try:
                scores.append(table_score(table_to_text(table["html"]), table))
            except Exception as e:
                print(f"table_to_text failed on a table of {table['source']}: {e!r}")
                scores.append(0.0)
        if USAGE.llm_calls != before:
            print("WARNING: table_to_text called the LLM, which is not allowed (Task 1.1 = 0).")
            scores = [0.0]
        points["1.1"] = POINTS["1.1"] * sum(scores) / len(scores)
        print(f"\nTask 1.1 table_to_text: {sum(scores) / len(scores):.1%} of the table cells kept with their labels")

    # Task 1.2: chunks (no model calls allowed)
    before = USAGE.llm_calls
    chunks_by_file: dict[str, list] = {}
    errors: dict[str, str] = {}
    for file_name, html in corpus.items():
        try:
            chunks_by_file[file_name] = list(chunk_document(file_name, html) or [])
        except Exception as e:
            traceback.print_exc()
            chunks_by_file[file_name], errors[file_name] = [], repr(e)
    called_models = USAGE.llm_calls != before
    if called_models:
        print("WARNING: chunk_document called the LLM, which is not allowed (Task 1.2 = 0).")
    if docs_meta:
        problems = {f: document_problems(chunks_by_file.get(f), errors.get(f), m, f) for f, m in docs_meta.items()}
        passed = sum(not p for p in problems.values()) / len(problems)
        points["1.2"] = 0.0 if called_models else POINTS["1.2"] * passed
        print(f"Task 1.2 chunk_document: {passed:.1%} of the documents pass")
        for f, p in [(f, p) for f, p in problems.items() if p][:5]:
            print(f"  {f}: {'; '.join(p)}")

    # the chunks that retrieve() may return
    all_chunks = [c for f in sorted(chunks_by_file) for c in chunks_by_file[f]
                  if isinstance(c, Document) and len(c.page_content) <= MAX_CHUNK_CHARS]
    by_text: dict[str, list[Document]] = {}
    for c in all_chunks:
        by_text.setdefault(c.page_content, []).append(c)
    print(f"{len(all_chunks)} chunks to index")

    # Task 2.2: query parsing
    parsed: dict[str, Any] = {}
    for qid, question in questions.items():
        try:
            parsed[qid] = parse_query(question)
        except Exception as e:
            parsed[qid] = f"error: {e!r}"

    # Tasks 2.1, 2.3 and 3: retrieval
    index = build_index(all_chunks)
    index_seconds = time.perf_counter() - start
    print(f"Index built in {index_seconds:.1f}s | {USAGE.summary()}")
    retrieved: dict[str, list[Document]] = {}
    valid: dict[str, bool] = {}
    for qid, question in questions.items():
        try:
            result = retrieve(index, question)
            ok = isinstance(result, (list, tuple)) and len(result) <= MAX_RETRIEVED
            kept = []
            for chunk in list(result or []) if isinstance(result, (list, tuple)) else []:
                matches = by_text.get(getattr(chunk, "page_content", None), [])
                if not matches:
                    ok = False
                    continue
                source = (getattr(chunk, "metadata", None) or {}).get("source")
                kept.append(next((m for m in matches if m.metadata.get("source") == source), matches[0]))
            retrieved[qid], valid[qid] = kept[:MAX_RETRIEVED], ok
        except Exception:
            traceback.print_exc()
            retrieved[qid], valid[qid] = [], False
    retrieval_seconds = time.perf_counter() - start - index_seconds

    # Task 4: the fixed generator
    def answer(qid: str) -> str:
        try:
            return generate(questions[qid], retrieved[qid])
        except Exception as e:
            print(f"Generator failed on {qid}: {e!r}")
            return ""

    with ThreadPoolExecutor(max_workers=8) as pool:
        answers = dict(zip(questions, pool.map(answer, questions)))
    total_seconds = time.perf_counter() - start

    rows = []
    for qid, question in questions.items():
        sources = sorted({c.metadata.get("source", "") for c in retrieved[qid]})
        row = {"id": qid, "category": "", "question": question, "parsed": json.dumps(parsed[qid], default=str),
               "parse_score": "", "retrieved": ";".join(sources), "valid": valid[qid], "retrieval_hit": "",
               "answer": answers[qid], "correct": "", "expected": ""}
        if ground_truth and qid in ground_truth:
            gold = ground_truth[qid]
            row["category"] = gold["category"]
            row["parse_score"] = round(parse_score(parsed[qid], gold), 3)
            row["retrieval_hit"] = retrieval_hit(retrieved[qid], gold) if gold["evidence"] else ""
            row["correct"] = answer_correct(answers[qid], gold)
            if not row["correct"]:
                row["expected"] = gold["answer"]
        rows.append(row)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.output}")

    if ground_truth:
        graded = [r for r in rows if r["id"] in ground_truth]
        answerable = [r for r in graded if ground_truth[r["id"]]["evidence"]]
        unanswerable = [r for r in graded if not ground_truth[r["id"]]["evidence"]]
        parse_mean = sum(r["parse_score"] for r in graded) / len(graded)
        non_empty = sum(r["valid"] and bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        recall = sum(r["retrieval_hit"] for r in answerable) / max(len(answerable), 1)
        kept = sum(bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        rejected = sum(not r["retrieved"] for r in unanswerable) / max(len(unanswerable), 1)
        accuracy = sum(r["correct"] for r in graded) / len(graded)
        points["2.1"] = POINTS["2.1"] * non_empty
        points["2.2"] = POINTS["2.2"] * parse_mean
        points["2.3"] = POINTS["2.3"] * clip((recall - RECALL_ZERO) / (RECALL_FULL - RECALL_ZERO))
        points["3"] = POINTS["3"] * clip(kept + rejected - 1)
        points["4"] = POINTS["4"] * accuracy
        print(f"Task 2.1 valid, non-empty retrieval on answerable questions: {non_empty:.1%}")
        print(f"Task 2.2 parse_query fields right: {parse_mean:.1%}")
        print(f"Task 2.3 retrieval recall@{MAX_RETRIEVED} on answerable questions: {recall:.1%}")
        print(f"Task 3   answerable questions with chunks: {kept:.1%} | unanswerable questions with []: {rejected:.1%}")
        print(f"Task 4   answer accuracy: {accuracy:.1%}")
        by_category: dict[str, list[tuple]] = {}
        for r in graded:
            by_category.setdefault(r["category"], []).append((r["correct"], r["retrieval_hit"]))
        print("\nBy category       accuracy   recall")
        for category, results in sorted(by_category.items()):
            hits = [h for _, h in results if h != ""]
            recall_text = f"{sum(hits) / len(hits):.1%}" if hits else "-"
            print(f"  {category:<14}{sum(c for c, _ in results) / len(results):>9.1%}{recall_text:>9}")

    if points:
        print("\nEstimated points (the grade uses the private set):")
        for task in POINTS:
            if task in points:
                print(f"  Task {task:<4}{points[task]:6.2f} / {POINTS[task]}")
        print(f"  Total    {sum(points.values()):6.2f} / {sum(POINTS[t] for t in points)}")

    print(f"\nYour usage: {USAGE.summary()}")
    print(f"Generator usage: {GENERATOR_USAGE.summary()}")
    print(f"Time: {total_seconds:.1f}s (index {index_seconds:.1f}s, retrieval {retrieval_seconds:.1f}s)")
    if total_seconds > TIME_LIMIT_SECONDS:
        print(f"WARNING: the run took longer than the {TIME_LIMIT_SECONDS // 60}-minute limit.")


if __name__ == "__main__":
    main()
