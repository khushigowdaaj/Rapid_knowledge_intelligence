import hashlib
import io
import json
import os
import re
import sqlite3
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import List

import networkx as nx
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastembed import TextEmbedding
from google import genai
from google.genai import types
from pydantic import BaseModel
from pypdf import PdfReader
from rapidfuzz import fuzz
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


DB_PATH = "research.db"
MODELS = ["gemini-2.5-flash-lite", "gemini-2.5-flash", "gemini-3.1-flash-lite"]

EXTRACT_PROMPT = """Extract structured facts from the research paper text (marked with [Page N]).
RULES:
1. Use ONLY facts explicitly written in the text. Return null if absent.
2. Every quote in "evidence" MUST be copied word-for-word from the text (or null).
3. Set "evidence_pages" to the integer page number from the nearest [Page N] tag.
4. Return ONLY valid JSON:
{
  "tldr": "one clear 15-word takeaway",
  "domain": "broad topic",
  "problem": "one sentence problem",
  "objective": "one sentence objective",
  "method": "one sentence method",
  "dataset": "datasets used or null",
  "result": "one sentence key finding with numbers if present",
  "limitation": "one sentence limitation or null",
  "future_scope": "one sentence future work or null",
  "key_concepts": ["concept 1", "concept 2", "concept 3"],
  "paper_type": "method | survey | benchmark | analysis",
  "builds_on": ["earlier method or paper"],
  "challenges": ["critiqued method or claim"],
  "evidence": {
    "problem": "exact verbatim sentence",
    "method": "exact verbatim sentence",
    "result": "exact verbatim sentence",
    "limitation": "exact verbatim sentence or null"
  },
  "evidence_pages": {
    "problem": 1,
    "method": 1,
    "result": 1,
    "limitation": 1
  }
}"""

app = FastAPI(title="Rapid Knowledge Intelligence — Backend API")
embedder = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
_GEMINI_CLIENT = None


def now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def get_api_key() -> str:
    key = None
    if os.path.exists(".env"):
        with open(".env", "r", encoding="utf-8-sig") as f:
            for line in f:
                if line.strip().startswith("GEMINI_API_KEY="):
                    key = line.strip().split("=", 1)[1].strip().strip('"').strip("'")
                    break
    return key or os.environ.get("GEMINI_API_KEY", "")


def get_gemini_client():
    global _GEMINI_CLIENT
    if _GEMINI_CLIENT is None:
        api_key = get_api_key()
        if not api_key:
            raise HTTPException(status_code=500, detail="GEMINI_API_KEY missing in .env")
        _GEMINI_CLIENT = genai.Client(api_key=api_key)
    return _GEMINI_CLIENT


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9\s]", " ", (s or "").lower()).strip()


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower()).strip()


def verify_quote(quote: str, full_text: str) -> bool:
    if not quote or not isinstance(quote, str):
        return False
    q = norm_ws(quote)
    t = norm_ws(re.sub(r"\[Page \d+\]", " ", full_text))
    if len(q) < 12:
        return False
    return (q in t) or (fuzz.partial_ratio(q, t) >= 88)


def call_gemini_json(system_prompt: str, user_prompt: str) -> dict:
    client = get_gemini_client()
    last_err = ""
    for attempt in range(4):
        model_name = MODELS[attempt % len(MODELS)]
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    response_mime_type="application/json",
                    temperature=0.0,
                ),
            )
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", resp.text.strip(), flags=re.IGNORECASE).strip()
            return json.loads(raw)
        except Exception as e:
            last_err = f"{model_name}: {e}"
            time.sleep(0.5 * (attempt + 1))
    raise HTTPException(status_code=502, detail=f"Gemini generation failed: {last_err}")


def init_and_migrate_db():
    conn = get_db()
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS research_projects (
            id TEXT PRIMARY KEY,
            research_name TEXT NOT NULL,
            description TEXT DEFAULT '',
            research_objective TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            status TEXT DEFAULT 'Ready'
        )
    """)

    tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    legacy_papers = []
    if "papers" in tables:
        p_cols = {r[1] for r in cur.execute("PRAGMA table_info(papers)").fetchall()}
        if "research_id" not in p_cols:
            legacy_papers = [dict(r) for r in cur.execute("SELECT * FROM papers").fetchall()]
            cur.execute("ALTER TABLE papers RENAME TO papers_legacy_backup")

    cur.execute("""
        CREATE TABLE IF NOT EXISTS papers (
            id TEXT NOT NULL,
            research_id TEXT NOT NULL,
            filename TEXT DEFAULT '',
            title TEXT NOT NULL,
            year INTEGER DEFAULT 2024,
            authors_json TEXT DEFAULT '[]',
            url TEXT DEFAULT '',
            extracted_text TEXT DEFAULT '',
            card_json TEXT NOT NULL,
            embedding_json TEXT NOT NULL,
            cluster_id INTEGER DEFAULT 0,
            cluster_name TEXT DEFAULT 'General Topic',
            authority_score REAL DEFAULT 0.0,
            centrality_score REAL DEFAULT 0.0,
            recency_score REAL DEFAULT 0.5,
            pca_x REAL DEFAULT 0.0,
            pca_y REAL DEFAULT 0.0,
            must_read_rank INTEGER DEFAULT 1,
            page_count INTEGER DEFAULT 1,
            processing_status TEXT DEFAULT 'Analysed',
            batch_tag TEXT DEFAULT 'Initial Upload',
            file_hash TEXT NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (research_id, id),
            FOREIGN KEY (research_id) REFERENCES research_projects(id) ON DELETE CASCADE
        )
    """)
    cur.execute("CREATE INDEX IF NOT EXISTS idx_papers_research ON papers(research_id)")
    cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_papers_research_hash ON papers(research_id, file_hash)")

    cur.execute("""
        CREATE TABLE IF NOT EXISTS graph_edges (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            research_id TEXT NOT NULL,
            source_paper_id TEXT NOT NULL,
            target_paper_id TEXT NOT NULL,
            relationship_type TEXT NOT NULL,
            weight REAL NOT NULL,
            evidence TEXT DEFAULT '',
            FOREIGN KEY (research_id) REFERENCES research_projects(id) ON DELETE CASCADE
        )
    """)
    cur.execute("CREATE INDEX IF NOT EXISTS idx_edges_research ON graph_edges(research_id)")

    cur.execute("""
        CREATE TABLE IF NOT EXISTS research_queries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            research_id TEXT NOT NULL,
            question TEXT NOT NULL,
            answer_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (research_id) REFERENCES research_projects(id) ON DELETE CASCADE
        )
    """)
    cur.execute("CREATE INDEX IF NOT EXISTS idx_queries_research ON research_queries(research_id)")

    cur.execute("""
        CREATE TABLE IF NOT EXISTS quiz_sessions (
            id TEXT PRIMARY KEY,
            research_id TEXT NOT NULL,
            source_paper_ids_json TEXT NOT NULL,
            source_paper_count INTEGER NOT NULL,
            questions_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (research_id) REFERENCES research_projects(id) ON DELETE CASCADE
        )
    """)
    cur.execute("CREATE INDEX IF NOT EXISTS idx_quiz_research ON quiz_sessions(research_id)")

    cur.execute("""
        CREATE TABLE IF NOT EXISTS evaluation_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            research_id TEXT NOT NULL,
            condition TEXT NOT NULL,
            participant_id TEXT,
            pre_score REAL,
            post_score REAL,
            time_seconds REAL,
            nasa_tlx REAL,
            notes TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            FOREIGN KEY (research_id) REFERENCES research_projects(id) ON DELETE CASCADE
        )
    """)
    cur.execute("CREATE INDEX IF NOT EXISTS idx_eval_research ON evaluation_records(research_id)")

    if legacy_papers:
        default_rid = "imported_legacy_workspace"
        ts = now_iso()
        cur.execute("""
            INSERT OR IGNORE INTO research_projects (id, research_name, description, research_objective, created_at, updated_at, status)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            default_rid,
            "Imported Research Collection",
            "Migrated automatically from your previous local database.",
            "Explore prior indexed papers and verify project isolation.",
            ts,
            ts,
            "Ready",
        ))
        for lp in legacy_papers:
            f_hash = lp.get("file_hash") or hashlib.sha256(lp["id"].encode()).hexdigest()[:16]
            cur.execute("""
                INSERT OR IGNORE INTO papers (
                    id, research_id, filename, title, year, authors_json, url, extracted_text,
                    card_json, embedding_json, page_count, processing_status, batch_tag, file_hash, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                lp["id"],
                default_rid,
                f"{lp['id']}.pdf",
                lp["title"],
                lp.get("year") or 2024,
                lp.get("authors_json") or "[]",
                lp.get("url") or "",
                lp.get("full_text") or "",
                lp["card_json"],
                lp["embedding_json"],
                lp.get("page_count") or 1,
                "Analysed",
                "Previously Analysed",
                f_hash,
                ts,
            ))
        conn.commit()
        conn.close()
        recompute_project_analytics(default_rid)
        return

    conn.commit()
    conn.close()


def recompute_project_analytics(research_id: str):
    conn = get_db()
    cur = conn.cursor()
    rows = cur.execute("SELECT * FROM papers WHERE research_id = ? AND processing_status = 'Analysed'", (research_id,)).fetchall()
    if not rows:
        cur.execute("DELETE FROM graph_edges WHERE research_id = ?", (research_id,))
        cur.execute("UPDATE research_projects SET updated_at = ?, status = 'Awaiting Papers' WHERE id = ?", (now_iso(), research_id))
        conn.commit()
        conn.close()
        return

    papers, embs = [], []
    for r in rows:
        papers.append({
            "id": r["id"],
            "title": r["title"],
            "year": r["year"] or 2024,
            "card": json.loads(r["card_json"]),
        })
        embs.append(json.loads(r["embedding_json"]))

    emb_mat = np.array(embs, dtype=np.float32)
    n = len(papers)
    k = min(4, n)

    labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(emb_mat) if n >= 4 else [i % k for i in range(n)]
    coords = PCA(n_components=2, random_state=42).fit_transform(emb_mat) if n >= 2 else np.zeros((n, 2))

    cluster_names = {}
    for cid in range(k):
        counts = {}
        for idx, lbl in enumerate(labels):
            if lbl == cid:
                for kc in papers[idx]["card"].get("key_concepts", []):
                    kc_clean = kc.strip()
                    if kc_clean:
                        counts[kc_clean] = counts.get(kc_clean, 0) + 1
        top_terms = sorted(counts.items(), key=lambda x: -x[1])[:2]
        cluster_names[cid] = " & ".join(t[0] for t in top_terms) if top_terms else f"Topic Group {cid + 1}"

    G = nx.DiGraph()
    for p in papers:
        G.add_node(p["id"])

    sim_matrix = emb_mat @ emb_mat.T
    cur.execute("DELETE FROM graph_edges WHERE research_id = ?", (research_id,))

    for i, p_src in enumerate(papers):
        src_id, src_year = p_src["id"], p_src["year"]
        builds_on = [norm(b) for b in p_src["card"].get("builds_on", []) if b]
        challenges = [norm(ch) for ch in p_src["card"].get("challenges", []) if ch]
        src_lim = norm(p_src["card"].get("limitation", ""))

        for j, p_tgt in enumerate(papers):
            if i == j:
                continue
            tgt_id, tgt_year = p_tgt["id"], p_tgt["year"]
            tgt_title = norm(p_tgt["title"])
            tgt_concepts = [norm(c) for c in p_tgt["card"].get("key_concepts", [])]
            sim = float(sim_matrix[i, j])

            is_builds = any(len(b) >= 4 and (b in tgt_title or any(b in tc for tc in tgt_concepts)) for b in builds_on)
            is_contradicts = any(len(ch) >= 4 and (ch in tgt_title or any(ch in tc for tc in tgt_concepts)) for ch in challenges)

            if not is_contradicts and src_year > tgt_year and sim > 0.68:
                if any(w in src_lim for w in ["fail", "hallucinat", "unsafe", "vulnerab", "brittle", "cost", "overhead", "limit"]):
                    if any(tc in tgt_title for tc in tgt_concepts if len(tc) >= 5):
                        is_contradicts = True

            if is_contradicts:
                ev_txt = f"{p_src['title']} ({src_year}) reports findings/limitations challenging {p_tgt['title']} ({tgt_year}): {p_src['card'].get('limitation', '')}"
                G.add_edge(src_id, tgt_id, weight=1.0)
                cur.execute("INSERT INTO graph_edges (research_id, source_paper_id, target_paper_id, relationship_type, weight, evidence) VALUES (?, ?, ?, ?, ?, ?)",
                            (research_id, src_id, tgt_id, "contradicts", 1.0, ev_txt))
            elif is_builds:
                ev_txt = f"{p_src['title']} ({src_year}) extends methods or concepts from {p_tgt['title']} ({tgt_year})."
                G.add_edge(src_id, tgt_id, weight=1.0)
                cur.execute("INSERT INTO graph_edges (research_id, source_paper_id, target_paper_id, relationship_type, weight, evidence) VALUES (?, ?, ?, ?, ?, ?)",
                            (research_id, tgt_id, src_id, "builds_on", 1.0, ev_txt))
            elif sim > 0.72 and src_year >= tgt_year:
                ev_txt = f"{p_tgt['title']} ({tgt_year}) and {p_src['title']} ({src_year}) study related themes."
                G.add_edge(src_id, tgt_id, weight=round(sim, 3))
                cur.execute("INSERT INTO graph_edges (research_id, source_paper_id, target_paper_id, relationship_type, weight, evidence) VALUES (?, ?, ?, ?, ?, ?)",
                            (research_id, tgt_id, src_id, "semantic", round(sim, 3), ev_txt))

    pr = nx.pagerank(G, alpha=0.85, weight="weight") if len(G.edges) > 0 else {p["id"]: 1.0 / n for p in papers}
    years = [p["year"] for p in papers]
    min_y, max_y = min(years), max(years)

    scores = {}
    for idx, p in enumerate(papers):
        pid = p["id"]
        other_sims = np.delete(sim_matrix[idx], idx)
        top3_cent = float(np.sort(other_sims)[-min(3, len(other_sims)):].mean()) if len(other_sims) > 0 else 0.5
        recency = float((p["year"] - min_y) / max(max_y - min_y, 1))
        bonus = 0.015 if p["card"].get("paper_type") == "survey" else 0.0
        auth = float(pr.get(pid, 0.0) * 2.0 + top3_cent * 0.1 + bonus)
        scores[pid] = (auth, top3_cent, recency)

    ranked_ids = sorted(scores.keys(), key=lambda pid: -scores[pid][0])
    rank_map = {pid: r + 1 for r, pid in enumerate(ranked_ids)}

    for idx, p in enumerate(papers):
        pid = p["id"]
        cid = int(labels[idx])
        auth, top3_cent, recency = scores[pid]
        cur.execute("""
            UPDATE papers
            SET cluster_id = ?, cluster_name = ?, authority_score = ?, centrality_score = ?,
                recency_score = ?, pca_x = ?, pca_y = ?, must_read_rank = ?
            WHERE research_id = ? AND id = ?
        """, (
            cid, cluster_names[cid], round(auth, 4), round(top3_cent, 4),
            round(recency, 4), round(float(coords[idx, 0]), 4), round(float(coords[idx, 1]), 4),
            rank_map[pid], research_id, pid,
        ))

    cur.execute("UPDATE research_projects SET updated_at = ?, status = 'Ready' WHERE id = ?", (now_iso(), research_id))
    conn.commit()
    conn.close()


@app.on_event("startup")
def startup_event():
    init_and_migrate_db()


class CreateProjectRequest(BaseModel):
    research_name: str
    description: str = ""
    research_objective: str = ""


class RenameProjectRequest(BaseModel):
    research_name: str
    description: str = ""
    research_objective: str = ""


@app.get("/projects")
def list_projects():
    conn = get_db()
    rows = conn.execute("""
        SELECT rp.*,
               COUNT(p.id) as paper_count,
               SUM(CASE WHEN p.processing_status = 'Analysed' THEN 1 ELSE 0 END) as analysed_count
        FROM research_projects rp
        LEFT JOIN papers p ON rp.id = p.research_id
        GROUP BY rp.id
        ORDER BY rp.updated_at DESC
    """).fetchall()
    conn.close()
    projects = []
    for r in rows:
        d = dict(r)
        d["analysed_count"] = d["analysed_count"] or 0
        projects.append(d)
    return {"projects": projects}


@app.post("/projects")
def create_project(req: CreateProjectRequest):
    if not req.research_name.strip():
        raise HTTPException(status_code=400, detail="Research name is required.")
    rid = f"res_{uuid.uuid4().hex[:10]}"
    ts = now_iso()
    conn = get_db()
    conn.execute("""
        INSERT INTO research_projects (id, research_name, description, research_objective, created_at, updated_at, status)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (rid, req.research_name.strip(), req.description.strip(), req.research_objective.strip(), ts, ts, "Awaiting Papers"))
    conn.commit()
    conn.close()
    return {"id": rid, "research_name": req.research_name.strip()}


@app.put("/projects/{research_id}")
def update_project(research_id: str, req: RenameProjectRequest):
    conn = get_db()
    conn.execute("""
        UPDATE research_projects
        SET research_name = ?, description = ?, research_objective = ?, updated_at = ?
        WHERE id = ?
    """, (req.research_name.strip(), req.description.strip(), req.research_objective.strip(), now_iso(), research_id))
    conn.commit()
    conn.close()
    return {"status": "updated"}


@app.delete("/projects/{research_id}")
def delete_project(research_id: str):
    conn = get_db()
    conn.execute("DELETE FROM evaluation_records WHERE research_id = ?", (research_id,))
    conn.execute("DELETE FROM quiz_sessions WHERE research_id = ?", (research_id,))
    conn.execute("DELETE FROM research_queries WHERE research_id = ?", (research_id,))
    conn.execute("DELETE FROM graph_edges WHERE research_id = ?", (research_id,))
    conn.execute("DELETE FROM papers WHERE research_id = ?", (research_id,))
    conn.execute("DELETE FROM research_projects WHERE id = ?", (research_id,))
    conn.commit()
    conn.close()
    return {"status": "deleted"}


@app.get("/projects/{research_id}/workspace")
def get_workspace(research_id: str):
    conn = get_db()
    proj = conn.execute("SELECT * FROM research_projects WHERE id = ?", (research_id,)).fetchone()
    if not proj:
        conn.close()
        raise HTTPException(status_code=404, detail="Research project not found.")

    rows = conn.execute("SELECT * FROM papers WHERE research_id = ? ORDER BY must_read_rank ASC", (research_id,)).fetchall()
    edge_rows = conn.execute("SELECT * FROM graph_edges WHERE research_id = ?", (research_id,)).fetchall()
    query_rows = conn.execute("SELECT * FROM research_queries WHERE research_id = ? ORDER BY id DESC LIMIT 15", (research_id,)).fetchall()
    quiz_row = conn.execute("SELECT * FROM quiz_sessions WHERE research_id = ? ORDER BY created_at DESC LIMIT 1", (research_id,)).fetchone()
    conn.close()

    papers, clusters_map = [], {}
    for r in rows:
        cid, cname = r["cluster_id"], r["cluster_name"]
        clusters_map[cid] = cname
        papers.append({
            "id": r["id"],
            "research_id": r["research_id"],
            "filename": r["filename"],
            "title": r["title"],
            "year": r["year"],
            "authors": json.loads(r["authors_json"] or "[]"),
            "url": r["url"],
            "card": json.loads(r["card_json"]),
            "cluster_id": cid,
            "cluster_name": cname,
            "authority_score": r["authority_score"],
            "centrality_score": r["centrality_score"],
            "recency_score": r["recency_score"],
            "pca_x": r["pca_x"],
            "pca_y": r["pca_y"],
            "must_read_rank": r["must_read_rank"],
            "page_count": r["page_count"] or 1,
            "processing_status": r["processing_status"],
            "batch_tag": r["batch_tag"],
            "created_at": r["created_at"],
            "word_count": len((r["extracted_text"] or "").split()),
        })

    clusters = [{"id": cid, "name": clusters_map[cid]} for cid in sorted(clusters_map.keys())]
    edges = [
        {
            "id": e["id"],
            "source": e["source_paper_id"],
            "target": e["target_paper_id"],
            "relation": e["relationship_type"],
            "weight": e["weight"],
            "evidence": e["evidence"],
        }
        for e in edge_rows
    ]
    queries = [
        {
            "id": q["id"],
            "question": q["question"],
            "answer": json.loads(q["answer_json"]),
            "created_at": q["created_at"],
        }
        for q in query_rows
    ]
    latest_quiz = None
    if quiz_row:
        latest_quiz = {
            "id": quiz_row["id"],
            "research_id": quiz_row["research_id"],
            "source_paper_ids": json.loads(quiz_row["source_paper_ids_json"]),
            "source_paper_count": quiz_row["source_paper_count"],
            "questions": json.loads(quiz_row["questions_json"]),
            "created_at": quiz_row["created_at"],
        }
    return {
        "project": dict(proj),
        "clusters": clusters,
        "papers": papers,
        "edges": edges,
        "queries": queries,
        "latest_quiz": latest_quiz,
    }


@app.post("/projects/{research_id}/refresh")
def refresh_project(research_id: str):
    recompute_project_analytics(research_id)
    return {"status": "refreshed"}


@app.post("/projects/{research_id}/upload_batch_fast")
async def upload_batch_fast(
    research_id: str,
    files: List[UploadFile] = File(...),
    batch_tag: str = Form("Initial Upload"),
):
    conn = get_db()
    proj = conn.execute("SELECT id FROM research_projects WHERE id = ?", (research_id,)).fetchone()
    if not proj:
        conn.close()
        raise HTTPException(status_code=404, detail="Research project not found.")
    existing_hashes = {
        r["file_hash"]: r["title"]
        for r in conn.execute("SELECT file_hash, title FROM papers WHERE research_id = ?", (research_id,)).fetchall()
    }
    conn.close()

    raw_items = [(f.filename, await f.read()) for f in files]

    def process_one(item):
        fname, pdf_bytes = item
        if not fname.lower().endswith(".pdf"):
            return {"file": fname, "status": "failed", "reason": "Unsupported file type (PDF required)."}
        f_hash = hashlib.sha256(pdf_bytes).hexdigest()[:24]
        if f_hash in existing_hashes:
            return {"file": fname, "status": "duplicate", "reason": f"Already in project as '{existing_hashes[f_hash]}'."}
        try:
            reader = PdfReader(io.BytesIO(pdf_bytes))
        except Exception as e:
            return {"file": fname, "status": "failed", "reason": f"Corrupted PDF: {e}"}

        total_pages = len(reader.pages)
        page_chunks = []
        for idx, page in enumerate(reader.pages[:15], 1):
            txt = (page.extract_text() or "").strip()
            if txt:
                page_chunks.append(f"[Page {idx}]\n{txt}")

        full_text = "\n\n".join(page_chunks).strip()
        if len(full_text) < 200:
            return {"file": fname, "status": "failed", "reason": "Scanned/image-only PDF (no selectable text)."}

        meta_title = (reader.metadata.title if reader.metadata and reader.metadata.title else "").strip()
        first_line = next((ln.strip() for ln in full_text.splitlines() if len(ln.strip()) > 10 and not ln.startswith("[Page")), fname)
        title = meta_title if len(meta_title) > 8 else first_line[:140]
        year_match = re.search(r"\b(201[5-9]|202[0-6])\b", full_text[:2500])
        year = int(year_match.group(1)) if year_match else 2026

        try:
            card = call_gemini_json(EXTRACT_PROMPT, f"PAPER TITLE: {title} ({year})\n\nPAPER TEXT:\n{full_text[:10000]}")
        except Exception as e:
            return {"file": fname, "status": "failed", "reason": f"Extraction error: {e}"}

        evidence = card.get("evidence") or {}
        verified = {}
        for field in ["problem", "method", "result", "limitation"]:
            verified[field] = None if card.get(field) is None else verify_quote(evidence.get(field), full_text)
        card["verified"] = verified

        return {
            "file": fname,
            "status": "analysed",
            "title": title,
            "year": year,
            "pages": total_pages,
            "full_text": full_text,
            "card": card,
            "file_hash": f_hash,
        }

    with ThreadPoolExecutor(max_workers=8) as pool:
        processed = list(pool.map(process_one, raw_items))

    analysed_records = [p for p in processed if p["status"] == "analysed"]
    results_summary = [
        {k: v for k, v in p.items() if k in ("file", "status", "reason", "title", "pages")}
        for p in processed
    ]

    if analysed_records:
        docs = [
            f"{p['title']}. Problem: {p['card'].get('problem','')} Method: {p['card'].get('method','')} Result: {p['card'].get('result','')}"
            for p in analysed_records
        ]
        embs = np.array(list(embedder.embed(docs)), dtype=np.float32)
        embs = embs / np.maximum(np.linalg.norm(embs, axis=1, keepdims=True), 1e-12)

        conn = get_db()
        if batch_tag == "Newly Added":
            conn.execute("UPDATE papers SET batch_tag = 'Previously Analysed' WHERE research_id = ?", (research_id,))

        seen_hashes = set(existing_hashes.keys())
        ts = now_iso()
        for idx, p in enumerate(analysed_records):
            if p["file_hash"] in seen_hashes:
                continue
            seen_hashes.add(p["file_hash"])
            conn.execute("""
                INSERT INTO papers (
                    id, research_id, filename, title, year, authors_json, url, extracted_text,
                    card_json, embedding_json, page_count, processing_status, batch_tag, file_hash, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                f"p_{uuid.uuid4().hex[:10]}",
                research_id,
                p["file"],
                p["title"],
                p["year"],
                json.dumps(["Uploaded PDF"]),
                "",
                p["full_text"],
                json.dumps(p["card"]),
                json.dumps(embs[idx].tolist()),
                p["pages"],
                "Analysed",
                batch_tag,
                p["file_hash"],
                ts,
            ))
        conn.commit()
        conn.close()
        recompute_project_analytics(research_id)

    return {"results": results_summary}


class TriageRequest(BaseModel):
    goal: str
    use_diverse: bool = True


@app.post("/projects/{research_id}/prioritize")
def prioritize_papers(research_id: str, req: TriageRequest):
    conn = get_db()
    rows = conn.execute("SELECT * FROM papers WHERE research_id = ? AND processing_status = 'Analysed'", (research_id,)).fetchall()
    conn.close()
    if not rows:
        return {"read_first": [], "explore_later": []}

    q_vec = np.array(list(embedder.embed([req.goal]))[0], dtype=np.float32)
    q_vec = q_vec / max(np.linalg.norm(q_vec), 1e-12)

    papers, embs = [], []
    for r in rows:
        papers.append({
            "id": r["id"],
            "title": r["title"],
            "year": r["year"],
            "page_count": r["page_count"] or 1,
            "cluster_name": r["cluster_name"],
            "centrality": r["centrality_score"] or 0.5,
            "recency": r["recency_score"] or 0.5,
            "card": json.loads(r["card_json"]),
        })
        embs.append(json.loads(r["embedding_json"]))

    emb_mat = np.array(embs, dtype=np.float32)
    rels = emb_mat @ q_vec
    sim_mat = emb_mat @ emb_mat.T
    scores = [0.60 * float(rels[i]) + 0.25 * p["centrality"] + 0.15 * p["recency"] for i, p in enumerate(papers)]

    n = len(papers)
    k = min(5, n)
    chosen, rest = [], list(range(n))

    if req.use_diverse:
        while rest and len(chosen) < k:
            best = max(rest, key=lambda i: 0.70 * scores[i] - 0.30 * max([float(sim_mat[i, j]) for j in chosen], default=0.0))
            chosen.append(best)
            rest.remove(best)
    else:
        chosen = sorted(range(n), key=lambda i: -scores[i])[:k]
        rest = [i for i in range(n) if i not in chosen]

    read_first = []
    for idx in chosen:
        p = papers[idx]
        read_first.append({
            **p,
            "relevance": round(float(rels[idx]), 2),
            "reason": f"Directly addresses your goal ({int(rels[idx]*100)}% relevance) and anchors the '{p['cluster_name']}' theme.",
        })

    explore_later = []
    for idx in sorted(rest, key=lambda i: -scores[i]):
        p = papers[idx]
        max_dup = max([float(sim_mat[idx, j]) for j in chosen], default=0.0)
        if max_dup > 0.78:
            dup_title = papers[max(chosen, key=lambda j: float(sim_mat[idx, j]))]["title"][:40]
            reason = f"Covers overlapping concepts with '{dup_title}...' — review after your primary reading list."
        else:
            reason = f"Lower direct alignment ({int(rels[idx]*100)}%) for your current research objective."
        explore_later.append({**p, "relevance": round(float(rels[idx]), 2), "reason": reason})

    return {"read_first": read_first, "explore_later": explore_later}


class AskRequest(BaseModel):
    question: str


def extract_page_passages(rows):
    passages = []
    for r in rows:
        title = r["title"]
        year = r["year"] or 2024
        raw_txt = r["extracted_text"] or ""
        card = json.loads(r["card_json"])

        parts = re.split(r"(\[Page \d+\])", raw_txt)
        cur_page = 1
        added_any = False
        for part in parts:
            m = re.match(r"\[Page (\d+)\]", part.strip())
            if m:
                cur_page = int(m.group(1))
            elif len(part.strip()) > 80:
                clean_p = re.sub(r"\s+", " ", part).strip()
                for offset in range(0, min(len(clean_p), 1800), 900):
                    snippet = clean_p[offset:offset + 900]
                    if len(snippet) > 80:
                        passages.append({
                            "title": title,
                            "year": year,
                            "page": cur_page,
                            "text": snippet,
                            "embed_text": f"{title} (Page {cur_page}): {snippet}",
                        })
                        added_any = True

        if not added_any:
            pages = card.get("evidence_pages") or {}
            summary = f"Problem: {card.get('problem','')} Method: {card.get('method','')} Result: {card.get('result','')} Limitation: {card.get('limitation','')}"
            passages.append({
                "title": title,
                "year": year,
                "page": pages.get("result", 1),
                "text": summary,
                "embed_text": f"{title}: {summary}",
            })
    return passages


@app.post("/projects/{research_id}/ask")
def ask_research(research_id: str, req: AskRequest):
    conn = get_db()
    rows = conn.execute("SELECT * FROM papers WHERE research_id = ? AND processing_status = 'Analysed'", (research_id,)).fetchall()
    conn.close()
    if not rows:
        raise HTTPException(status_code=400, detail="Upload and process papers in this research project before asking questions.")

    valid_titles = {r["title"] for r in rows}
    passages = extract_page_passages(rows)

    q_vec = np.array(list(embedder.embed([req.question]))[0], dtype=np.float32)
    q_vec = q_vec / max(np.linalg.norm(q_vec), 1e-12)

    p_vecs = np.array(list(embedder.embed([p["embed_text"] for p in passages])), dtype=np.float32)
    p_vecs = p_vecs / np.maximum(np.linalg.norm(p_vecs, axis=1, keepdims=True), 1e-12)

    sims = p_vecs @ q_vec
    top_idx = np.argsort(-sims)[:7]
    best_sim = float(sims[top_idx[0]]) if len(top_idx) > 0 else 0.0

    if best_sim < 0.34:
        return {
            "answer_summary": "The uploaded papers in this research project do not contain enough evidence to answer this question reliably.",
            "comparison_rows": [],
            "agreements_and_disagreements": "Insufficient matching passages in the current workspace.",
            "missing_evidence": "Try uploading papers that cover this specific topic or rephrasing your question using terms from your uploaded PDFs.",
            "supporting_quotes": [],
        }

    retrieved_blocks = []
    for idx in top_idx:
        p = passages[int(idx)]
        retrieved_blocks.append(
            f"SOURCE PAPER: {p['title']} ({p['year']}) | PAGE: p. {p['page']} | MATCH: {sims[int(idx)]:.2f}\n"
            f"EXACT PASSAGE: \"{p['text']}\""
        )

    qa_sys = """You are Rapid Knowledge Intelligence, a strict evidence-grounded research assistant.
Answer the user's question using ONLY the exact passages retrieved below.
STRICT ANTI-HALLUCINATION RULES:
1. NEVER use general outside knowledge. Every single claim MUST come directly from the EXACT PASSAGE text provided below.
2. Only cite SOURCE PAPER titles and PAGE numbers that appear in the retrieved passages below.
3. Every quote in "supporting_quotes" MUST be copied verbatim from an EXACT PASSAGE below.
4. Return ONLY valid JSON:
{
  "answer_summary": "clear synthesis grounded strictly in the retrieved passages with (Paper Title, p. X) citations",
  "comparison_rows": [
    {"Paper Title": "exact SOURCE PAPER title", "Methodology": "...", "Primary Finding": "...", "Page": "p. X"}
  ],
  "agreements_and_disagreements": "where the retrieved papers agree or differ based on the passages",
  "missing_evidence": "what is not covered in the retrieved passages",
  "supporting_quotes": [
    {"paper": "exact SOURCE PAPER title", "page": "p. X", "quote": "verbatim sentence from EXACT PASSAGE"}
  ]
}"""
    ans = call_gemini_json(qa_sys, f"QUESTION: {req.question}\n\nRETRIEVED PDF PASSAGES:\n" + "\n\n".join(retrieved_blocks))

    all_retrieved_text = " ".join(p["text"] for p in passages)
    clean_quotes = [
        sq for sq in ans.get("supporting_quotes", [])
        if sq.get("paper") in valid_titles and verify_quote(sq.get("quote", ""), all_retrieved_text)
    ]
    ans["supporting_quotes"] = clean_quotes
    ans["comparison_rows"] = [row for row in ans.get("comparison_rows", []) if row.get("Paper Title") in valid_titles]

    conn = get_db()
    conn.execute("INSERT INTO research_queries (research_id, question, answer_json, created_at) VALUES (?, ?, ?, ?)",
                 (research_id, req.question, json.dumps(ans), now_iso()))
    conn.commit()
    conn.close()
    return ans


# =========================================================================
# PART 1: STRICT REAL-PAPER QUIZ GENERATION + EVIDENCE VALIDATION
# =========================================================================
@app.post("/projects/{research_id}/quiz")
def generate_project_quiz(research_id: str):
    conn = get_db()
    proj = conn.execute("SELECT * FROM research_projects WHERE id = ?", (research_id,)).fetchone()
    if not proj:
        conn.close()
        raise HTTPException(status_code=404, detail="Research project not found.")

    rows = conn.execute("""
        SELECT * FROM papers
        WHERE research_id = ? AND processing_status = 'Analysed'
        ORDER BY must_read_rank ASC
    """, (research_id,)).fetchall()
    edge_rows = conn.execute("SELECT * FROM graph_edges WHERE research_id = ?", (research_id,)).fetchall()
    conn.close()

    # Check minimum analysed content requirement
    usable_rows = [r for r in rows if len((r["extracted_text"] or "").strip()) >= 200]
    if not usable_rows:
        raise HTTPException(
            status_code=400,
            detail="Not enough analysed research content to generate a reliable quiz. Upload and process more papers first.",
        )

    paper_lookup = {}
    paper_id_to_title = {}
    source_blocks = []

    for r in usable_rows[:8]:
        pid = r["id"]
        title = r["title"]
        year = r["year"] or 2024
        full_text = r["extracted_text"] or ""
        card = json.loads(r["card_json"])
        pages = card.get("evidence_pages") or {}
        ev = card.get("evidence") or {}

        paper_lookup[title] = {
            "id": pid,
            "title": title,
            "year": year,
            "full_text": full_text,
            "page_count": r["page_count"] or 1,
        }
        paper_id_to_title[pid] = title

        # Include structured research card + actual [Page N] excerpt from extracted_text
        excerpt = full_text[:2800]
        source_blocks.append(
            f"=== PAPER TITLE: {title} ({year}) | TOTAL PAGES: {r['page_count'] or 1} ===\n"
            f"Problem (p.{pages.get('problem', 1)}): {card.get('problem')} | Quote: \"{ev.get('problem', '')}\"\n"
            f"Method (p.{pages.get('method', 1)}): {card.get('method')} | Quote: \"{ev.get('method', '')}\"\n"
            f"Result (p.{pages.get('result', 1)}): {card.get('result')} | Quote: \"{ev.get('result', '')}\"\n"
            f"Limitation (p.{pages.get('limitation', 1)}): {card.get('limitation')} | Quote: \"{ev.get('limitation', '')}\"\n"
            f"RAW PDF PAGES EXCERPT:\n{excerpt}\n"
        )

    rel_blocks = []
    for e in edge_rows[:10]:
        s_t = paper_id_to_title.get(e["source_paper_id"])
        t_t = paper_id_to_title.get(e["target_paper_id"])
        if s_t and t_t:
            rel_blocks.append(f"- [{e['relationship_type']}] {s_t} -> {t_t}: {e['evidence']}")

    multi_paper_instruction = (
        "- Include at least 1 Cross-Paper Relationship or Disagreement question comparing two papers listed above."
        if len(usable_rows) >= 2
        else "- Ground all questions directly in the uploaded paper above."
    )

    quiz_sys = f"""You are a strict research comprehension assessment generator for Rapid Knowledge Intelligence.
Generate 5 multiple-choice questions grounded EXCLUSIVELY in the uploaded research papers provided below.

MANDATORY RULES:
1. NEVER use generic outside knowledge or boilerplate templates. Every question MUST test specific findings, methodologies, limitations, cross-paper relationships, or scenario applications from the provided papers.
2. Each question MUST have 4 distinct answer options ("options": ["...", "...", "...", "..."]) and ONE exact "correct_answer" that matches one of the 4 strings in "options" verbatim.
3. "supporting_papers" MUST be a list containing the exact PAPER TITLE string(s) from the input above.
4. "page_number" MUST be the integer page number from the [Page N] tag where the supporting evidence appears.
5. "source_quote" MUST be a verbatim sentence copied directly from the provided paper text above that proves the correct_answer.
{multi_paper_instruction}
6. Return ONLY valid JSON:
{{
  "questions": [
    {{
      "category": "Research Findings | Methodology | Cross-Paper Connection | Limitations & Disagreements | Scenario Application",
      "question": "specific question grounded in the paper(s)",
      "options": ["Option A text", "Option B text", "Option C text", "Option D text"],
      "correct_answer": "exact matching string from options",
      "explanation": "clear explanation referencing the finding and paper",
      "supporting_papers": ["exact PAPER TITLE from input"],
      "page_number": 1,
      "source_quote": "verbatim sentence copied from the paper text"
    }}
  ]
}}"""

    raw_quiz = call_gemini_json(
        quiz_sys,
        "UPLOADED PAPERS IN THIS RESEARCH PROJECT:\n\n"
        + "\n".join(source_blocks)
        + ("\nCROSS-PAPER RELATIONSHIPS:\n" + "\n".join(rel_blocks) if rel_blocks else ""),
    )

    raw_questions = raw_quiz.get("questions", [])
    if not raw_questions:
        raise HTTPException(status_code=502, detail="Gemini returned no questions. Please retry.")

    # Source-Evidence Validation Layer: verify paper title, options integrity, and verbatim source_quote
    validated_questions = []
    for idx, q in enumerate(raw_questions, 1):
        cited_papers = [t for t in (q.get("supporting_papers") or []) if t in paper_lookup]
        options = [str(o).strip() for o in (q.get("options") or []) if str(o).strip()]
        correct = str(q.get("correct_answer") or "").strip()
        quote = str(q.get("source_quote") or "").strip()
        try:
            pg_num = int(q.get("page_number") or 1)
        except Exception:
            pg_num = 1

        # Reject malformed items lacking real project paper titles or valid 4 options
        if not cited_papers or len(options) < 2:
            continue
        if correct not in options:
            # Fuzzy snap to closest option if minor whitespace/punctuation diff
            best_opt = max(options, key=lambda o: fuzz.ratio(o.lower(), correct.lower()))
            if fuzz.ratio(best_opt.lower(), correct.lower()) >= 85:
                correct = best_opt
            else:
                continue

        # Verify source_quote against the actual extracted_text of the cited paper(s)
        quote_verified = False
        for pt in cited_papers:
            p_info = paper_lookup[pt]
            if verify_quote(quote, p_info["full_text"]):
                quote_verified = True
                break

        # Clamp page number to valid page range of primary cited paper
        max_pages = paper_lookup[cited_papers[0]]["page_count"]
        pg_num = max(1, min(pg_num, max_pages))

        validated_questions.append({
            "id": f"q_{idx}_{uuid.uuid4().hex[:6]}",
            "category": q.get("category", "Research Findings"),
            "question": str(q.get("question", "")).strip(),
            "options": options,
            "correct_answer": correct,
            "explanation": str(q.get("explanation", "")).strip(),
            "supporting_papers": cited_papers,
            "page_number": pg_num,
            "source_quote": quote,
            "verified": quote_verified,
            "verification_status": "Verified in Source PDF" if quote_verified else "Needs Review (Quote paraphrase)",
        })

    if not validated_questions:
        raise HTTPException(
            status_code=502,
            detail="Generated questions failed source-evidence validation against your uploaded PDFs. Please click Retry to regenerate.",
        )

    session_id = f"quiz_{uuid.uuid4().hex[:10]}"
    used_ids = [r["id"] for r in usable_rows]
    ts = now_iso()

    conn = get_db()
    conn.execute("""
        INSERT INTO quiz_sessions (id, research_id, source_paper_ids_json, source_paper_count, questions_json, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (session_id, research_id, json.dumps(used_ids), len(used_ids), json.dumps(validated_questions), ts))
    conn.commit()
    conn.close()

    return {
        "id": session_id,
        "research_id": research_id,
        "source_paper_ids": used_ids,
        "source_paper_count": len(used_ids),
        "questions": validated_questions,
        "created_at": ts,
    }


class EvalRecordRequest(BaseModel):
    condition: str
    participant_id: str
    pre_score: float
    post_score: float
    time_seconds: float
    nasa_tlx: float
    notes: str = ""


@app.post("/projects/{research_id}/evaluations")
def add_evaluation(research_id: str, entry: EvalRecordRequest):
    conn = get_db()
    conn.execute("""
        INSERT INTO evaluation_records (research_id, condition, participant_id, pre_score, post_score, time_seconds, nasa_tlx, notes, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (research_id, entry.condition, entry.participant_id, entry.pre_score, entry.post_score, entry.time_seconds, entry.nasa_tlx, entry.notes, now_iso()))
    conn.commit()
    conn.close()
    return {"status": "saved"}


@app.get("/projects/{research_id}/evaluations")
def get_evaluations(research_id: str):
    conn = get_db()
    rows = conn.execute("SELECT * FROM evaluation_records WHERE research_id = ? ORDER BY id DESC", (research_id,)).fetchall()
    conn.close()
    return {"records": [dict(r) for r in rows]}
@app.get("/debug/version")
def debug_version():
    import fastapi
    import pydantic
    return {
        "fastapi_version": fastapi.__version__,
        "pydantic_version": pydantic.__version__
    }