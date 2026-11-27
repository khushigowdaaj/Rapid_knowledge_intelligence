import json
import os
import time
from urllib.request import urlretrieve
import arxiv
import pymupdf

os.makedirs("pdfs", exist_ok=True)

# 8 foundational must-read papers (our ground-truth Gold List)
GOLD_IDS = [
    "2210.03629",  # ReAct
    "2303.11366",  # Reflexion
    "2302.04761",  # Toolformer
    "2304.03442",  # Generative Agents
    "2305.10601",  # Tree of Thoughts
    "2305.16291",  # Voyager
    "2308.08155",  # AutoGen
    "2308.11432",  # Wang et al. Survey
]

client = arxiv.Client(page_size=20, delay_seconds=3.0, num_retries=3)

# 1. Fetch the 8 gold papers first
papers_raw = list(client.results(arxiv.Search(id_list=GOLD_IDS)))
seen_ids = {p.get_short_id().split("v")[0] for p in papers_raw}

# 2. Fetch 12 more related papers to make 20 total
search = arxiv.Search(
    query='(ti:"autonomous agents" OR ti:"language agents" OR ti:"tool use") AND cat:cs.AI',
    max_results=25,
    sort_by=arxiv.SortCriterion.Relevance,
)
for p in client.results(search):
    short_id = p.get_short_id().split("v")[0]
    if short_id not in seen_ids:
        papers_raw.append(p)
        seen_ids.add(short_id)
    if len(papers_raw) >= 20:
        break

# 3. Download PDFs and extract text
corpus = []
for idx, p in enumerate(papers_raw, 1):
    short_id = p.get_short_id().split("v")[0]
    pdf_path = os.path.join("pdfs", f"{short_id}.pdf")
    print(f"[{idx}/20] Downloading {short_id}: {p.title[:60]}...")
    
    if not os.path.exists(pdf_path):
        urlretrieve(p.pdf_url, pdf_path)
        time.sleep(1.5)

    doc = pymupdf.open(pdf_path)
    full_text = ""
    for page in doc:
        full_text += page.get_text("text") + "\n"
        if len(full_text) >= 15000:
            break
    doc.close()

    corpus.append({
        "id": short_id,
        "title": p.title.replace("\n", " ").strip(),
        "year": p.published.year,
        "authors": [a.name for a in p.authors[:3]],
        "url": p.entry_id,
        "text": full_text[:15000],
    })

with open("texts.json", "w", encoding="utf-8") as f:
    json.dump(corpus, f, indent=2, ensure_ascii=False)

with open("gold.txt", "w", encoding="utf-8") as f:
    for gid in GOLD_IDS:
        f.write(gid + "\n")

print(f"\nDone! Saved {len(corpus)} papers to texts.json and {len(GOLD_IDS)} IDs to gold.txt.")