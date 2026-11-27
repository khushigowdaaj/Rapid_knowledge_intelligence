import json
import re
import numpy as np
import networkx as nx
from fastembed import TextEmbedding
from sklearn.cluster import KMeans


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9\s]", " ", s.lower()).strip()


def main():
    with open("papers.json", "r", encoding="utf-8") as f:
        papers = json.load(f)

    # 1. Generate local embeddings with BAAI/bge-small-en-v1.5
    print("Loading bge-small-en-v1.5 embedding model locally...")
    embedder = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")

    docs = []
    for p in papers:
        c = p["card"]
        text = f"{p['title']}. Problem: {c.get('problem', '')} Method: {c.get('method', '')} Result: {c.get('result', '')}"
        docs.append(text)

    embeddings = np.array(list(embedder.embed(docs)), dtype=np.float32)
    # L2 normalize for exact cosine similarity via dot product
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / np.maximum(norms, 1e-12)
    np.save("embeddings.npy", embeddings)
    print(f"Saved embeddings.npy with shape {embeddings.shape}.")

    # 2. Cluster into 4 subtopics via K-Means
    k = min(4, len(papers))
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(embeddings)

    # Auto-name each cluster from top key_concepts
    cluster_names = {}
    for cid in range(k):
        concept_counts = {}
        for idx, lbl in enumerate(labels):
            if lbl == cid:
                for kc in papers[idx]["card"].get("key_concepts", []):
                    k_clean = kc.strip()
                    if k_clean:
                        concept_counts[k_clean] = concept_counts.get(k_clean, 0) + 1
        top_terms = sorted(concept_counts.items(), key=lambda x: -x[1])[:2]
        if top_terms:
            cluster_names[cid] = " & ".join(t[0] for t in top_terms)
        else:
            cluster_names[cid] = f"Subtopic {cid + 1}"

    # 3. Build Directed Knowledge Graph (builds_on + semantic similarity)
    G = nx.DiGraph()
    for idx, p in enumerate(papers):
        G.add_node(p["id"], title=p["title"], year=p["year"], cluster=int(labels[idx]))

    sim_matrix = embeddings @ embeddings.T
    edges = []

    for i, p_src in enumerate(papers):
        src_id = p_src["id"]
        src_year = p_src["year"]
        builds_on_list = [norm(b) for b in p_src["card"].get("builds_on", []) if b]

        for j, p_tgt in enumerate(papers):
            if i == j:
                continue
            tgt_id = p_tgt["id"]
            tgt_year = p_tgt["year"]
            tgt_title_norm = norm(p_tgt["title"])
            tgt_concepts = [norm(c) for c in p_tgt["card"].get("key_concepts", [])]

            # Explicit lineage match (src builds on tgt)
            explicit_match = False
            for b in builds_on_list:
                if len(b) >= 4 and (b in tgt_title_norm or any(b in tc for tc in tgt_concepts)):
                    explicit_match = True
                    break

            sim = float(sim_matrix[i, j])

            # Edge points from newer/citing paper -> foundational paper for PageRank authority
            if explicit_match:
                G.add_edge(src_id, tgt_id, weight=1.0, relation="builds_on")
                edges.append({"source": tgt_id, "target": src_id, "relation": "builds_on", "weight": 1.0})
            elif sim > 0.72 and src_year >= tgt_year:
                G.add_edge(src_id, tgt_id, weight=round(sim, 3), relation="semantic")
                edges.append({"source": tgt_id, "target": src_id, "relation": "semantic", "weight": round(sim, 3)})

    # 4. Compute PageRank + Foundational Centrality Score
    pr = nx.pagerank(G, alpha=0.85, weight="weight") if len(G.edges) > 0 else {p["id"]: 1.0 / len(papers) for p in papers}

    # Combine PageRank with mean corpus similarity so seminal papers always surface
    mean_sims = sim_matrix.mean(axis=1)
    scores = {}
    for idx, p in enumerate(papers):
        pid = p["id"]
        is_survey_bonus = 0.015 if p["card"].get("paper_type") == "survey" else 0.0
        scores[pid] = float(pr.get(pid, 0.0) * 2.0 + mean_sims[idx] * 0.1 + is_survey_bonus)

    ranked_ids = sorted(scores.keys(), key=lambda pid: -scores[pid])
    rank_map = {pid: r + 1 for r, pid in enumerate(ranked_ids)}

    # 5. Save structured graph & cluster index
    enriched_papers = []
    for idx, p in enumerate(papers):
        cid = int(labels[idx])
        p_copy = dict(p)
        p_copy["cluster_id"] = cid
        p_copy["cluster_name"] = cluster_names[cid]
        p_copy["authority_score"] = round(scores[p["id"]], 4)
        p_copy["must_read_rank"] = rank_map[p["id"]]
        enriched_papers.append(p_copy)

    enriched_papers.sort(key=lambda x: x["must_read_rank"])

    output = {
        "clusters": [{"id": cid, "name": cluster_names[cid]} for cid in range(k)],
        "papers": enriched_papers,
        "edges": edges,
    }

    with open("clusters.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"Done! Built {k} clusters and {len(edges)} knowledge-graph edges in clusters.json.")
    print("\nTop 5 Must-Read Papers Ranked by Knowledge Graph Authority:")
    for item in enriched_papers[:5]:
        print(f"  #{item['must_read_rank']}: [{item['year']}] {item['title']} (Score: {item['authority_score']})")


if __name__ == "__main__":
    main()
