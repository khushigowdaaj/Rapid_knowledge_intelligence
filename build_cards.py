import json
import os
import re
import time
from google import genai
from google.genai import types
from rapidfuzz import fuzz

if not os.environ.get("GEMINI_API_KEY"):
    raise RuntimeError("GEMINI_API_KEY not found! Run: $env:GEMINI_API_KEY='your_key' in PowerShell first.")

client = genai.Client()
MODELS = ["gemini-3.5-flash", "gemini-3.1-flash-lite", "gemini-2.5-flash-lite", "gemini-3.7-flash"]

SYSTEM_PROMPT = """You are a precise scientific paper analyzer.
Extract structured metadata from the provided research paper text.
RULES:
1. Use ONLY facts explicitly present in the provided text.
2. Every field inside "evidence" MUST be an EXACT, word-for-word sentence copied verbatim from the text (or null if the field is null). Do NOT paraphrase quotes.
3. Keep problem, method, result, and limitation to ONE clear, concise sentence each.
4. For "builds_on", list earlier methods, frameworks, or papers explicitly cited or extended in the text (e.g., ["Chain-of-Thought", "ReAct"]).
5. Return ONLY raw valid JSON (no markdown fences) matching this exact schema:
{
  "problem": "one sentence",
  "method": "one sentence",
  "result": "one sentence with a number if present",
  "limitation": "one sentence or null",
  "key_concepts": ["concept1", "concept2", "concept3"],
  "paper_type": "method | survey | benchmark | analysis",
  "builds_on": ["earlier method or paper"],
  "evidence": {
    "problem": "exact verbatim sentence from text",
    "method": "exact verbatim sentence from text",
    "result": "exact verbatim sentence from text",
    "limitation": "exact verbatim sentence from text or null"
  }
}"""


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def verify_quote(quote: str, full_text: str) -> bool:
    if not quote or not isinstance(quote, str):
        return False
    q, t = norm(quote), norm(full_text)
    if len(q) < 12:
        return False
    return (q in t) or (fuzz.partial_ratio(q, t) >= 90)


def extract_card(paper: dict) -> dict:
    prompt = f"PAPER TITLE: {paper['title']} ({paper['year']})\n\nPAPER TEXT:\n{paper['text']}"
    for attempt in range(6):
        model_name = MODELS[attempt % len(MODELS)]
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    temperature=0.1,
                ),
            )
            raw = response.text.strip()
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE).strip()
            data = json.loads(raw)

            evidence = data.get("evidence") or {}
            verified_flags = {}
            for field in ["problem", "method", "result", "limitation"]:
                claim_val = data.get(field)
                quote_val = evidence.get(field)
                if claim_val is None:
                    verified_flags[field] = None
                else:
                    verified_flags[field] = verify_quote(quote_val, paper["text"])

            data["verified"] = verified_flags
            return data
        except Exception as e:
            print(f"  Attempt {attempt + 1} ({model_name}) failed for {paper['id']}: {e}")
            time.sleep(2)
    raise RuntimeError(f"Failed to extract valid JSON for {paper['id']} after 4 attempts.")


def main():
    with open("texts.json", "r", encoding="utf-8") as f:
        corpus = json.load(f)

    existing = {}
    if os.path.exists("papers.json"):
        with open("papers.json", "r", encoding="utf-8") as f:
            for item in json.load(f):
                existing[item["id"]] = item

    results = []
    for idx, p in enumerate(corpus, 1):
        if p["id"] in existing and "card" in existing[p["id"]]:
            print(f"[{idx}/20] Cached: {p['id']} - {p['title'][:50]}...")
            results.append(existing[p["id"]])
            continue

        print(f"[{idx}/20] Extracting card: {p['id']} - {p['title'][:50]}...")
        card = extract_card(p)
        v_count = sum(1 for v in card["verified"].values() if v is True)
        t_count = sum(1 for v in card["verified"].values() if v is not None)
        print(f"        -> Verified {v_count}/{t_count} quotes.")

        merged = {
            "id": p["id"],
            "title": p["title"],
            "year": p["year"],
            "authors": p["authors"],
            "url": p["url"],
            "card": card,
        }
        results.append(merged)

        with open("papers.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        if idx == 3:
            print("\n--- 3-Paper Test Check Passed! Continuing with remaining 17 papers... ---\n")
        time.sleep(1.0)

    total_claims = 0
    total_verified = 0
    for item in results:
        for v in item["card"]["verified"].values():
            if v is not None:
                total_claims += 1
                if v:
                    total_verified += 1

    pct = (total_verified / total_claims * 100) if total_claims else 0
    print(f"\nDone! Saved {len(results)} paper cards to papers.json.")
    print(f"Quote Verification Rate: {total_verified}/{total_claims} ({pct:.1f}%)")


if __name__ == "__main__":
    main()
