import requests, re, random
from config import HF_API_KEY

API = "https://router.huggingface.co/hf-inference/models/sentence-transformers/all-MiniLM-L6-v2"
HEAD = {"Authorization": f"Bearer {HF_API_KEY}"}
TH = 0.72
DEMOS = [("how to delete my account", "how do i remove my account"),
         ("start the game", "begin the game"),
         ("nearest hospital to me", "closest clinic near me"),
         ("mobile games are getting bigger in size", "game size on phones is increasing"),
         ("is it going to rain today", "today is rainy"),
         ("reset my password", "change my password")]

bar = lambda s: "█" * int(s * 10) + "░" * (10 - int(s * 10))
clean = lambda t: [w for w in (re.sub(r"[^a-z0-9']+", "", x.lower()) for x in t.split()) if w]
nums = lambda t: set(re.findall(r"\d+(?:\.\d+)?", t))
has_any = lambda t, arr: any(a in set(clean(t)) for a in arr)

def hf(q1, q2):
    r = requests.post(API, headers=HEAD, json={"inputs": {"source_sentence": q1, "sentences": [q2]}}, timeout=30)
    if not r.ok: raise RuntimeError(r.text)
    data = r.json()
    if isinstance(data, dict): raise RuntimeError(data.get("error", str(data)))
    return float(data[0])

def smart_score(base, q1, q2, strong):
    w1, w2 = {w for w in clean(q1) if len(w) >= 4}, {w for w in clean(q2) if len(w) >= 4}
    jac = len(w1 & w2) / max(1, len(w1 | w2))
    boost = (0.04 if len(strong) >= 2 else 0) + (0.03 if jac >= 0.20 else 0) + (0.05 if jac >= 0.35 else 0)
    num_pen = 0.10 if (nums(q1) and nums(q2) and nums(q1) != nums(q2)) else 0
    neg_pen = 0.12 if has_any(q1, ["not", "no", "never", "without", "can't", "cant", "cannot", "don't", "dont", "won't", "wont", "n't"]) != has_any(q2, ["not", "no", "never", "without", "can't", "cant", "cannot", "don't", "dont", "won't", "wont", "n't"]) else 0
    opp_pen = 0.12 if any((has_any(q1, [a]) and has_any(q2, [b])) or (has_any(q1, [b]) and has_any(q2, [a])) for a, b in [("increase", "decrease"), ("bigger", "smaller"), ("more", "less"), ("add", "remove"), ("open", "close"), ("enable", "disable")]) else 0
    return max(0.0, min(1.0, base + boost - num_pen - neg_pen - opp_pen))

def show_flow(q1, q2, shared):
    raw = set(clean(q1) + clean(q2))
    helpers = sorted({w for w in raw if 2 <= len(w) <= 3})
    least = sorted({w for w in raw if len(w) <= 2 or w in {"a", "an", "the", "to", "of", "in", "on", "is", "am", "are", "do", "did", "does", "my", "me", "it"}})
    print(f"\n🔁 FLOW (sentence → strongest/helper/least → similarity %)\n\n1) Input sentences\n   Q1: {q1}\n   Q2: {q2}\n\n2) Split into words/tokens (same as you typed)\n   Q1 → {' | '.join(q1.split())}\n   Q2 → {' | '.join(q2.split())}\n\n3) Pick the “meaning-carrying” parts (from YOUR sentences)\n   Strongest: {', '.join(shared) if shared else 'No obvious shared/synonym matches'}\n   Helper: {', '.join(helpers) if helpers else 'None'}\n   Least: {', '.join(least) if least else 'None'}\n\n4) Why similarity is high/low for THIS pair")
    print(f"   - Direct matches: {', '.join(shared)}" if shared else "   - The model used overall meaning patterns, not exact word matches.")

def run(q1, q2, title):
    print(f"\n--- {title} ---")
    base = hf(q1, q2)
    strong = sorted({w for w in clean(q1) if len(w) >= 4} & {w for w in clean(q2) if len(w) >= 4})
    s = smart_score(base, q1, q2, strong)
    lbl = "✅ DUPLICATE" if s >= TH else ("🤔 CLOSE MATCH" if s >= TH - 0.05 else "❌ DIFFERENT")
    print(f"\n🎯 Result of Similarity: {round(s * 100, 1)}% [{bar(s)}]  →  {lbl}\nRule: score ≥ {TH} means DUPLICATE")
    show_flow(q1, q2, strong)

def main():
    print("Type Question 1 → Question 2. Then you’ll see 2 RANDOM demo pairs.\nType 'exit' anytime to quit.\n")
    while True:
        q1 = input("Question 1: ").strip()
        if q1.lower() == "exit": break
        q2 = input("Question 2: ").strip()
        if q2.lower() == "exit": break
        if not q1 or not q2: continue
        try:
            run(q1, q2, "YOUR QUESTIONS")
            for i, (d1, d2) in enumerate(random.sample(DEMOS, 2), 1): run(d1, d2, f"RANDOM DEMO {i}")
            print("\n(Next round → Question 1 or 'exit')\n")
        except Exception as e:
            print(f"\n⚠️ Oops! {e}\n")

if __name__ == "__main__":
    main()
