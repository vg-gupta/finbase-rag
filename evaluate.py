"""python evaluate.py [--judge]   (--judge asks Gemini to check faithfulness; uses extra quota)"""
import os, re, sys, time
from collections import Counter
from rag import Index, answer, llm

# question, expected file, expected text (None = must abstain)
CASES = [
 ("What is the minimum balance for a savings account?", "sample_4", "zero"),
 ("Will I be fined if my savings account is empty?", "sample_4", "zero"),
 ("What interest do I earn on savings above 10 lakh?", "sample_4", "7.00%"),
 ("What does a physical debit card cost?", "sample_4", "199"),
 ("What is the senior citizen FD rate for 1 year?", "sample_1", "8.00%"),
 ("What is the penalty for breaking a fixed deposit early?", "sample_1", "1.00%"),
 ("What is the minimum SIP amount?", "sample_1", "100"),
 ("How can I avoid TDS on FD interest?", "sample_1", "15G"),
 ("Do you offer cryptocurrency trading?", "sample_1", "not"),
 ("Can I get a loan against farmland?", "sample_1", "not"),
 ("When is a failed UPI transaction refunded?", "sample_2", "T+2"),
 ("My money got debited but the payment failed. When do I get it back?", "sample_2", "T+2"),
 ("What compensation do I get if a refund is delayed?", "sample_2", "100"),
 ("What is the UPI limit after resetting my PIN?", "sample_2", "5,000"),
 ("Can I cancel a completed UPI payment?", "sample_2", "irrevocable"),
 ("What is the annual fee for the Luxe credit card?", "sample_3", "999"),
 ("What is the foreclosure charge for a personal loan?", "sample_5", "%"),
 ("What is the processing fee for a personal loan?", "sample_5", "1.5%"),
 ("What are the Video KYC operating hours?", "sample_6", "8:00 PM"),
 ("Can I use a scanned PAN card for Video KYC?", "sample_6", "original"),
 ("When does an account become dormant?", "sample_6", "24"),
 ("What is the fraud helpline number?", "sample_6", "1800"),
 # out of scope
 ("Who won the cricket world cup?", None, None),
 ("How do I bake a chocolate cake?", None, None),
 ("What is the weather in Delhi tomorrow?", None, None),
 # near topic: related words, but not in the documents
 ("What is the home loan interest rate?", None, None),
 ("What is the gold loan interest rate?", None, None),
 ("What is the car insurance premium?", None, None),
 ("How do I open a PPF account?", None, None),
 ("What is the locker rent charge?", None, None),
]

def norm(s):
    return re.sub(r"T\s*\+\s*", "T+", s).lower()

def numbers(s):
    return set(re.findall(r"\d+(?:[.,]\d+)*", re.sub(r"\[[\d,\s]+\]", "", s)))

index, total, modes = Index(), Counter(), Counter()
for q, doc, expect in CASES:
    r = answer(index, q)
    modes[r["mode"]] += 1
    if doc is None:
        ok = not r["sources"]
        total["abstention"] += ok
    else:
        relevant = lambda c: c["file"].startswith(doc) and norm(expect) in norm(c["text"])
        flags = [relevant(c) for c in index.search(q)]
        gold = sum(map(relevant, index.chunks))
        total["hit@5"] += any(flags)
        total["MRR"] += 1 / (flags.index(True) + 1) if any(flags) else 0
        total["precision@5"] += sum(flags) / 5
        total["recall@5"] += sum(flags) / min(gold, 5) if gold else 0
        ok = norm(expect) in norm(r["answer"])
        total["correctness"] += ok
        src = r["sources"]
        total["citation_precision"] += sum(map(relevant, src)) / len(src) if src else 0
        context = " ".join(s["text"] + s["section"] for s in src)
        total["numeric_groundedness"] += bool(src) and numbers(r["answer"]) <= numbers(context)
        if "--judge" in sys.argv and src:
            verdict = llm("Is every claim in ANSWER supported by CONTEXT, for the same product and condition? "
                          f"Reply YES or NO.\nCONTEXT:\n{context}\nANSWER:\n{r['answer']}")
            total["faithfulness"] += verdict.upper().startswith("YES")
            total["judged"] += 1
    print("PASS" if ok else "FAIL", q, "->", r["answer"][:80].replace("\n", " "))
    time.sleep(float(os.getenv("EVAL_DELAY", "0")))

answerable = sum(c[1] is not None for c in CASES)
print(f"\nbackend={index.backend} modes={dict(modes)}")
for name in ("hit@5", "MRR", "precision@5", "recall@5", "correctness", "citation_precision", "numeric_groundedness"):
    print(f"{name}={total[name] / answerable:.2f}")
print(f"abstention={total['abstention'] / (len(CASES) - answerable):.2f}")
if total["judged"]:
    print(f"faithfulness={total['faithfulness'] / total['judged']:.2f} (LLM judged, {total['judged']} answers)")