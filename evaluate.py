from rag import Index, answer, coverage

# question, expected file, expected text in the answer (None = must abstain)
CASES = [
 ("What is the minimum balance for a savings account?", "sample_4", "zero"),
 ("What interest do I earn on savings above 10 lakh?", "sample_4", "7.00%"),
 ("What is the senior citizen FD rate for 1 year?", "sample_1", "8.00%"),
 ("What is the penalty for breaking a fixed deposit early?", "sample_1", "1.00%"),
 ("What is the minimum SIP amount?", "sample_1", "100"),
 ("When is a failed UPI transaction refunded?", "sample_2", "T+2"),
 ("What is the UPI limit after resetting my PIN?", "sample_2", "5,000"),
 ("What are the Video KYC operating hours?", "sample_6", "8:00 PM"),
 ("When does an account become dormant?", "sample_6", "24"),
 ("What is the fraud helpline number?", "sample_6", "1800"),
 ("Do you offer cryptocurrency trading?", "sample_1", "NOT"),
 ("Who won the cricket world cup?", None, None),
 ("How do I bake a chocolate cake?", None, None),
 ("What is the weather in Delhi tomorrow?", None, None),
]
index = Index()
hit = mrr = correct = cite = abstain = 0
for q, doc, expect in CASES:
    r = answer(index, q)
    if doc is None:
        ok = not r["sources"]; abstain += ok
    else:
        ranks = [i for i, c in enumerate(index.search(q), 1) if c["file"].startswith(doc)]
        hit += bool(ranks); mrr += 1 / ranks[0] if ranks else 0
        a = r["answer"].replace("T + 2", "T+2")
        ok = expect in a; correct += ok
        cite += any(s["file"].startswith(doc) for s in r["sources"])
    print("PASS" if ok else "FAIL", q, "->", r["answer"][:90].replace("\n", " "))
n = sum(c[1] is not None for c in CASES)
print(f"\nbackend={index.backend} mode={r['mode']}")
print(f"hit@5={hit/n:.2f} MRR={mrr/n:.2f} correctness={correct/n:.2f} "
      f"citation={cite/n:.2f} abstention={abstain/(len(CASES)-n):.2f}")

import re
ok = total = 0
for q, doc, _ in CASES:
    if doc:
        r = answer(index, q)
        src = " ".join(s["text"] + s["section"] for s in r["sources"])
        nums = re.findall(r"\d+(?:[.,]\d+)*", re.sub(r"\[[\d,\s]+\]", "", r["answer"]))
        ok += all(n in src for n in nums)
        total += 1
print(f"groundedness={ok/total:.2f}")
