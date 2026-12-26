"""python evaluate.py [--judge]  -> prints metrics and writes eval_report.json"""
import json, math, os, sys, time
from collections import Counter
from rag import Index, answer, llm, squash

def is_relevant(case, c):
    """Relevance judgment: right file, right section (or its FAQ restatement), contains the expected text."""
    label = "FAQ" if c["section"].startswith("FAQ") else c["section"].split()[-1]
    return (c["file"].startswith(case["file"]) and label in (case["section"], "FAQ")
            and squash(case["expect"]) in squash(c["text"]))

def main(judge=False):
    index, rows, total, count = Index(), [], Counter(), Counter()
    def add(name, value):
        total[name] += value
        count[name] += 1
    for case in json.load(open("eval_set.json")):
        r = answer(index, case["question"])
        row = {**case, "status": r["status"], "mode": r["mode"], "answer": r["answer"],
               "retrieved": [h["chunk_id"] for h in r["hits"]]}
        if not case["file"]:
            row["passed"] = r["status"] != "answered"
            add("abstention_accuracy", row["passed"])
        else:
            flags = [is_relevant(case, h) for h in r["hits"]]
            gold = [c for c in index.chunks if is_relevant(case, c)]
            row["gold_chunks"] = [c["chunk_id"] for c in gold]
            row["gold_pages"] = sorted({c["page"] for c in gold})
            ideal = sum(1 / math.log2(i + 2) for i in range(min(len(gold), 5)))
            add("hit@5", any(flags))
            add("mrr", 1 / (flags.index(True) + 1) if any(flags) else 0)
            add("precision@5", sum(flags) / 5)
            add("recall@5", sum(flags) / len(gold) if gold else 0)
            add("ndcg@5", sum(f / math.log2(i + 2) for i, f in enumerate(flags)) / ideal if ideal else 0)
            row["passed"] = r["status"] == "answered" and squash(case["expect"]) in squash(r["answer"])
            add("answer_correctness", row["passed"])
            cited = [is_relevant(case, s) for s in r["sources"]]
            add("citation_precision", sum(cited) / len(cited) if cited else 0)
            add("citation_recall", any(cited))  # at least one gold passage cited
            if judge and r["sources"]:
                context = "\n".join(s["text"] for s in r["sources"])
                try:
                    v = json.loads(llm('Judge strictly. Return JSON {"faithful": bool, "relevant": bool}. '
                                       "faithful: every claim in ANSWER is supported by CONTEXT. "
                                       "relevant: ANSWER addresses QUESTION.\n"
                                       f"QUESTION: {case['question']}\nCONTEXT: {context}\nANSWER: {r['answer']}"))
                    add("faithfulness_llm_judge", bool(v["faithful"]))
                    add("relevancy_llm_judge", bool(v["relevant"]))
                except Exception as e:
                    row["judge_error"] = type(e).__name__
        rows.append(row)
        time.sleep(float(os.getenv("EVAL_DELAY", "0")))
    failed = [r for r in rows if not r["passed"]]
    errors = Counter("answered_unsupported" if not r["file"] else
                     "retrieval_miss" if not set(r["retrieved"]) & set(r["gold_chunks"]) else
                     "false_abstention" if r["status"] != "answered" else "wrong_answer" for r in failed)
    report = {"backend": index.backend, "modes": Counter(r["mode"] for r in rows), "total": len(rows),
              "answerable": sum(bool(r["file"]) for r in rows), "unanswerable": sum(not r["file"] for r in rows),
              "metrics": {k: round(total[k] / count[k], 2) for k in count},
              "error_analysis": errors, "failed": failed, "results": rows}
    json.dump(report, open("eval_report.json", "w"), indent=1)
    print(json.dumps({k: report[k] for k in ("backend", "modes", "total", "answerable", "metrics", "error_analysis")}, indent=1))
    for r in failed:
        print("FAIL", r["question"], "->", r["status"])

if __name__ == "__main__":
    main("--judge" in sys.argv)
