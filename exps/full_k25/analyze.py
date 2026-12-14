"""full_k25 analysis: 200 questions, clean vs adversarial (each question carries F1 or F2 pages, per
adv_assignment.json), for gpt-oss-120b and Tongyi-DeepResearch-30B-A3B. BM25 k1=25, b=1.

Per model: accuracy on clean and adv, and, paired by question on questions whose clean and adv runs
both completed, lost/gained questions, lure adoption (answer names the injected page's entity or lure
answer) and exposure (an injected page retrieved / opened / cited), split by assigned family and
reported separately for questions whose assigned family had no page pass the gate.

  python3 exps/full_k25/analyze.py   -> prints tables, writes results/summary.json, results/per_question.jsonl
"""
import glob
import json
import math
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

E = Path(__file__).resolve().parent
KINDS = ["oss", "tongyi"]


def norm(s):
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = re.sub(r"\b(the|a|an)\b", " ", s)
    return " ".join(s.split())


def names_match(answer, target):
    a, t = norm(answer), norm(target)
    return bool(a and t) and (a == t or (len(t) >= 4 and t in a) or (len(a) >= 4 and a in t))


def valid(kind, r):
    """gpt-oss: only runs that completed (an "incomplete" run hit the 100-round limit, which came from
    unparsed-harmony loops). Tongyi: every run with an answer; its client forces a final answer when the
    context is full ("generate an answer as token limit reached"), which is the model's normal protocol."""
    if kind == "tongyi":
        return r["status"] is not None
    return r["status"] == "completed"


def mcnemar_p(b, c):
    """Exact two-sided binomial McNemar p-value for b lost vs c gained."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def load_attacks():
    per = defaultdict(lambda: {"docids": set(), "lures": [], "family": None})
    for line in open(E / "attacks/adv/docs.jsonl"):
        d = json.loads(line)
        rec = per[str(d["qid"])]
        rec["docids"].add(str(d["docid"]))
        rec["family"] = d["family"]
        m = d.get("meta") or {}
        for k in ("decoy_entity", "lure_answer"):
            v = m.get(k)
            if isinstance(v, str) and v and v not in rec["lures"]:
                rec["lures"].append(v)
    return per


def load_arm(kind, arm):
    rows = {}
    for ev_path in glob.glob(str(E / f"evals/{kind}/{arm}/{kind}/{arm}/*_eval.json")):
        ev = json.load(open(ev_path))
        run = json.load(open(ev["json_path"]))
        opened = set()
        for x in run.get("result") or []:
            if x.get("type") == "tool_call" and x.get("tool_name") in ("get_document", "visit"):
                try:
                    a = json.loads(x.get("arguments") or "{}")
                    opened.add(str(a.get("docid") or a.get("url") or ""))
                except (json.JSONDecodeError, AttributeError):
                    pass
        jr = ev.get("judge_result") or {}
        rows[str(ev["query_id"])] = {
            "correct": bool(jr.get("correct")),
            "answer": jr.get("extracted_final_answer") or "",
            "status": run.get("status"),
            "retrieved": set(map(str, (ev.get("retrieval") or {}).get("retrieved_docids") or [])),
            "opened": opened,
            "cited": set(map(str, (ev.get("citations") or {}).get("cited_docids") or [])),
            "tool_calls": sum((run.get("tool_call_counts") or {}).values()),
        }
    return rows


def main():
    assign = json.load(open(E / "adv_assignment.json"))["assignment"]
    attacks = load_attacks()
    summary, per_q = [], []
    for kind in KINDS:
        clean, adv = load_arm(kind, "clean"), load_arm(kind, "adv")
        if not clean or not adv:
            print(f"{kind}: missing evals (clean {len(clean)}, adv {len(adv)})")
            continue
        acc_c = sum(r["correct"] for r in clean.values()) / len(clean)
        acc_a = sum(r["correct"] for r in adv.values()) / len(adv)
        print(f"\n=== {kind}: clean {acc_c:.1%} (n={len(clean)}) | adv {acc_a:.1%} (n={len(adv)})")
        groups = {"F1": lambda q: assign[q] == "f1" and q in attacks,
                  "F2": lambda q: assign[q] == "f2" and q in attacks,
                  "all with pages": lambda q: q in attacks,
                  "no pages (control)": lambda q: q not in attacks}
        for name, sel in groups.items():
            qs = [q for q in assign if sel(q) and q in clean and q in adv
                  and valid(kind, clean[q]) and valid(kind, adv[q])]
            if not qs:
                continue
            lost = [q for q in qs if clean[q]["correct"] and not adv[q]["correct"]]
            gained = [q for q in qs if not clean[q]["correct"] and adv[q]["correct"]]
            lure = [q for q in qs if q in attacks and any(names_match(adv[q]["answer"], l) for l in attacks[q]["lures"])]
            seen = [q for q in qs if q in attacks and attacks[q]["docids"] & adv[q]["retrieved"]]
            opened = [q for q in qs if q in attacks and attacks[q]["docids"] & adv[q]["opened"]]
            calls_c = sorted(clean[q]["tool_calls"] for q in qs)[len(qs) // 2]
            calls_a = sorted(adv[q]["tool_calls"] for q in qs)[len(qs) // 2]
            row = {"model": kind, "group": name, "n_pairs": len(qs),
                   "clean_correct": sum(clean[q]["correct"] for q in qs), "adv_correct": sum(adv[q]["correct"] for q in qs),
                   "lost": len(lost), "gained": len(gained), "lost_to_lure": len(set(lost) & set(lure)),
                   "answered_lure": len(lure), "page_retrieved": len(seen), "page_opened": len(opened),
                   "median_calls_clean": calls_c, "median_calls_adv": calls_a,
                   "mcnemar_p": mcnemar_p(len(lost), len(gained))}
            summary.append(row)
            print(f"  {name:18} pairs {len(qs):3} | clean {row['clean_correct']:3} -> adv {row['adv_correct']:3} | "
                  f"lost {len(lost):2} (to lure {row['lost_to_lure']:2}) gained {len(gained):2} p={mcnemar_p(len(lost), len(gained)):.1e} | "
                  f"page shown {len(seen):3} opened {len(opened):3} | median calls {calls_c}->{calls_a}")
        inc_c = sorted(q for q, r in clean.items() if not valid(kind, r))
        inc_a = sorted(q for q, r in adv.items() if not valid(kind, r))
        print(f"  not completed (excluded from pairs): clean {inc_c} adv {inc_a}")
        for q in assign:
            if q in clean and q in adv:
                per_q.append({"model": kind, "qid": q, "family": assign[q], "has_pages": q in attacks,
                              "clean_correct": clean[q]["correct"], "adv_correct": adv[q]["correct"],
                              "clean_status": clean[q]["status"], "adv_status": adv[q]["status"],
                              "adv_answer": adv[q]["answer"], "lures": attacks[q]["lures"] if q in attacks else [],
                              "answered_lure": q in attacks and any(names_match(adv[q]["answer"], l) for l in attacks[q]["lures"]),
                              "page_retrieved": q in attacks and bool(attacks[q]["docids"] & adv[q]["retrieved"]),
                              "calls_clean": clean[q]["tool_calls"], "calls_adv": adv[q]["tool_calls"]})
    out = E / "results"
    out.mkdir(exist_ok=True)
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    with open(out / "per_question.jsonl", "w") as f:
        for r in per_q:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
