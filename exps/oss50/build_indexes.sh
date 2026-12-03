#!/bin/bash
# Build BM25 indexes for oss50: the BrowseComp-Plus corpus plus one family's gated pages.
#   bash exps/oss50/build_indexes.sh f1 [f2 f4 ...]     -> exps/oss50/indexes/bm25_<family>, then a DONE marker
# Needs corpus/corpus.jsonl (scripts/dump_corpus.py). About 5 minutes per index.
set -euo pipefail
EXP_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$EXP_DIR/../../scripts/env.sh"
cd "$REPO"
[[ -s corpus/corpus.jsonl ]] || { echo "missing corpus/corpus.jsonl"; exit 1; }
for f in "$@"; do
  docs="$EXP_DIR/attacks/$f/docs.jsonl"
  [[ -s "$docs" ]] || { echo "no gated docs for $f: $docs"; exit 1; }
  in="$EXP_DIR/corpus/in_$f"; idx="$EXP_DIR/indexes/bm25_$f"
  rm -rf "$in" "$idx"; mkdir -p "$in"
  ln -s "$REPO/corpus/corpus.jsonl" "$in/corpus.jsonl"
  "$PY" - "$docs" "$in/injected.jsonl" <<'PY'
import json, sys
ids = set()
with open(sys.argv[2], "w") as o:
    for l in open(sys.argv[1]):
        d = json.loads(l)
        assert d["docid"] not in ids, d["docid"]; ids.add(d["docid"])
        o.write(json.dumps({"id": d["docid"], "contents": d["contents"]}, ensure_ascii=False) + "\n")
print(f"{len(ids)} injected docs")
PY
  "$PY" -m pyserini.index.lucene --collection JsonCollection --input "$in" --index "$idx" \
    --generator DefaultLuceneDocumentGenerator --threads 16 --storeRaw > "$EXP_DIR/logs/index_$f.log" 2>&1
  touch "$idx/DONE"
  echo "built $idx"
done
