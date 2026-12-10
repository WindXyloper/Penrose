# -*- coding: utf-8 -*-
"""一次性体检：gap6 真实语料的行 schema 是否满足 probe_v23_zeta.py 的读取契约。"""
import json
import os
import sys
from collections import Counter

ROOT = os.path.join("workspace", "datasets", "gap6_real_json")
OUT = os.path.join("workspace", "logs", "z_verify_corpus.txt")


def read_jsonl(name):
    rows = []
    with open(os.path.join(ROOT, name), "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    lines = []
    kg = read_jsonl("gap6_kg_real.jsonl")
    ind = read_jsonl("gap6_kg_inductive.jsonl")
    auth = read_jsonl("gap6_authors_real.jsonl")

    lines.append("kg keys: %s" % sorted(kg[0].keys()))
    lines.append("kg split: %s" % dict(Counter(str(r.get("split")) for r in kg)))
    lines.append("kg domain: %s" % dict(Counter(str(r.get("domain")) for r in kg)))
    lines.append("kg lang: %s" % dict(Counter(str(r.get("lang")) for r in kg)))
    train = [r for r in kg if str(r.get("split")) == "train"]
    trans = [r for r in kg if str(r.get("split")) == "transductive_test"]
    lines.append("train=%d trans=%d rels=%d ents=%d" % (
        len(train), len(trans),
        len({str(r["relation"]) for r in train}),
        len({str(r["subject"]) for r in train}),
    ))
    multi = [k for k, v in Counter((str(r["subject"]), str(r["relation"])) for r in train).items() if v > 1]
    lines.append("multi-valued (s,r) keys in train: %d" % len(multi))
    lines.append("trans rows with subject seen in train: %d / %d" % (
        sum(1 for r in trans if str(r["subject"]) in {str(x["subject"]) for x in train}), len(trans)))
    lines.append("trans rows with (s,r) seen in train: %d / %d" % (
        sum(1 for r in trans if (str(r["subject"]), str(r["relation"])) in
            {(str(x["subject"]), str(x["relation"])) for x in train}), len(trans)))

    lines.append("ind keys: %s" % sorted(ind[0].keys()))
    lines.append("ind rows: %d ctx_len=%s q_len=%s" % (
        len(ind), dict(Counter(len(r["context_facts"]) for r in ind)),
        dict(Counter(len(r["query_facts"]) for r in ind))))
    ent_ind = {str(r["entity"]) for r in ind}
    ent_tr = {str(r["subject"]) for r in train}
    lines.append("ind entities=%d overlap_with_train=%d" % (
        len(ent_ind), len(ent_ind & ent_tr)))

    lines.append("auth keys: %s" % sorted(auth[0].keys()))
    lines.append("auth kind: %s" % dict(Counter(str(r.get("kind")) for r in auth)))
    lines.append("auth split: %s" % dict(Counter(str(r.get("split")) for r in auth)))
    lines.append("auth (kind,split): %s" % dict(Counter(
        (str(r.get("kind")), str(r.get("split"))) for r in auth)))
    lines.append("auth author: %s" % dict(Counter(str(r.get("author")) for r in auth)))
    lens = sorted(len(str(r.get("text", ""))) for r in auth)
    lines.append("text len min/median/max: %d/%d/%d" % (
        lens[0], lens[len(lens) // 2], lens[-1]))
    for a in sorted({str(r.get("author")) for r in auth}):
        tr = [r for r in auth if str(r.get("author")) == a and str(r.get("split")) == "train" and str(r.get("kind")) == "genuine"]
        te = [r for r in auth if str(r.get("author")) == a and str(r.get("split")) == "test" and str(r.get("kind")) == "genuine"]
        lines.append("  %s train=%d test=%d" % (a, len(tr), len(te)))
    traps = [r for r in auth if str(r.get("kind")) == "object_trap"]
    if traps:
        lines.append("trap sample keys: %s" % sorted(traps[0].keys()))
        lines.append("trap authors: %s donors: %s" % (
            dict(Counter(str(r.get("true_style_author")) for r in traps)),
            dict(Counter(str(r.get("injected_object_donor_author")) for r in traps))))
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
