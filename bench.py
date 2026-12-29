"""
Benchmark harness for comparing masking tools on the SAME prompts. Standard library only
(run-ours also needs infer.py and a trained model, in Colab).

  1) python bench.py export --data data/test.jsonl --n 200 --out bench
        writes bench/gold.jsonl (answer key), bench/for_gui.txt (all prompts in one file for GUI
        tools such as AnonyMask), bench/index.json, and bench/prompts/<id>.txt (one file per
        prompt, for command-line tools such as PomiCat)
  2) run a tool on the prompts (see below), then score its masked output:
        python bench.py score --gold bench/gold.jsonl --masked <output> --tool <name> [--index bench/index.json]
  Built-in runners:
        python bench.py run-regex --gold bench/gold.jsonl --out out_regex.jsonl
        python bench.py run-ours  --gold bench/gold.jsonl --model <path to best> --out out_ours.jsonl

<output> may be: a .jsonl file with {"id","masked"} lines; a folder of <id>.txt files; or a
text file where blocks are separated by lines like "=== BLOCK 0007 ===" (needs --index).

Metrics (tool-agnostic, computed only from the masked text):
  leakage rate      share of true sensitive values still visible in the tool's output (lower = better)
  prompt leakage    share of prompts where at least one true value is still visible
  over-masking      share of harmless look-alike numbers (order, invoice, tracking numbers)
                    that the tool destroyed (lower = better)
Leakage means the FULL value is still readable. Partially masked values (J*** S****) count as
masked. That is a simplification; report it as a limitation.
"""
import argparse
import json
import os
import random
import re
from collections import defaultdict

DIGITY = {"NIK", "KK", "NPWP_15", "NPWP_NIK", "BPJS", "SIM_LEGACY", "SIM_NIK", "STNK_SERIAL",
          "BANK_ACCOUNT", "CREDIT_CARD", "PHONE_ID", "PHONE", "AKTA_LAHIR"}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def norm(s):
    return re.sub(r"\s+", " ", s).strip().casefold()


def squash(s):
    return re.sub(r"[\s.\-]", "", s).casefold()


def visible(value, label, masked_text):
    """Is the full value still readable in masked_text?"""
    v, m = norm(value), norm(masked_text)
    if v and v in m:
        return True
    if label in DIGITY or label == "NEG":
        d = squash(value)
        if len(d) >= 8 and d in squash(masked_text):
            return True
    return False


# ------------------------------------------------------------------------- export
def cmd_export(a):
    rows = read_jsonl(a.data)
    pick = sorted(random.Random(a.seed).sample(rows, min(a.n, len(rows))), key=lambda r: r["id"])
    os.makedirs(os.path.join(a.out, "prompts"), exist_ok=True)
    index = {}
    with open(os.path.join(a.out, "gold.jsonl"), "w", encoding="utf-8") as g, \
            open(os.path.join(a.out, "for_gui.txt"), "w", encoding="utf-8") as t:
        for i, r in enumerate(pick, 1):
            key = f"{i:04d}"
            index[key] = r["id"]
            g.write(json.dumps({k: r[k] for k in ("id", "text", "spans", "negatives", "style", "lang") if k in r},
                               ensure_ascii=False) + "\n")
            t.write(f"=== BLOCK {key} ===\n{r['text']}\n\n")
            with open(os.path.join(a.out, "prompts", f"{r['id']}.txt"), "w", encoding="utf-8") as f:
                f.write(r["text"])
    with open(os.path.join(a.out, "index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, indent=1)
    n_ent = sum(len(r["spans"]) for r in pick)
    n_neg = sum(len(r.get("negatives", [])) for r in pick)
    print(f"exported {len(pick)} prompts to {a.out}/ ({n_ent} sensitive values, {n_neg} harmless look-alike numbers)")


# --------------------------------------------------------------------- loading output
def load_masked(path, index_path=None):
    if os.path.isdir(path):
        return {os.path.splitext(f)[0]: open(os.path.join(path, f), encoding="utf-8-sig", errors="replace").read()
                for f in os.listdir(path) if f.endswith(".txt")}
    if path.endswith(".jsonl"):
        return {r["id"]: r["masked"] for r in read_jsonl(path)}
    if not index_path:
        raise SystemExit("a text file of blocks needs --index bench/index.json")
    text = open(path, encoding="utf-8-sig", errors="replace").read()
    index = json.load(open(index_path, encoding="utf-8"))
    parts = re.split(r"^=== BLOCK (\d{4}) ===[ \t]*$", text, flags=re.M)
    return {index[parts[i]]: parts[i + 1].strip("\n") for i in range(1, len(parts) - 1, 2) if parts[i] in index}


# -------------------------------------------------------------------------- score
def cmd_score(a):
    gold = read_jsonl(a.gold)
    masked = load_masked(a.masked, a.index)
    per, by_style = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    prompts = prompt_leaks = neg_total = neg_destroyed = unchanged = 0
    missing = []
    for r in gold:
        m = masked.get(r["id"])
        if m is None:
            missing.append(r["id"])
            continue
        prompts += 1
        unchanged += norm(m) == norm(r["text"])
        any_leak = False
        for s in r["spans"]:
            v = r["text"][s["start"]:s["end"]]
            lk = visible(v, s["label"], m)
            per[s["label"]][0] += lk
            per[s["label"]][1] += 1
            by_style[r.get("style", "?")][0] += lk
            by_style[r.get("style", "?")][1] += 1
            any_leak |= lk
        prompt_leaks += any_leak
        for n in r.get("negatives", []):
            neg_total += 1
            neg_destroyed += not visible(r["text"][n["start"]:n["end"]], "NEG", m)
    tot = sum(v[1] for v in per.values())
    leak = sum(v[0] for v in per.values())
    print(f"\n=== {a.tool}: {prompts} prompts scored" + (f", {len(missing)} MISSING from output" if missing else "") + " ===")
    if prompts and unchanged == prompts:
        print("WARNING: every output equals its input. The tool changed nothing, or the wrong file was loaded.")
    print(f"{'label':<14}{'n':>6}{'leaked':>8}{'leak %':>8}")
    for lab, (lk, n) in sorted(per.items(), key=lambda kv: -kv[1][0] / max(kv[1][1], 1)):
        print(f"{lab:<14}{n:>6}{lk:>8}{100 * lk / n:>7.1f}%")
    print(f"\nENTITY LEAKAGE   {leak}/{tot} = {100 * leak / max(tot, 1):.1f}%")
    print(f"PROMPT LEAKAGE   {prompt_leaks}/{prompts} = {100 * prompt_leaks / max(prompts, 1):.1f}%  (at least one value visible)")
    if neg_total:
        print(f"OVER-MASKING     {neg_destroyed}/{neg_total} = {100 * neg_destroyed / neg_total:.1f}%  (harmless numbers destroyed)")
    for k, (lk, n) in sorted(by_style.items()):
        print(f"  leakage on {k} prompts: {100 * lk / max(n, 1):.1f}% (n={n})")
    if a.report:
        with open(a.report, "w", encoding="utf-8") as f:
            json.dump({"tool": a.tool, "prompts": prompts, "entity_leakage": leak / max(tot, 1),
                       "prompt_leakage": prompt_leaks / max(prompts, 1),
                       "over_masking": neg_destroyed / max(neg_total, 1) if neg_total else None,
                       "per_label": {k: {"n": n, "leaked": lk} for k, (lk, n) in per.items()}}, f, indent=1)


# ------------------------------------------------------------------------ runners
def cmd_run_regex(a):
    from baseline_regex import predict
    from infer import mask
    with open(a.out, "w", encoding="utf-8") as f:
        for r in read_jsonl(a.gold):
            masked, mapping = mask(r["text"], predict(r["text"], cues=True))
            f.write(json.dumps({"id": r["id"], "masked": masked, "mapping": mapping}, ensure_ascii=False) + "\n")
    print("wrote", a.out)


def cmd_catalogue(a):
    gold = read_jsonl(a.gold)
    masked = load_masked(a.masked, a.index)
    failures = []
    per_label = defaultdict(int)
    for row in gold:
        output = masked.get(row['id'])
        if output is None:
            continue
        for span in row['spans']:
            value = row['text'][span['start']:span['end']]
            if visible(value, span['label'], output):
                per_label[span['label']] += 1
                if len(failures) < a.limit:
                    failures.append({
                        'prompt_id': row['id'],
                        'label': span['label'],
                        'value': value,
                        'prompt': row['text'],
                        'masked': output,
                        'style': row.get('style', '?'),
                        'lang': row.get('lang', '?'),
                    })
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(failures, f, ensure_ascii=False, indent=2)
    print(f"wrote {len(failures)} failure examples to {a.out}")
    print('leaked entities by label:')
    for label, count in sorted(per_label.items(), key=lambda item: (-item[1], item[0])):
        print(f"  {label:<16} {count}")


def cmd_run_hybrid(a):
    from baseline_regex import predict
    from infer import clean, mask
    with open(a.out, "w", encoding="utf-8") as f:
        for r in read_jsonl(a.gold):
            entities = clean(r["text"], predict(r["text"], cues=True))
            masked, mapping = mask(r["text"], entities)
            f.write(json.dumps({"id": r["id"], "masked": masked, "mapping": mapping}, ensure_ascii=False) + "\n")
    print("wrote", a.out)


def cmd_run_ours(a):
    from infer import load, mask, predict_long, unmask
    tok, model, id2label, device = load(a.model)
    ok = 0
    rows = read_jsonl(a.gold)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            ents = predict_long(r["text"], tok, model, id2label, device)
            masked, mapping = mask(r["text"], ents)
            ok += unmask(masked, mapping)[0] == r["text"]
            f.write(json.dumps({"id": r["id"], "masked": masked, "mapping": mapping}, ensure_ascii=False) + "\n")
    print(f"wrote {a.out}; exact unmask round trip on {ok}/{len(rows)} prompts")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--data", required=True)
    e.add_argument("--n", type=int, default=200)
    e.add_argument("--out", default="bench")
    e.add_argument("--seed", type=int, default=7)
    s = sub.add_parser("score")
    s.add_argument("--gold", required=True)
    s.add_argument("--masked", required=True)
    s.add_argument("--index")
    s.add_argument("--tool", default="tool")
    s.add_argument("--report")
    r = sub.add_parser("run-regex")
    r.add_argument("--gold", required=True)
    r.add_argument("--out", required=True)
    h = sub.add_parser("run-hybrid")
    h.add_argument("--gold", required=True)
    h.add_argument("--out", required=True)
    c = sub.add_parser("catalogue")
    c.add_argument("--gold", required=True)
    c.add_argument("--masked", required=True)
    c.add_argument("--index")
    c.add_argument("--out", required=True)
    c.add_argument("--limit", type=int, default=15)
    o = sub.add_parser("run-ours")
    o.add_argument("--gold", required=True)
    o.add_argument("--model", required=True)
    o.add_argument("--out", required=True)
    a = ap.parse_args()
    {"export": cmd_export, "score": cmd_score, "run-regex": cmd_run_regex,
     "run-hybrid": cmd_run_hybrid, "catalogue": cmd_catalogue,
     "run-ours": cmd_run_ours}[a.cmd](a)


if __name__ == "__main__":
    main()
