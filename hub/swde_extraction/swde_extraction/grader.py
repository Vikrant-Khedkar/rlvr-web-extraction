import json, math, os, re, sys, unicodedata

MAX_VALUES = 20
EXTRA_KEY_PENALTY = 0.1
MIN_WEIGHT = 0.1
SET = {"author", "director", "genre", "cuisine", "phone"}
COMPOSITE = {"address"}
SET_SEP = re.compile(r"\s*[,;/|]\s*")
TOKEN = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]+")
NONSTR = "\x00"
IDF_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "grader_idf.json")
_IDF = None


def fold(s):
    s = unicodedata.normalize("NFKD", str(s))
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


def canon_num(t):
    t = t.replace(",", "")
    if "." in t:
        t = t.rstrip("0").rstrip(".")
    return t.lstrip("0") or "0"


def tok_list(s):
    return [canon_num(t) if t[0].isdigit() else t for t in TOKEN.findall(fold(s))]


def toks(s):
    return set(tok_list(s))


def nums(s):
    return [t for t in tok_list(s) if t[0].isdigit()]


def norm(s):
    return " ".join(tok_list(s)) or str(s).strip()


def idf():
    global _IDF
    if _IDF is None:
        with open(IDF_PATH) as f:
            _IDF = json.load(f)
    return _IDF


def weight(field, t):
    table = idf().get(field)
    if table is None:
        return 1.0
    return max(table["w"].get(t, table["unseen"]), MIN_WEIGHT)


def wf1(field, p, g):
    a, b = toks(p), toks(g)
    inter = sum(weight(field, t) for t in a & b)
    if not inter:
        return 0.0
    prec = inter / sum(weight(field, t) for t in a)
    rec = inter / sum(weight(field, t) for t in b)
    return 2 * prec * rec / (prec + rec)


def contiguous(small, big):
    n = len(small)
    return any(big[i:i + n] == small for i in range(len(big) - n + 1))


def numbers_ok(p, g):
    np_, ng = nums(p), nums(g)
    if not ng or np_ == ng:
        return True
    # a partial value may drop numbers only if it still names something in words
    return bool(np_) and any(not t[0].isdigit() for t in tok_list(p)) and contiguous(np_, ng)


def pair(field, p, g):
    return wf1(field, p, g) if numbers_ok(p, g) else 0.0


def clusters(values):
    vals = [v for v in dict.fromkeys(values) if toks(v)]
    parent = list(range(len(vals)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    ts = [toks(v) for v in vals]
    for i in range(len(vals)):
        for j in range(i + 1, len(vals)):
            if ts[i] <= ts[j] or ts[j] <= ts[i]:
                parent[find(i)] = find(j)
    out = {}
    for i, v in enumerate(vals):
        out.setdefault(find(i), []).append(v)
    return list(out.values())


def split_set(values):
    return [s for v in values for s in SET_SEP.split(v) if s.strip()]


def prepare(pred, gold, field):
    if field in SET:
        pred, gold = split_set(pred), split_set(gold)
    pred = list({norm(p): p for p in pred if str(p).strip()}.values())
    if any(toks(g) for g in gold):
        holders = {str(g).strip() for g in gold if not toks(g)}
        pred = [p for p in pred if toks(p) or str(p).strip() not in holders]
    return pred, gold


def placeholder_case(pred, gold):
    if any(toks(g) for g in gold):
        return None
    holders = {str(g).strip() for g in gold}
    return 1.0 if all(str(p).strip() in holders for p in pred) else 0.0


def field_score(pred, gold, field=None):
    pred, gold = prepare(pred, gold, field)
    ph = placeholder_case(pred, gold)
    if ph is not None:
        return ph
    if not pred or len(pred) > MAX_VALUES:
        return 0.0
    gold = [g for g in gold if toks(g)]
    if field in COMPOSITE:
        P, G = " ".join(pred), " ".join(gold)
        return wf1(field, P, G) if set(nums(P)) == set(nums(G)) else 0.0
    if field not in SET:
        return sum(max(pair(field, p, g) for g in gold) for p in pred) / len(pred)
    pc, gc = clusters(pred), clusters(gold)
    n_pred = len(pc) + sum(1 for p in pred if not toks(p))
    cand = sorted(((max(pair(field, p, g) for p in pcl for g in gcl), i, j) for i, pcl in enumerate(pc) for j, gcl in enumerate(gc)), reverse=True)
    used_p, used_g, total = set(), set(), 0.0
    for sc, i, j in cand:
        if sc > 0 and i not in used_p and j not in used_g:
            used_p.add(i); used_g.add(j); total += sc
    precision, recall = total / n_pred, total / len(gc)
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def field_exact(pred, gold, field=None):
    pred, gold = prepare(pred, gold, field)
    ph = placeholder_case(pred, gold)
    if ph is not None:
        return ph
    if not pred or len(pred) > MAX_VALUES:
        return 0.0
    gold = [g for g in gold if toks(g)]
    if field in COMPOSITE:
        P, G = " ".join(pred), " ".join(gold)
        return float(toks(P) == toks(G) and set(nums(P)) == set(nums(G)))
    pn, gn = [norm(p) for p in pred], {norm(g) for g in gold}
    prec = sum(p in gn for p in pn) / len(pn)
    cl = clusters(gold) if field in SET else [gold]
    rec = sum(any(norm(g) in pn for g in c) for c in cl) / len(cl)
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)


def strip_answer(text):
    if "<think>" in text and "</think>" not in text:
        return None
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.S)
    return m.group(1) if m else text


def parse(text):
    body = strip_answer(text or "")
    if body is None:
        return None, "unclosed_think"
    try:
        obj = json.loads(body)
    except (ValueError, RecursionError):
        return None, "invalid_json"
    if not isinstance(obj, dict):
        return None, "not_object"
    return obj, "ok"


def as_list(v):
    if v is None:
        return []
    if isinstance(v, dict):
        return [NONSTR]
    if isinstance(v, list):
        return [NONSTR if isinstance(x, (dict, list)) else str(x) for x in v if x is not None and str(x).strip()]
    s = str(v).strip()
    return [s] if s else []


STRICT = os.environ.get("GRADER_STRICT") == "1"


def well_typed(v):
    return isinstance(v, list) and all(isinstance(x, str) for x in v)


def score(text, gold, schema, strict=None):
    strict = STRICT if strict is None else strict
    obj, status = parse(text)
    if obj is None or not schema:
        return {"reward": 0.0, "exact": 0.0, "status": status if obj is None else "empty_schema", "fields": {}, "format_ok": 0.0}
    fields, exact, typed = {}, {}, 0
    for k in schema:
        ok = well_typed(obj.get(k))
        typed += ok
        p = as_list(obj.get(k))
        fields[k] = field_score(p, gold.get(k, []), k) if ok or not strict else 0.0
        exact[k] = field_exact(p, gold.get(k, []), k) if ok or not strict else 0.0
    extra = len(set(obj) - set(schema))
    base = sum(fields.values()) / len(schema)
    return {
        "reward": max(0.0, base - EXTRA_KEY_PENALTY * extra),
        "exact": sum(exact.values()) / len(schema),
        "status": status if not extra else "extra_keys",
        "fields": fields,
        "format_ok": typed / len(schema),
    }


def reward_fn(completions, gold, schema, **_):
    out = []
    for c, g, s in zip(completions, gold, schema):
        text = c[-1]["content"] if isinstance(c, list) else c
        g = json.loads(g) if isinstance(g, str) else g
        s = json.loads(s) if isinstance(s, str) else s
        out.append(score(text or "", g, s)["reward"])
    return out


def build_idf(train_path, out_path=IDF_PATH):
    docs = {}
    for line in open(train_path):
        r = json.loads(line)
        for k, vs in r["gold"].items():
            vs = split_set(vs) if k in SET else vs
            docs.setdefault(k, []).extend(toks(v) for v in vs if toks(v))
    table = {}
    for k, ds in docs.items():
        df = {}
        for d in ds:
            for t in d:
                df[t] = df.get(t, 0) + 1
        n = len(ds)
        table[k] = {"n": n, "unseen": math.log(n + 1), "w": {t: round(math.log((n + 1) / (c + 1)), 4) for t, c in df.items()}}
    with open(out_path, "w") as f:
        json.dump(table, f)
    return table


if __name__ == "__main__" and sys.argv[1:2] == ["build-idf"]:
    t = build_idf(sys.argv[2])
    print({k: v["n"] for k, v in t.items()})
