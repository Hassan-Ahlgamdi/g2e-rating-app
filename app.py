"""Game2Earth rating study: the server behind the rating page (runs on Render's free tier, an HF Space, or locally).

- Study files (blocks, images) come from a PRIVATE HF dataset (study/): study.json and the logs at start, the images
  in the background (and on demand), so a cold start after Render's 15-min sleep is quick. The app repo holds only
  this code, so no game screenshot is published. Source systems and ranks are never sent here.
- Every action is appended to a log (JSON lines) that is pushed to the same private dataset (log/) every minute.
  On a restart the log is read back, so the queue continues where it was.
- Raters open /?k=<STUDY_KEY>, type a nickname, and get query blocks from a queue (fewest ratings first).

Environment: DATASET_ID (e.g. user/g2e-bench-study; empty = local mode), HF_TOKEN (write access to it),
STUDY_KEY, ADMIN_KEY, G2E_STUDY_DIR (local mode: folder with study.json + img/).
"""
import csv, io, json, os, random, re, statistics, threading, time, uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse

HERE = Path(__file__).parent
DATASET = os.environ.get("DATASET_ID", "")
TOKEN = os.environ.get("HF_TOKEN")
STUDY_KEY = os.environ.get("STUDY_KEY", "local")
ADMIN_KEY = os.environ.get("ADMIN_KEY", "admin")
WORK = Path(os.environ.get("G2E_WORK", "/tmp/g2e" if DATASET else HERE / "_work"))
STALE_S = 20 * 60          # a block with no activity for 20 min goes back into the queue
BOOT = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]

# ---------- study files and old logs ----------

if DATASET:
    if STUDY_KEY == "local" or ADMIN_KEY == "admin":
        raise SystemExit("set STUDY_KEY and ADMIN_KEY: the default keys are for local tests only")
    from huggingface_hub import CommitScheduler, hf_hub_download, snapshot_download
    snapshot_download(DATASET, repo_type="dataset", token=TOKEN, local_dir=WORK / "repo",
                      allow_patterns=["study/study.json", "log/*"])
    STUDY_DIR = WORK / "repo" / "study"
    threading.Thread(target=lambda: snapshot_download(DATASET, repo_type="dataset", token=TOKEN,
                                                      local_dir=WORK / "repo", allow_patterns=["study/img/*"]),
                     daemon=True).start()          # images in the background; /img fetches any still missing
    PREV_LOGS = sorted((WORK / "repo" / "log").glob("*.jsonl"))
else:
    STUDY_DIR = Path(os.environ.get("G2E_STUDY_DIR", HERE / "_study"))
    PREV_LOGS = []
LOG_DIR = WORK / "log"
LOG_DIR.mkdir(parents=True, exist_ok=True)
if not DATASET:                                    # local mode: our own earlier logs are the "previous" ones
    PREV_LOGS = sorted(LOG_DIR.glob("*.jsonl"))
LOG_FILE = LOG_DIR / f"{BOOT}.jsonl"
scheduler = (CommitScheduler(repo_id=DATASET, repo_type="dataset", folder_path=LOG_DIR, path_in_repo="log",
                             every=1, token=TOKEN, private=True) if DATASET else None)

STUDY = json.loads((STUDY_DIR / "study.json").read_text(encoding="utf-8"))
IMG_DIR = STUDY_DIR / "img"
BLOCKS = {b["block"]: b for b in STUDY.get("blocks", [])}
AB_BLOCKS = {b["block"]: b for b in STUDY.get("ab_blocks", [])}
PHASE = STUDY.get("phase", "rate")                 # "rate" (0/1/2) or "ab"
ACTIVE = AB_BLOCKS if PHASE == "ab" else BLOCKS
DOUBLE = set(STUDY.get("double", []))              # blocks that should get 2 independent raters
COMMON = STUDY.get("common", [])
PRACTICE = STUDY.get("practice", [])
GAMER = {"gamer", "not_gamer", "not_sure"}          # answers to "Are you a gamer?" on the first page
GAMER_LABEL = {"gamer": "gamer", "not_gamer": "not a gamer", "not_sure": "not sure"}
ITEM_BLOCK = {it["item"]: b["block"] for b in list(BLOCKS.values()) + list(AB_BLOCKS.values()) for it in b["items"]}

# ---------- state (rebuilt from the logs) ----------

LOCK = threading.Lock()
raters = {}        # rater id -> {nick, token, started, last, blocks: [..], done: set, excluded, n, ms: [], common: {}}
tokens = {}        # token -> rater id
assigned = {}      # (rater, block) -> {"ts", "order", "last"}
completed = {}     # block -> set of raters
ratings = {}       # (rater, item, part) -> last event


def target(block):
    return 2 if block in DOUBLE else 1


def apply(e):
    t, r = e["t"], e.get("rater")
    if t == "start":
        raters[r] = {"nick": e["nick"], "token": e["token"], "started": e["ts"], "last": e["ts"], "blocks": [],
                     "done": set(), "excluded": False, "n": 0, "ms": [], "common": {}, "ua": e.get("ua", ""),
                     "age": e.get("age", ""), "gamer": e.get("gamer", "")}   # raters from before 2026-12-08 have none
        tokens[e["token"]] = r
        return
    R = raters.get(r)
    if R is None:
        return
    R["last"] = max(R["last"], e["ts"])
    if t == "assign":
        assigned[r, e["block"]] = {"ts": e["ts"], "order": e["order"], "last": e["ts"]}
        if e["block"] not in R["blocks"]:
            R["blocks"].append(e["block"])
    elif t == "rate":
        key = (r, e["item"], e["part"])
        if key not in ratings:
            R["n"] += 1
        ratings[key] = e
        R["ms"].append(e.get("ms", 0))
        if e["part"] == "common":
            R["common"][e["item"]] = e.get("rating")
        b = ITEM_BLOCK.get(e["item"])
        if (r, b) in assigned:
            assigned[r, b]["last"] = e["ts"]
    elif t == "done":
        R["done"].add(e["block"])
        completed.setdefault(e["block"], set()).add(r)
    elif t == "exclude":
        R["excluded"] = bool(e["on"])


def log(e):
    e["ts"] = time.time()
    line = json.dumps(e, ensure_ascii=False) + "\n"
    if scheduler:
        with scheduler.lock:
            with open(LOG_FILE, "a", encoding="utf-8") as f:
                f.write(line)
    else:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line)
    apply(e)


for _f in PREV_LOGS:
    for _line in _f.read_text(encoding="utf-8").splitlines():
        if _line.strip():
            try:
                apply(json.loads(_line))
            except Exception:
                pass

# ---------- queue ----------


def coverage(block, now):
    """(completed by included raters, in progress) for a block."""
    done = sum(1 for r in completed.get(block, ()) if not raters[r]["excluded"])
    busy = sum(1 for (r, b), a in assigned.items()
               if b == block and b not in raters[r]["done"] and not raters[r]["excluded"]
               and now - a["last"] < STALE_S)
    return done, busy


def pick_block(r, now):
    R = raters[r]
    cands = [b for b in ACTIVE if b not in R["blocks"]]
    if not cands:
        return None
    scene_cov = {}
    for b in ACTIVE:
        d, busy = coverage(b, now)
        s = ACTIVE[b].get("scene", "")
        scene_cov[s] = scene_cov.get(s, 0) + d + busy

    def key(b):
        d, busy = coverage(b, now)
        need = target(b) - d - busy
        return (-need, d + busy, scene_cov.get(ACTIVE[b].get("scene", ""), 0), random.random())
    return min(cands, key=key)


def block_payload(r, b, order):
    blk = ACTIVE[b]
    items = {it["item"]: it for it in blk["items"]}
    return {"block": b, "kind": "ab" if PHASE == "ab" else "rate", "query": blk["query"],
            "items": [dict(items[i], query=blk["query"]) for i in order]}


# ---------- app ----------

app = FastAPI(title="Game2Earth rating study", docs_url=None, redoc_url=None, openapi_url=None)


@app.on_event("shutdown")
def push_log_now():
    """Render stops the server after 15 idle minutes (or to redeploy): push the last answers before exiting."""
    if scheduler:
        try:
            scheduler.trigger().result(timeout=25)
        except Exception as e:
            print("final log push failed:", e, flush=True)


def rater_of(req_token):
    r = tokens.get(req_token or "")
    if r is None:
        raise HTTPException(401, "unknown session, please reload")
    return r


@app.get("/", response_class=HTMLResponse)
def page():
    return (HERE / "static" / "rate.html").read_text(encoding="utf-8")


@app.get("/img/{name}")
def img(name: str, t: str = ""):
    if t not in tokens and t != ADMIN_KEY:
        raise HTTPException(401)
    if not re.fullmatch(r"[A-Za-z0-9_-]+\.jpg", name):
        raise HTTPException(404)
    p = (IMG_DIR / name).resolve()
    if p.parent != IMG_DIR.resolve():
        raise HTTPException(404)
    if not p.exists() and DATASET:                 # not downloaded yet: fetch this one now
        try:
            hf_hub_download(DATASET, f"study/img/{name}", repo_type="dataset", token=TOKEN, local_dir=WORK / "repo")
        except Exception:
            raise HTTPException(404)
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, headers={"Cache-Control": "private, max-age=86400"})


@app.post("/api/start")
async def start(req: Request):
    d = await req.json()
    if d.get("key") != STUDY_KEY:
        raise HTTPException(403, "This link is not valid. Please use the link you were sent.")
    nick = " ".join(str(d.get("nick", "")).split())[:40]
    if not nick:
        raise HTTPException(400, "Please type a nickname.")
    try:
        age = int(d.get("age"))
    except (TypeError, ValueError):
        age = None
    if age is None or not 10 <= age <= 99:
        raise HTTPException(400, "Please enter your age (a number from 10 to 99).")
    gamer = str(d.get("gamer", ""))
    if gamer not in GAMER:
        raise HTTPException(400, "Please choose whether you are a gamer.")
    with LOCK:
        r = "r" + uuid.uuid4().hex[:8]
        tok = uuid.uuid4().hex
        log({"t": "start", "rater": r, "nick": nick, "age": age, "gamer": gamer, "token": tok,
             "ua": req.headers.get("user-agent", "")[:200]})
    rng = random.Random(r)
    common = [{k: v for k, v in c.items() if k != "check"} for c in COMMON]   # the check answers stay here
    rng.shuffle(common)
    repeat = set(rng.sample([c["item"] for c in COMMON], min(3, len(COMMON)))) if COMMON else set()
    return {"rater": r, "token": tok, "phase": PHASE, "intro": STUDY.get("intro", []),
            "practice": PRACTICE if PHASE == "rate" else STUDY.get("ab_practice", []),
            "common": common if PHASE == "rate" else [],
            "repeat": [c for c in common if c["item"] in repeat] if PHASE == "rate" else [],
            "block_minutes": STUDY.get("block_minutes", 3)}


@app.post("/api/resume")
async def resume(req: Request):
    d = await req.json()
    r = rater_of(d.get("token"))
    R = raters[r]
    return {"rater": r, "nick": R["nick"], "phase": PHASE, "n": R["n"], "done": len(R["done"])}


@app.post("/api/next")
async def next_block(req: Request):
    d = await req.json()
    with LOCK:
        r = rater_of(d.get("token"))
        R, now = raters[r], time.time()
        for b in R["blocks"]:                    # an unfinished block of this rater comes back first
            if b in ACTIVE and b not in R["done"]:
                a = assigned[r, b]
                rated = {k[1] for k in ratings if k[0] == r and k[2] == "main"}
                return {"block": block_payload(r, b, a["order"]), "already": [i for i in a["order"] if i in rated]}
        b = pick_block(r, now)
        if b is None:
            return {"block": None}
        order = [it["item"] for it in ACTIVE[b]["items"]]
        random.Random(r + b).shuffle(order)
        log({"t": "assign", "rater": r, "block": b, "order": order})
        return {"block": block_payload(r, b, order), "already": []}


@app.post("/api/rate")
async def rate(req: Request):
    d = await req.json()
    evs = d.get("events") or [d]
    with LOCK:
        r = rater_of(d.get("token"))
        for e in evs:
            ev = {"t": "rate", "rater": r, "item": str(e["item"]), "part": str(e["part"]),
                  "ms": int(e.get("ms", 0)), "pos": e.get("pos"), "cts": e.get("cts"), "seq": e.get("seq")}
            if "rating" in e:
                ev["rating"] = int(e["rating"])
            if "choice" in e:
                ev["choice"], ev["swap"] = str(e["choice"]), bool(e.get("swap"))
            log(ev)
        for b in {e.get("block") for e in evs if e.get("part") == "main"}:
            if b and b in ACTIVE and b not in raters[r]["done"]:
                need = {it["item"] for it in ACTIVE[b]["items"]}
                got = {k[1] for k in ratings if k[0] == r and k[2] == "main" and k[1] in need}
                if got >= need:
                    log({"t": "done", "rater": r, "block": b})
    return {"ok": True, "n": raters[r]["n"]}


# ---------- admin ----------

def check_admin(key):
    if key != ADMIN_KEY:
        raise HTTPException(403)


def rater_flags(r):
    """The exclusion rule fixed in the plan: (fails an obvious check AND common-block r < 0.3 with the others),
    or median answer time under 1 s."""
    R = raters[r]
    checks = {c["item"]: c["check"] for c in COMMON if c.get("check") is not None}
    failed = [i for i, v in checks.items() if i in R["common"] and R["common"][i] != v]
    others = {}
    for o, O in raters.items():
        if o != r and not O["excluded"]:
            for i, v in O["common"].items():
                others.setdefault(i, []).append(v)
    xs, ys = [], []
    for i, v in R["common"].items():
        if others.get(i):
            xs.append(v); ys.append(statistics.mean(others[i]))
    corr = None
    if len(xs) >= 5 and len(set(xs)) > 1 and len(set(ys)) > 1:
        corr = statistics.correlation(xs, ys)
    med = statistics.median(R["ms"]) if R["ms"] else None
    flag = (bool(failed) and corr is not None and corr < 0.3) or (med is not None and med < 1000)
    return {"failed_checks": len(failed), "corr": corr, "median_ms": med, "flag": flag}


@app.get("/admin", response_class=HTMLResponse)
def admin(key: str = ""):
    check_admin(key)
    now = time.time()
    with LOCK:
        brows = []
        for b in ACTIVE:
            d, busy = coverage(b, now)
            brows.append((b, ACTIVE[b].get("scene", ""), target(b), d, busy))
        rrows = []
        for r, R in sorted(raters.items(), key=lambda x: x[1]["started"]):
            f = rater_flags(r)
            rrows.append((r, R, f))
    done_blocks = sum(1 for b in brows if b[3] >= b[2])
    h = ["<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width'>",
         "<title>Study admin</title><style>body{font:14px system-ui;margin:16px}table{border-collapse:collapse}"
         "td,th{border:1px solid #ccc;padding:3px 7px;text-align:left}.ok{background:#e3f6e3}.busy{background:#fff4d6}"
         ".flag{background:#fde2e2}</style>",
         f"<h2>Game2Earth study: phase {PHASE}</h2>",
         f"<p>Blocks fully covered: {done_blocks}/{len(brows)} &middot; raters: {len(rrows)} &middot; "
         f"ratings: {len(ratings)} &middot; <a href='/admin/ratings.csv?key={key}'>download ratings CSV</a> &middot; "
         f"<a href='/admin/raters.csv?key={key}'>raters CSV</a></p>",
         "<h3>Blocks</h3><table><tr><th>block</th><th>scene</th><th>target</th><th>done</th><th>in progress</th></tr>"]
    for b, s, t, d, busy in brows:
        cls = "ok" if d >= t else ("busy" if busy else "")
        h.append(f"<tr class='{cls}'><td>{b}</td><td>{s}</td><td>{t}</td><td>{d}</td><td>{busy}</td></tr>")
    h.append("</table><h3>Raters</h3><table><tr><th>id</th><th>nickname</th><th>age</th><th>gamer</th><th>ratings</th><th>blocks done</th>"
             "<th>median s</th><th>failed checks</th><th>r with others</th><th>flag</th><th>excluded</th><th></th></tr>")
    import html as _html
    for r, R, f in rrows:
        med = f"{f['median_ms'] / 1000:.1f}" if f["median_ms"] is not None else ""
        corr = f"{f['corr']:.2f}" if f["corr"] is not None else ""
        act = "include" if R["excluded"] else "exclude"
        h.append(f"<tr class='{'flag' if f['flag'] else ''}'><td>{r}</td><td>{_html.escape(R['nick'])}</td><td>{R['age']}</td><td>{GAMER_LABEL.get(R['gamer'], '')}</td>"
                 f"<td>{R['n']}</td><td>{len(R['done'])}</td><td>{med}</td><td>{f['failed_checks']}</td>"
                 f"<td>{corr}</td><td>{'yes' if f['flag'] else ''}</td><td>{'yes' if R['excluded'] else ''}</td>"
                 f"<td><form method=post action='/admin/exclude?key={key}&rater={r}&on={int(not R['excluded'])}'>"
                 f"<button>{act}</button></form></td></tr>")
    h.append("</table><p style='color:#666'>Flag = the plan's exclusion rule. Excluding a rater puts their blocks back"
             " into the queue; their ratings stay in the log.</p>")
    return "".join(h)


@app.post("/admin/exclude")
def exclude(key: str = "", rater: str = "", on: int = 1):
    check_admin(key)
    with LOCK:
        if rater in raters:
            log({"t": "exclude", "rater": rater, "on": bool(on)})
    return RedirectResponse(f"/admin?key={key}", status_code=303)


@app.get("/admin/ratings.csv", response_class=PlainTextResponse)
def ratings_csv(key: str = ""):
    check_admin(key)
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["rater", "nick", "excluded", "block", "item", "part", "rating", "choice", "swap", "ms", "pos", "ts"])
    with LOCK:
        for (r, i, p), e in sorted(ratings.items(), key=lambda x: x[1]["ts"]):
            R = raters[r]
            w.writerow([r, R["nick"], int(R["excluded"]), ITEM_BLOCK.get(i, ""), i, p, e.get("rating", ""),
                        e.get("choice", ""), int(e["swap"]) if "swap" in e else "", e.get("ms", ""),
                        e.get("pos", ""), round(e["ts"], 1)])
    return PlainTextResponse(out.getvalue(), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=ratings.csv"})


@app.get("/admin/raters.csv", response_class=PlainTextResponse)
def raters_csv(key: str = ""):
    check_admin(key)
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["rater", "nick", "age", "gamer", "started", "last", "ratings", "blocks_done", "excluded", "failed_checks",
                "corr_with_others", "median_ms", "flag", "user_agent"])
    with LOCK:
        for r, R in raters.items():
            f = rater_flags(r)
            w.writerow([r, R["nick"], R["age"], R["gamer"], round(R["started"]), round(R["last"]), R["n"], len(R["done"]),
                        int(R["excluded"]), f["failed_checks"], f["corr"], f["median_ms"], int(f["flag"]), R["ua"]])
    return PlainTextResponse(out.getvalue(), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=raters.csv"})


@app.get("/healthz")
def health():
    return {"ok": True, "phase": PHASE, "blocks": len(ACTIVE), "raters": len(raters), "boot": BOOT}
