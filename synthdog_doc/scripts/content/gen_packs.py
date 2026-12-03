"""New content packs for the no-reuse library (content_v2).

Compared with the legacy packs (content_gen.py: 10-16 topics per kind cycled by index, one shared seed list):
  - expanded topic tables (discipline x subfield x article type, subject x level x exam kind, context x domain, sector x
    company type x report type, subject x grade x lesson emphasis, magazine style x section), sampled per pack;
  - one fresh real-text seed per pack (content_v2/seeds, disjoint from the legacy seeds, the prose pool and the eval
    sets), never given to a second pack;
  - structure parameters sampled per pack (section / question / slide counts, length, equations, figures, tables,
    citation style), so packs of one kind do not all have the same shape;
  - person names drawn from the locale lists (LLMs otherwise reuse the same few names);
  - stable pack id (_pid: language / kind / content hash) and provenance (_topic, _params, _seed_id, _seed_url, _model,
    _prompt_ver, _usage, _time).
Models (bake-off 2026-11-28): paper -> DeepSeek-v4.1-Flash; exam, ppt, report, lesson, feature -> GPT-6.1-Sol (low).
Both are called as route pools of the mid key (llm.POOLS: four Sol routes, one DeepSeek route); --sol-cap / --ds-cap
are the requests in flight per route in this process, so N processes take 1/N of the per-route cap each (192 for a
Sol route, 256 for DeepSeek). --paper-model switches paper to another model while DeepSeek is unavailable.
Every answer is requested in JSON mode and checked against the structure the page builders need (check_pack); a pack
that fails is regenerated (up to 3 attempts) and never written.

  python3 gen_packs.py --out /data/synthdog-doc/content_v2 --langs hi,ar \
      --counts paper=44,exam=38,ppt=14,report=33,lesson=38,feature=42
  # one wave of the 2M library: job indices [100, 238) of each kind, seeds from the shared seed directory
  python3 gen_packs.py --out <jfs>/content_2m/w01 --seeds <jfs>/content_2m/seeds --first 100 --counts paper=238,...
Output: <out>/<lang>/<kind>.jsonl (schema of the legacy packs, so the page builders read them unchanged).
"""
import argparse
import hashlib
import json
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from synthdog_doc import content_gen as G  # noqa: E402
from synthdog_doc import corpus as C  # noqa: E402
from synthdog_doc import llm  # noqa: E402
from synthdog_doc.langs import LANGS  # noqa: E402

PROMPT_VER = "v2.2-20261129"
# exams of the 2M scale-up (v2.3): grounded in the seed, less common syllabus points, no stock textbook problems -- in the
# rehearsal 6.2 % of the question paragraphs of wave 2 repeated wave 1 (4.6 % reworded stock problems, 1.6 % verbatim)
EXAM_STYLE = "legacy"   # v2.3 rejected: blind judges preferred the legacy exams in 96-98 % of pairs
# v2.4: an exam covers sampled syllabus units of its subject and level (as real unit tests / mid-terms / finals do), so
# exams spread over the syllabus instead of all testing the same core chapters; no seed grounding (v2.3's random web
# seeds made questions off-level and contrived). Units: exam_units.json (24 per subject x level, generated once by Sol).
EXAM_UNITS = json.loads((Path(__file__).with_name("exam_units.json")).read_text(encoding="utf-8"))
UNITS_PER_KIND = {"quiz": (1, 1), "unit test": (1, 2), "mid-term examination": (2, 3), "mock examination": (4, 6),
                  "final examination": (4, 6), "national / board examination": (5, 7), "entrance examination": (4, 6)}
EXAM_THEMES = ["a local industry or workplace", "a sports club or tournament", "market prices and household budgets",
               "weather and climate records", "a school or community event", "public transport timetables",
               "cooking and recipes", "a festival or holiday", "a historical site or museum", "a public health campaign",
               "an environmental survey", "agriculture and fisheries", "a construction or engineering project",
               "music, film or literature", "a small business", "travel and tourism", "a science fair experiment",
               "local government and elections", "a library or archive", "energy use at home"]
SOL = "pool:sol"
DEEPSEEK = "pool:deepseek"
# paper effort "low" (2026-11-30, 200 papers x 3 efforts, blind pairs judged by Opus / Astra / Gemini: low not worse than
# the default in 51-57 % of pairs with equal scores, 22 % fewer output tokens; "none" lost 71-77 % of pairs)
MODEL = {"paper": (DEEPSEEK, "low"), "exam": (SOL, "low"), "ppt": (SOL, "low"), "report": (SOL, "low"),
         "lesson": (SOL, "low"), "feature": (SOL, "low")}
# per-model request concurrency and request rate (paygo Sol: 10 requests / s per account, shared with news_edit.py)
CONC = {SOL: 4 * 48, DEEPSEEK: 64}   # requests in flight per process (set from --sol-cap / --ds-cap in main)
FALLBACK = {DEEPSEEK: (SOL, "low")}       # used for a pack whose model is unavailable (HTTP 503 / offline)
RPS = {"gpt-6.1-sol-pretrain-paygo": 2.5, "deepseek-v4.1-flash-pretrain": 1.5}   # paced ids (main key, 10 req/s)
ATTEMPTS = 3
_down = {}                                # model -> time until which it is treated as unavailable

PAPER_FIELDS = {
    "physics": ["condensed matter", "optics and photonics", "astrophysics", "nuclear and particle physics",
                "fluid dynamics", "plasma physics", "acoustics"],
    "computer science": ["machine learning", "computer networks", "databases", "software engineering", "computer vision",
                         "natural language processing", "cybersecurity", "distributed systems"],
    "economics": ["labour economics", "monetary policy", "development economics", "agricultural economics",
                  "public finance", "international trade", "behavioural economics"],
    "medicine": ["cardiology", "epidemiology", "paediatrics", "oncology", "public health", "infectious diseases",
                 "endocrinology", "nursing"],
    "biology": ["ecology", "genetics", "microbiology", "plant physiology", "marine biology", "molecular biology",
                "zoology"],
    "chemistry": ["organic synthesis", "analytical chemistry", "electrochemistry", "polymer chemistry", "catalysis",
                  "environmental chemistry"],
    "civil engineering": ["structural engineering", "geotechnics", "transportation engineering", "water resources",
                          "construction materials"],
    "electrical engineering": ["power systems", "signal processing", "control systems", "telecommunications",
                               "power electronics", "embedded systems"],
    "mechanical engineering": ["thermodynamics", "manufacturing", "robotics", "heat transfer", "vehicle dynamics"],
    "mathematics": ["numerical analysis", "graph theory", "probability", "differential equations", "optimization",
                    "number theory"],
    "statistics": ["survey methods", "time series", "biostatistics", "Bayesian methods"],
    "environmental science": ["climate", "air quality", "hydrology", "waste management", "biodiversity conservation"],
    "agriculture": ["agronomy", "soil science", "animal husbandry", "irrigation", "food technology",
                    "plant protection"],
    "education": ["teacher education", "educational technology", "early childhood education", "assessment",
                  "higher education policy"],
    "linguistics": ["sociolinguistics", "phonetics", "language acquisition", "computational linguistics",
                    "dialectology"],
    "sociology": ["urban sociology", "migration", "gender studies", "family and kinship", "social media"],
    "psychology": ["clinical psychology", "developmental psychology", "organizational psychology",
                   "cognitive psychology"],
    "history": ["economic history", "colonial history", "history of science", "local history", "medieval history"],
    "geography": ["urban geography", "remote sensing and GIS", "population geography", "geomorphology"],
    "law": ["constitutional law", "environmental law", "contract law", "criminal justice"],
    "management": ["supply chain management", "marketing", "human resource management", "finance and accounting",
                   "entrepreneurship"],
    "architecture": ["urban planning", "heritage conservation", "sustainable building design"],
    "pharmacy": ["pharmacology", "pharmaceutics", "medicinal plants"],
    "materials science": ["nanomaterials", "ceramics", "metallurgy", "composites"],
}
MATHY = {"physics", "mathematics", "computer science", "electrical engineering", "economics", "chemistry",
         "civil engineering", "mechanical engineering", "statistics", "materials science"}
PAPER_TYPES = [("original research article", 60), ("review article", 12), ("case study", 10),
               ("short communication", 8), ("methods / technical note", 10)]

EXAM_SUBJECTS = [
    ("Mathematics", ["primary school grade 4", "middle school grade 7", "secondary school grade 10",
                     "secondary school final year", "university first year"]),
    ("Physics", ["secondary school grade 9", "secondary school final year", "university first year"]),
    ("Chemistry", ["secondary school grade 10", "secondary school final year"]),
    ("Biology", ["secondary school grade 9", "secondary school final year"]),
    ("native language and literature", ["primary school grade 5", "middle school grade 8", "secondary school final year"]),
    ("History", ["middle school grade 7", "secondary school grade 10"]),
    ("Geography", ["middle school grade 6", "secondary school grade 9"]),
    ("Economics", ["high school", "university first year"]),
    ("Computer Science", ["middle school grade 8", "high school"]),
    ("Science", ["primary school grade 5", "middle school grade 6", "middle school grade 8"]),
    ("Social Studies", ["primary school grade 4", "middle school grade 7"]),
    ("Civics and citizenship", ["middle school grade 8", "secondary school grade 10"]),
    ("Accounting", ["high school", "vocational college"]),
    ("Statistics", ["high school", "university first year"]),
    ("Environmental studies", ["primary school grade 3", "middle school grade 6"]),
    ("Business studies", ["high school"]),
    ("Engineering mechanics", ["university first year"]),
    ("Nursing fundamentals", ["nursing college"]),
    ("General knowledge and reasoning", ["civil service entrance examination"]),
    ("Philosophy", ["secondary school final year"]),
]
EXAM_KINDS = ["unit test", "mid-term examination", "final examination", "national / board examination",
              "mock examination", "entrance examination", "quiz"]
PPT_DOMAINS = ["healthcare", "banking and finance", "school education", "agriculture", "energy", "transport",
               "software and IT", "public administration", "environment and climate", "tourism and culture",
               "manufacturing", "retail and e-commerce", "scientific research", "social development / NGO work"]
PPT_CONTEXTS = G.PPT_CONTEXTS + ["internal training course", "city council meeting", "product launch",
                                 "thesis defence", "investor day", "safety briefing"]
SECTORS = G.SECTORS + ["cement and construction", "media and entertainment", "healthcare services", "chemicals",
                       "shipping and ports", "textiles and apparel", "hotels and tourism", "semiconductors"]
COMPANY_TYPES = ["large-cap market leader", "mid-cap challenger", "state-owned enterprise", "family-controlled group",
                 "recently listed company", "regional player", "export-oriented manufacturer"]
REPORT_TYPES = ["initiation of coverage", "quarterly results review", "industry deep-dive", "rating change note",
                "thematic note", "annual results preview"]
LESSON_SUBJECTS = [("Science", [3, 4, 5, 6, 7, 8]), ("Geography", [5, 6, 7, 8, 9]), ("Mathematics", [3, 5, 7, 8, 9, 10]),
                   ("History", [5, 6, 7, 9, 10]), ("Biology", [8, 9, 10, 11]), ("Civics", [6, 7, 8, 9, 10]),
                   ("Environmental studies", [3, 4, 5]), ("Physics", [8, 9, 10, 11]), ("Chemistry", [8, 9, 10, 11]),
                   ("Language", [2, 4, 6, 8]), ("Computer studies", [5, 6, 7, 8, 9]),
                   ("Health and physical education", [5, 6, 7, 8]), ("Economics", [9, 10, 11]),
                   ("Agriculture", [7, 8, 9])]
LESSON_EMPHASIS = ["concept explanation", "experiment / observation", "problem solving with worked examples",
                   "reading and discussion", "map / data interpretation"]
FEATURE_STYLES = G.FEATURE_STYLES + [
    ("food and culture magazine", "a regional cuisine, its producers and cooks", "feature"),
    ("environment magazine", "field report on a local environmental change", "feature"),
    ("education weekly", "reportage from schools and universities", "feature"),
    ("history magazine", "an episode of national or local history told through sources", "feature"),
    ("technology magazine", "hands-on review and context of a technology people use", "feature"),
    ("business magazine", "portrait of an entrepreneur and their company", "portrait"),
    ("arts and culture magazine", "conversation with an artist, writer or musician", "interview"),
    ("city magazine", "everyday life in a neighbourhood", "feature"),
    ("science magazine", "explainer on a research result and what it means", "feature"),
    ("weekend supplement", "personal essay / column", "feature")]

# spam / adult seed pages (FineWeb-2 keeps some): inspiration only, so the seed text is dropped, not replaced (the seed
# dealing stays unchanged); the same happens when the gateway's content filter rejects a prompt
SPAM = re.compile(r"\b(?:casinos? (?:online|siteleri|en línea)|online[- ]?casinos?|kasino|slots?(?:[- ]machines?| online)|"
                  r"poker (?:online|siteleri)|roulette online|sportsbook|porn\w*|xvideos|escorts?|viagra|cialis|"
                  r"payday ?loans?|camgirls?|tragamonedas|apuestas deportivas|judi (?:online|slot|bola)|togel|"
                  r"bahis|deneme bonusu)\b|site-de-rencontre|rencontre (?:gratuite?|coquine)|"
                  r"онлайн[- ]казино|казино (?:онлайн|вулкан|vulcan)|игровые автоматы|(?<![а-яё])порно|"
                  r"카지노사이트|토토사이트|바카라|오리지널 카지노|オンラインカジノ|セフレ|出会い系|エロ(?:動画|画像)|"
                  r"博彩网|赌场网|色情|成人视频|成人視頻|كازينو|قمار|سكس|إباحي|पोर्न|ऑनलाइन कैसीनो|জুয়া|পর্নো|"
                  r"เว็บพนัน|พนันออนไลน์|บาคาร่า|แทงบอล|cá cược|cá độ|nhà cái|khiêu dâm|phim sex", re.I)
FILTERED = ("content management policy", "content_filter")
REAL = ("Write it exactly as the real document would be printed: never label people, organisations, places, data, "
        "cases or figures as fictional, hypothetical, imaginary, illustrative, simulated, sample or invented (no such "
        "notes in captions, footnotes, affiliations, tables or slides).")
HEDGE_MAX = 1          # a pack with more matches of the renderer's hedge patterns is regenerated

_lock = threading.Lock()
_sems = {m: threading.Semaphore(n) for m, n in CONC.items()}


def pick_w(rng, pairs):
    return rng.choices([p for p, _ in pairs], weights=[w for _, w in pairs])[0]


def topic_and_params(kind, rng):
    """(placeholders for the legacy prompt, sampled topic, sampled structure parameters, structure sentence)."""
    if kind == "paper":
        disc = rng.choice(list(PAPER_FIELDS))
        sub, typ = rng.choice(PAPER_FIELDS[disc]), pick_w(rng, PAPER_TYPES)
        mathy = disc in MATHY
        p = {"sections": rng.randint(4, 7), "words": rng.choice([1300, 1600, 1900, 2200, 2600]),
             "equations": rng.randint(3, 7) if mathy else rng.randint(1, 4), "figures": rng.randint(1, 3),
             "tables": rng.randint(1, 3), "references": rng.randint(8, 22),
             "citation": rng.choice(["numeric [n]", "numeric [n]", "author-year (Author, 2021)"])}
        if typ == "review article":
            p.update(equations=min(p["equations"], 2), figures=rng.randint(1, 2), references=rng.randint(20, 30))
        eqnote = "formulas central to the method" if mathy else "statistical formulas such as regression or test statistics"
        fill = {"disc": f"{disc} (subfield: {sub}; article type: {typ})", "eqnote": eqnote}
        struct = (f"{p['sections']} top-level sections; about {p['words']} words of body text; {p['equations']} display "
                  f"equations; {p['figures']} figures; {p['tables']} tables; {p['references']} references; citation "
                  f"markers in {p['citation']} style throughout")
        return fill, {"discipline": disc, "subfield": sub, "type": typ}, p, struct
    if kind == "exam":
        subj, levels = rng.choice(EXAM_SUBJECTS)
        level, ek = rng.choice(levels), rng.choice(EXAM_KINDS)
        p = {"questions": rng.randint(10, 20), "sections": rng.randint(2, 4),
             "emphasis": rng.choice(["objective (mcq / fill / true-false heavy)", "balanced",
                                     "written answers (short / long heavy)", "problems and calculations"])}
        mathy = subj in ("Mathematics", "Physics", "Chemistry", "Science", "Economics", "Statistics", "Accounting",
                         "Engineering mechanics")
        fill = {"level": f"{level} ({ek})", "subject": subj,
                "mathnote": "Use LaTeX $...$ for all formulas; include calculation questions." if mathy else ""}
        struct = (f"{p['questions']} questions in {p['sections']} sections; question mix: {p['emphasis']}; a {ek} for "
                  f"{level}")
        if EXAM_STYLE == "v2.4" and EXAM_UNITS.get(f"{subj}|{level}"):
            lo, hi = UNITS_PER_KIND.get(ek, (3, 5))
            units = rng.sample(EXAM_UNITS[f"{subj}|{level}"], rng.randint(lo, hi))
            p["units"] = units
            struct += (f". This paper covers only these syllabus units: {'; '.join(units)}. Write fresh questions on them "
                       f"with level-appropriate, realistic contexts and your own numbers; do not reproduce the stock worked "
                       f"examples that most textbooks use")
        if EXAM_STYLE == "v2.3":
            themes = rng.sample(EXAM_THEMES, 3)
            p["themes"] = themes
            struct += (f". Originality rules: build at least half of the questions on the specific content of the topic "
                       f"seed (its facts, places, people's roles, quantities and situations: passages paraphrase it, "
                       f"calculations use quantities from it); pick 3-5 less common syllabus points of {subj} at this "
                       f"level rather than the most common chapters; set the other questions in concrete situations "
                       f"about {', '.join(themes)}; never use stock textbook problems or their standard wording (a car or "
                       f"trolley accelerating from rest, two independent events A and B, which part of a plant takes in "
                       f"water, a ladder against a wall, a train leaving a station) -- every question has its own "
                       f"situation, names and numbers")
        return fill, {"subject": subj, "level": level, "exam_kind": ek, "style": EXAM_STYLE}, p, struct
    if kind == "ppt":
        ctx, dom = rng.choice(PPT_CONTEXTS), rng.choice(PPT_DOMAINS)
        p = {"slides": rng.randint(8, 13), "style": rng.choice(["chart- and table-heavy", "text-heavy", "mixed",
                                                                 "visual (images, KPIs, processes)"])}
        fill = {"context": f"{ctx} in the field of {dom}"}
        struct = f"{p['slides']} slides; slide mix: {p['style']}"
        return fill, {"context": ctx, "domain": dom}, p, struct
    if kind == "report":
        sec, ct, rt = rng.choice(SECTORS), rng.choice(COMPANY_TYPES), rng.choice(REPORT_TYPES)
        p = {"sections": rng.randint(3, 5), "highlights": rng.randint(3, 6)}
        fill = {"sector": f"{sec} ({ct}; report type: {rt})"}
        struct = f"{p['sections']} sections of 2-4 paragraphs; {p['highlights']} highlights; report type: {rt}"
        return fill, {"sector": sec, "company_type": ct, "report_type": rt}, p, struct
    if kind == "lesson":
        subj, grades = rng.choice(LESSON_SUBJECTS)
        grade, emph = rng.choice(grades), rng.choice(LESSON_EMPHASIS)
        p = {"sections": rng.randint(2, 5), "exercises": rng.randint(4, 9), "emphasis": emph}
        fill = {"subject": subj, "level": f"grade {grade}"}
        struct = f"{p['sections']} sections; {p['exercises']} exercises; lesson emphasis: {emph}"
        return fill, {"subject": subj, "grade": grade, "emphasis": emph}, p, struct
    if kind == "feature":
        mk, st, fmt = rng.choice(FEATURE_STYLES)
        p = {"sections": rng.randint(4, 7), "words": rng.choice([1400, 1800, 2200, 2700])}
        fill = {"mag_kind": mk, "style": st, "fmt": fmt}
        struct = f"{p['sections']} sections; about {p['words']} words"
        return fill, {"magazine": mk, "style": st, "format": fmt}, p, struct
    raise ValueError(kind)


TEMPLATES = {"paper": G.PAPER_PROMPT, "exam": G.EXAM_PROMPT, "ppt": G.PPT_PROMPT, "report": G.REPORT_PROMPT,
             "lesson": G.LESSON_PROMPT, "feature": G.FEATURE_PROMPT}
SEED_PREF = {"paper": "finepdfs", "report": "finepdfs", "lesson": "finepdfs", "exam": "fineweb2", "ppt": "fineweb2",
             "feature": "fineweb2"}


def job_list(out, lang, counts, seed, seeds_dir=None, lo=None):
    """Deterministic jobs for one language: (kind, idx, prompt, provenance). Job (kind, i) does not depend on the
    counts: its topic / structure / names come from its own rng, and seeds are dealt without replacement from a fixed
    shuffled order of the preferred source, kind k of the m kinds sharing a source taking positions k, k + m, ...
    lo: {kind: first index} -- jobs below it are not built (the 2M waves' index ranges start in the thousands)"""
    L = LANGS[lang]
    ctx = dict(lname=L.name, native=L.native, countries=", ".join(L.countries))
    sdir = Path(seeds_dir or Path(out) / "seeds")
    seeds = [json.loads(x) for x in open(sdir / f"{lang}.jsonl", encoding="utf-8")]
    # extra seeds are append-only: they serve only the positions past the end of the main list, so the seed of every
    # job index that has already been generated stays the same when a language gets more seeds
    extra = [json.loads(x) for x in open(sdir / "extra" / f"{lang}.jsonl", encoding="utf-8")] \
        if (sdir / "extra" / f"{lang}.jsonl").exists() else []
    kinds = ("paper", "exam", "ppt", "report", "lesson", "feature")
    by_src, ext = {}, {}
    for src in ("finepdfs", "fineweb2"):
        by_src[src] = sorted((x for x in seeds if x["src"] == src), key=lambda x: str(x["id"]))
        random.Random(f"{seed}|{lang}|{src}").shuffle(by_src[src])
        ext[src] = sorted((x for x in extra if x["src"] == src), key=lambda x: str(x["id"]))
        random.Random(f"{seed}|{lang}|{src}|extra").shuffle(ext[src])
    eff = {k: SEED_PREF[k] if by_src[SEED_PREF[k]] else next(x for x in by_src if x != SEED_PREF[k]) for k in kinds}
    sharing = {src: [k for k in kinds if eff[k] == src] for src in by_src}
    jobs = []
    for kind in kinds:
        src = eff[kind]
        m, r = len(sharing[src]), sharing[src].index(kind)
        for i in range((lo or {}).get(kind, 0), counts.get(kind, 0)):
            rng = random.Random(f"{seed}|{lang}|{kind}|{i}|v2")
            fill, topic, params, struct = topic_and_params(kind, rng)
            pos = r + m * i
            k = pos - len(by_src[src])                 # past the main list: extra seeds of this source, then of the
            other = "fineweb2" if src == "finepdfs" else "finepdfs"   # other source taken from its end
            if k < 0:
                sd = by_src[src][pos]
            elif k < len(ext[src]):
                sd = ext[src][k]
            elif k - len(ext[src]) < len(ext[other]):
                sd = ext[other][-1 - (k - len(ext[src]))]
            else:
                sd = {"id": None, "url": None, "text": "", "src": None}
            spam = bool(SPAM.search(f"{sd.get('url') or ''} {sd['text']}"))
            names = ", ".join(dict.fromkeys(C.person(lang, rng) for _ in range(8)))
            prompt = TEMPLATES[kind].format(seed="" if spam else sd["text"], **fill, **ctx)
            prompt += (f"\n\nSTRUCTURE OF THIS DOCUMENT (overrides any counts above): {struct}."
                       f"\nWhen people are named (authors, presenter, analysts, interviewees, characters), use names "
                       f"from this list: {names}.\n{REAL}")
            prov = {"_topic": topic, "_params": params, "_seed_id": sd["id"], "_seed_url": sd["url"],
                    "_seed_src": sd["src"], "_prompt_ver": PROMPT_VER}
            if spam:
                prov["_seed_dropped"] = "spam"
            jobs.append((kind, i, prompt, prov))
    return jobs


def _strs(x):
    return [v for v in x or [] if isinstance(v, str) and v.strip()]


TOP_KEYS = {"paper": ("equations", "figures", "tables", "references"),
            "report": ("risks", "fin_rows", "chart_titles", "disclaimer"),
            "lesson": ("did_you_know", "activity", "example", "exercises", "image_captions"),
            "feature": ("pull_quotes", "sidebar", "photo_topic", "photo_brief")}


def repair_pack(kind, obj):
    """Undo the one structural slip seen in complete answers (DeepSeek, ~9 % of papers): a missing closing bracket
    nests the later sections inside an earlier section's subsections, the lenient parser closes the brackets at the
    end, and the document-level lists end up inside a section object. Hoist the lists back; sections nested
    below the subsection level are left as they are: check_pack rejects a paper whose section count is off.
    Returns the list of repairs made."""
    fixes = []
    secs = obj.get("sections")
    if not isinstance(secs, list):
        return fixes

    def walk(node):
        for key in TOP_KEYS.get(kind, ()):
            if key in node and key not in obj:
                obj[key] = node.pop(key)
                fixes.append(f"hoist:{key}")
        for sub in node.get("subsections") or []:
            if isinstance(sub, dict):
                walk(sub)

    for sec in secs:
        if isinstance(sec, dict):
            walk(sec)
    return fixes


def check_pack(kind, obj, params):
    """Problems that make a pack unusable for its page builders ([] = ok). Loose bounds: the structure parameters are
    requests, the model may deviate a little, but an empty or truncated document must not enter the library."""
    bad = []
    secs = [s for s in obj.get("sections") or [] if isinstance(s, dict)]
    if kind in ("paper", "report", "lesson", "feature"):
        paras = [p for s in secs for p in _strs(s.get("paragraphs"))
                 + [q for sub in s.get("subsections") or [] if isinstance(sub, dict) for q in _strs(sub.get("paragraphs"))]]
        if len(secs) < 2:
            bad.append(f"sections={len(secs)}")
        if len(paras) < {"paper": 8, "report": 5, "lesson": 3, "feature": 8}[kind]:
            bad.append(f"paragraphs={len(paras)}")
        if any(not isinstance(p, str) for s in secs for p in s.get("paragraphs") or []):
            bad.append("non-string paragraph")
        long_ = [re.sub(r"\s+", " ", p).strip() for p in paras if len(p.strip()) >= 40]
        if len(long_) > len(set(long_)):          # a section's paragraphs repeated in its subsections (DeepSeek)
            bad.append(f"repeated paragraphs={len(long_) - len(set(long_))}")
    if kind == "paper":
        if not str(obj.get("title") or "").strip() or not str(obj.get("abstract") or "").strip():
            bad.append("title/abstract")
        want = params.get("sections")
        if want and not want - 1 <= len(secs) <= want + 2:      # 344 of 349 accepted papers match exactly
            bad.append(f"sections={len(secs)}/{want}")
        if len(_strs(obj.get("references"))) < 5:
            bad.append("references")
    elif kind == "exam":
        qs = [q for s in secs for q in s.get("questions") or [] if isinstance(q, dict) and str(q.get("stem") or "").strip()]
        if not secs or len(qs) < max(6, params.get("questions", 10) // 2):
            bad.append(f"questions={len(qs)}")
        if any(q.get("type") == "mcq" and len(_strs(q.get("options"))) < 3 for q in qs):
            bad.append("mcq without options")
    elif kind == "ppt":
        slides = [x for x in obj.get("slides") or [] if isinstance(x, dict) and x.get("layout")]
        if len(slides) < max(5, params.get("slides", 8) - 3):
            bad.append(f"slides={len(slides)}")
        if not str(obj.get("deck_title") or "").strip():
            bad.append("deck_title")
    elif kind == "report":
        if len(_strs(obj.get("highlights"))) < 2 or not str(obj.get("company") or "").strip():
            bad.append("highlights/company")
    elif kind == "lesson":
        if not str(obj.get("lesson_title") or "").strip() or len(_strs(obj.get("exercises"))) < 3:
            bad.append("title/exercises")
    elif kind == "feature":
        if not str(obj.get("title") or "").strip():
            bad.append("title")
    return bad


def pid(lang, kind, obj):
    body = json.dumps({k: v for k, v in obj.items() if not k.startswith("_")}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(f"{lang}|{kind}|{body}".encode("utf-8")).hexdigest()[:12]


def _json_lines(path):
    for x in open(path, encoding="utf-8"):
        try:
            yield json.loads(x)
        except ValueError:
            continue


def drop_seed(prompt):
    return re.sub(r"<<<.*?>>>", "<<<>>>", prompt, count=1, flags=re.S)


def work(out, lang, kind, idx, prompt, prov, key):
    model, effort = MODEL[kind]
    if model in FALLBACK and _down.get(model, 0) > time.time():
        model, effort = FALLBACK[model]
    t = time.time()
    problems = []
    for attempt in range(ATTEMPTS):
        if attempt == ATTEMPTS - 1 and model in FALLBACK:
            model, effort = FALLBACK[model]
        with _sems[MODEL[kind][0]]:
            for wait in range(12):          # a per-account concurrency cap is waited out, not counted as a failure
                try:
                    text, meta = llm.call(model, prompt, max_tokens=32000 if kind == "paper" else 16000, effort=effort,
                                          key=key, timeout=1200, json_mode=True, retries=2 if model in FALLBACK else 4)
                    break
                except RuntimeError as e:
                    if any(f in str(e) for f in FILTERED) and "_seed_dropped" not in prov:
                        prompt, prov = drop_seed(prompt), dict(prov, _seed_dropped="content_filter")
                        continue
                    if model in FALLBACK and ("HTTP 503" in str(e) or "offline" in str(e)):
                        _down[model] = time.time() + 600
                        model, effort = FALLBACK[model]
                        continue
                    if "Concurrency limit" not in str(e) or wait == 11:
                        raise
                    time.sleep(30 + random.random() * 60)
        try:
            obj = llm.extract_json(text)
            if isinstance(obj, list):
                obj = next((x for x in obj if isinstance(x, dict)), {"items": obj})
            fixes = repair_pack(kind, obj)
            problems = check_pack(kind, obj, prov["_params"])
            n_hedge = len(C._HEDGE.findall(json.dumps(obj, ensure_ascii=False)))
            if n_hedge > HEDGE_MAX:
                problems.append(f"hedges={n_hedge}")
        except ValueError:
            obj, problems = None, ["invalid JSON"]
        if meta.get("stop") not in (None, "stop"):
            problems.append(f"stop={meta.get('stop')}")
            if meta.get("stop") == "content_filter" and "_seed_dropped" not in prov:
                prompt, prov = drop_seed(prompt), dict(prov, _seed_dropped="content_filter")
        if not problems:
            break
        (Path(out) / lang / f"_fail_{kind}_{idx}_a{attempt}.txt").write_text(
            json.dumps(dict(meta, problems=problems), ensure_ascii=False) + "\n" + text, encoding="utf-8")
    if problems:
        raise ValueError(f"rejected after {ATTEMPTS} attempts: {problems}")
    obj.update(prov)
    obj.update({"_idx": idx, "_lang": lang, "_model": meta.get("model"), "_route": meta.get("route"), "_usage": meta.get("usage"),
                "_attempts": attempt + 1, "_time": time.strftime("%Y-%m-%dT%H:%M:%S"), "_pid": pid(lang, kind, obj)})
    if fixes:
        obj["_repairs"] = fixes
    with _lock:
        with open(Path(out) / lang / f"{kind}.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    return lang, kind, idx, round(time.time() - t, 1), (meta.get("usage") or {}).get("completion_tokens")


def main():
    global EXAM_STYLE
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--langs", required=True)
    ap.add_argument("--counts", default="paper=44,exam=38,ppt=14,report=33,lesson=38,feature=42")
    ap.add_argument("--seed", type=int, default=1129)
    ap.add_argument("--key", default="mid")
    ap.add_argument("--first", type=int, default=0, help="skip job indices below this (one wave of a large library)")
    ap.add_argument("--seeds", default=None, help="seed directory (default <out>/seeds)")
    ap.add_argument("--sol-cap", type=int, default=48, help="requests in flight per Sol route in this process")
    ap.add_argument("--ds-cap", type=int, default=64, help="requests in flight on the DeepSeek route in this process")
    ap.add_argument("--paper-model", default=None, help="override the paper model (e.g. the Sol id while DeepSeek is down)")
    ap.add_argument("--paper-effort", default=None, help="paper reasoning effort: default / low (the default) / none")
    ap.add_argument("--ranges", default=None, help="JSON {lang: {kind: [first, end]}}: per language and kind job index "
                                                   "ranges (overrides --first / --counts; waves with carried-over packs)")
    ap.add_argument("--exam-style", default=EXAM_STYLE, help="legacy (the pilot's exams), v2.4 (sampled syllabus units) or v2.3 (rejected)")
    ap.add_argument("--dry", action="store_true", help="print one prompt per kind and exit")
    a = ap.parse_args()
    if a.paper_model:
        MODEL["paper"] = (a.paper_model, "low" if "sol" in a.paper_model else None)
        CONC.setdefault(a.paper_model, 16)
        _sems.setdefault(a.paper_model, threading.Semaphore(CONC[a.paper_model]))
    EXAM_STYLE = a.exam_style
    if a.paper_effort:
        MODEL["paper"] = (MODEL["paper"][0], None if a.paper_effort == "default" else a.paper_effort)
    for m, r in RPS.items():
        llm.set_rate(m, r)
    llm.set_pool_cap("sol", a.sol_cap)
    llm.set_pool_cap("deepseek", a.ds_cap)
    CONC[SOL], CONC[DEEPSEEK] = a.sol_cap * len(llm.POOLS["sol"]), a.ds_cap * len(llm.POOLS["deepseek"])
    for m in (SOL, DEEPSEEK):
        _sems[m] = threading.Semaphore(CONC[m])
    counts = {k: int(v) for k, v in (x.split("=") for x in a.counts.split(","))}
    ranges = json.loads(Path(a.ranges).read_text()) if a.ranges else None
    jobs = []
    for lang in a.langs.split(","):
        if ranges is not None:
            rg = ranges.get(lang) or {}
            counts = {k: int(v[1]) for k, v in rg.items() if v[1] > v[0]}
            lo = {k: int(v[0]) for k, v in rg.items()}
        (Path(a.out) / lang).mkdir(parents=True, exist_ok=True)
        done = set()
        for kind in counts:
            p = Path(a.out) / lang / f"{kind}.jsonl"
            if p.exists():                   # a line cut by a killed writer is skipped (that pack is redone)
                done |= {(kind, d["_idx"]) for d in _json_lines(p)}
        for kind, i, prompt, prov in job_list(a.out, lang, counts, a.seed, a.seeds, lo if ranges is not None else None):
            if i >= (lo.get(kind, 0) if ranges is not None else a.first) and (kind, i) not in done:
                jobs.append((lang, kind, i, prompt, prov))
    if a.dry:
        seen = set()
        for lang, kind, i, prompt, prov in jobs:
            if kind not in seen:
                seen.add(kind)
                print(f"===== {lang} {kind} {i} {json.dumps(prov, ensure_ascii=False)}\n{prompt}\n")
        return
    jobs.sort(key=lambda j: (j[2], j[1], j[0]))      # early items of every language / kind first
    print(f"jobs pending: {len(jobs)}", flush=True)
    ok = fail = 0
    # one thread pool per model: in a shared pool, threads waiting for the Sol cap would starve the DeepSeek papers
    by_model = {}
    for j in jobs:
        by_model.setdefault(MODEL[j[1]][0], []).append(j)
    exs = {m: ThreadPoolExecutor(CONC.get(m, 16)) for m in by_model}
    try:
        futs = {exs[m].submit(work, a.out, *j, a.key): j for m, js in by_model.items() for j in js}
        for f in as_completed(futs):
            j = futs[f]
            try:
                r = f.result()
                ok += 1
                print("OK", *r, flush=True)
            except Exception as e:  # noqa: BLE001
                fail += 1
                print("FAIL", j[0], j[1], j[2], repr(e)[:300], flush=True)
    finally:
        for ex in exs.values():
            ex.shutdown()
    print(f"GEN_PACKS_DONE ok={ok} fail={fail}", flush=True)


if __name__ == "__main__":
    main()
