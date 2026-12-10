#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Penrose v2.3-zeta — 缺口 6 真实公开语料抓取 / 清洗 / 确定性切片 / SHA-256 校验
================================================================================

**只用标准库**（`urllib` + `zipfile` + `json` + `hashlib`），零第三方依赖。

产出（全部落到 `workspace/datasets/gap6_real_json/`）：

* `gap6_kg_real.jsonl`      —— 真实公开知识三元组（LAMA/ConceptNet en + Wikidata zh）；
* `gap6_authors_real.jsonl` —— 真实公版中文多作者作品选段（zh.wikisource，跨作品切分）；
* `manifest.json`           —— 来源 URL / 拉取 UTC 时间 / 原始与切片 SHA-256 / 统计 / 原始摘录。

铁律：
1. **零合成语料**：任一来源全部不可达 ⇒ 直接 `raise SystemExit(4)` 中止，绝不造假；
2. **零随机源**：排序/切片/替换一律 `blake2b` 确定性（无 `random`）；
3. **零手工词表**：作者专属物象词由「训练段 micro 2-gram 文档频率」闭式导出，
   虚词判定用「出现级字符频次 top-k」这一纯统计代理，绝不手写任何词；
4. 断网可重跑：每个远程页面/文件先落 `_cache/` 与 `_downloads/`，命中即不再联网。
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ROOT, "workspace", "datasets", "gap6_real_json")
CACHE_DIR = os.path.join(OUT_DIR, "_cache")
DL_DIR = os.path.join(OUT_DIR, "_downloads")

USER_AGENT = "PenroseGap6CorpusFetcher/1.0 (research benchmark; python-stdlib; contact: local-user)"
MIN_INTERVAL = 1.2          # 秒：Wikimedia 公共 API 的最低请求间隔（实测 429 触发线以下）
LAMA_ZIP_URL = "https://dl.fbaipublicfiles.com/LAMA/data.zip"
WS_API = "https://zh.wikisource.org/w/api.php"
WD_SPARQL = "https://query.wikidata.org/sparql"

_LAST_CALL = [0.0]


def b2hex(obj: object) -> str:
    return hashlib.blake2b(
        json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8"), digest_size=20
    ).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def ensure_dirs() -> None:
    for d in (OUT_DIR, CACHE_DIR, DL_DIR):
        os.makedirs(d, exist_ok=True)


def _throttle() -> None:
    dt = time.time() - _LAST_CALL[0]
    if dt < MIN_INTERVAL:
        time.sleep(MIN_INTERVAL - dt)
    _LAST_CALL[0] = time.time()


def http_get(url: str, *, timeout: int = 60, tries: int = 7) -> bytes:
    """节流 + 指数退避的 GET（`Retry-After` 优先）。**永不**静默吞掉最终失败。"""
    last: Optional[BaseException] = None
    for attempt in range(1, tries + 1):
        _throttle()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT,
                                                       "Accept-Encoding": "identity"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code not in (429, 500, 502, 503, 504):
                raise
            wait = float(exc.headers.get("Retry-After") or 0) or min(30.0, 2.0 ** attempt)
            time.sleep(wait)
        except Exception as exc:  # noqa: BLE001  # 网络抖动
            last = exc
            time.sleep(min(20.0, 1.5 ** attempt))
    raise RuntimeError(f"HTTP 连续失败 {tries} 次: {url} ({last})")



def ws_api(params: Dict[str, str], *, cache_tag: str) -> Dict[str, object]:
    """Wikisource MediaWiki API（带磁盘缓存，命中零联网）。"""
    key = os.path.join(CACHE_DIR, "ws_" + b2hex({"p": params, "t": cache_tag}) + ".json")
    if os.path.isfile(key):
        with open(key, "r", encoding="utf-8") as f:
            return json.load(f)
    q = dict(params)
    q.setdefault("format", "json")
    q.setdefault("formatversion", "2")
    raw = http_get(WS_API + "?" + urllib.parse.urlencode(q))
    payload = json.loads(raw.decode("utf-8"))
    with open(key, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    return payload


def ws_page(title: str) -> str:
    """取单页 wikitext（自动跟随重定向；缺失返回空串）。"""
    data = ws_api(
        {"action": "query", "prop": "revisions", "rvprop": "content",
         "rvslots": "main", "titles": title, "redirects": "1"},
        cache_tag="page:" + title,
    )
    pages = (data.get("query") or {}).get("pages") or []
    if not pages or "revisions" not in pages[0]:
        return ""
    try:
        return str(pages[0]["revisions"][0]["slots"]["main"]["content"])
    except (KeyError, IndexError, TypeError):
        return ""


def ws_category(cat: str) -> List[str]:
    data = ws_api(
        {"action": "query", "list": "categorymembers", "cmtitle": cat,
         "cmlimit": "200", "cmnamespace": "0"},
        cache_tag="cat:" + cat,
    )
    members = (data.get("query") or {}).get("categorymembers") or []
    return [str(m["title"]) for m in members]


def ws_links(title: str) -> List[str]:
    """作者索引页里的条目链接（真实作品清单，零手写标题表）。"""
    data = ws_api(
        {"action": "query", "prop": "links", "titles": title, "pllimit": "500",
         "plnamespace": "0", "redirects": "1"},
        cache_tag="links:" + title,
    )
    pages = (data.get("query") or {}).get("pages") or []
    if not pages:
        return []
    return [str(l["title"]) for l in (pages[0].get("links") or [])]



# --------------------------------------------------------------------------- #
# 1. wikitext → 纯文本（纯结构性剥离，零语义判断）
# --------------------------------------------------------------------------- #
_RE_COMMENT = re.compile(r"<!--.*?-->", re.S)
_RE_REF = re.compile(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", re.S | re.I)
_RE_TAG = re.compile(r"</?[A-Za-z][A-Za-z0-9]*(?:\s[^<>]*)?/?>")
_RE_TABLE = re.compile(r"\{\|.*?\|\}", re.S)
_RE_MATH = re.compile(r"<math[^>]*>.*?</math>", re.S | re.I)
_RE_HEAD = re.compile(r"^(=+)\s*(.*?)\s*\1\s*$", re.M)
_RE_LINK = re.compile(r"\[\[([^\[\]|]+)(?:\|([^\[\]]*))?\]\]")
_RE_EXT = re.compile(r"\[(?:https?|//)[^\]]*\]")
_RE_QUOTE = re.compile(r"'{2,5}")
_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


def _conversion_pick(body: str) -> str:
    """`-{zh-hans:甲;zh-hant:乙}-` → 第一个 `…:值` 的值（纯结构，零语义）。"""
    for part in body.split(";"):
        if ":" in part:
            return part.split(":", 1)[1]
    return body


def _strip_templates(text: str) -> str:
    """迭代剥离 `{{...}}`（含嵌套；`{{header}}` 一类模板一并清掉）。"""
    for _ in range(24):
        new = re.sub(r"\{\{[^{}]*\}\}", "", text)
        if new == text:
            break
        text = new
    return text


def wikitext_to_plain(raw: str) -> str:
    text = _RE_COMMENT.sub("", raw)
    # 语言转换标记 `-{H|zh-hans:…;}-` / `-{zh-hans:甲;zh-hant:乙}-`：只保留首个候选值
    text = re.sub(r"-\{[Hh]\|[^\n]*?-\}", "", text)
    for _ in range(6):
        new = re.sub(r"-\{([^{}]*)\}", lambda m: _conversion_pick(m.group(1)), text)
        if new == text:
            break
        text = new
    text = _RE_REF.sub("", text)
    text = _RE_MATH.sub("", text)
    text = _RE_TABLE.sub("", text)
    text = _strip_templates(text)
    text = _RE_EXT.sub("", text)
    for _ in range(4):
        text = _RE_LINK.sub(lambda m: (m.group(2) if m.group(2) is not None else m.group(1)), text)
    text = _RE_TAG.sub("", text)
    text = _RE_QUOTE.sub("", text)
    for a, b in (("&nbsp;", " "), ("&lt;", "<"), ("&gt;", ">"), ("&amp;", "&")):
        text = text.replace(a, b)
    lines = [ln.strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def split_sections(plain: str) -> List[Tuple[str, str]]:
    """按 `== 标题 ==` 切段（标题行在纯文本里仍是 `=+…=+` 形态）。"""
    out: List[Tuple[str, str]] = []
    cur_title, buf = "", []
    for line in plain.splitlines():
        m = _RE_HEAD.match(line)
        if m:
            if buf:
                out.append((cur_title, "\n".join(buf)))
            cur_title, buf = m.group(2).strip(), []
            continue
        buf.append(line)
    if buf:
        out.append((cur_title, "\n".join(buf)))
    return [(t, b) for (t, b) in out if b.strip()]


def cjk_count(text: str) -> int:
    return len(_CJK.findall(text))


# --------------------------------------------------------------------------- #
# 2. 作者语料：索引页 / 分类 → 作品 → 跨作品切分 → 选段
# --------------------------------------------------------------------------- #
# 作者条目只作为**数据源定位符**（谁的作品去哪拿），不参与任何模型特征：
#   名 = 规范作者名（供标签用；推断路径里会被彻底抹除，见 §2 断言）
#   页 = zh.wikisource 的作者索引页（繁体，站点用繁体建索引）
#   类 = 该站点上的真实作品分类（`Category:吶喊` 等，成员是单篇作品）
AUTHORS: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = (
    ("鲁迅", "作者:魯迅", ("Category:吶喊", "Category:彷徨", "Category:野草", "Category:朝花夕拾")),
    ("朱自清", "作者:朱自清", ()),
    ("老舍", "作者:老舍", ()),
)
AUTHOR_ALIASES: Dict[str, Tuple[str, ...]] = {
    "鲁迅": ("鲁迅", "魯迅", "周树人", "周樹人", "豫才", "豫山", "豫亭", "周樟壽", "周樟寿"),
    "朱自清": ("朱自清", "佩弦", "朱佩弦"),
    "老舍": ("老舍", "舒庆春", "舒慶春", "舒舍予", "絜青"),
}


def author_works(
    author: str, index_page: str, cats: Sequence[str],
    max_works: int = 40, max_attempts: int = 140,
) -> List[Tuple[str, str]]:
    """返回 `[(work_title, plain_text)]`：索引页链接 + 分类成员（去重、`blake2b` 定序）。

    为什么要显式上限：作者索引页的链接数可达数百，而 MediaWiki 公共 API 必须限速 1.2 s/请求
    ⇒ 不设上限时单个作者的抓取时间不可控（实测单作者可 >8 min）。这里两道闸门都是**纯工程闸门**：
    `max_attempts`（最多尝试多少标题）与 `max_works`（最多接受多少篇 ≥600 中文字的页面），
    选题顺序按 `blake2b(title)` 定序（零随机），二者都不参与任何模型特征。
    """
    titles: List[str] = []
    for cat in cats:
        titles.extend(ws_category(cat))
    titles.extend(ws_links(index_page))
    uniq = sorted({t for t in titles if t and ":" not in t}, key=lambda t: b2hex(t))
    seen: Dict[str, str] = {}
    for title in uniq[: int(max_attempts)]:
        if len(seen) >= int(max_works):
            break
        raw = ws_page(title)
        if not raw:
            continue
        plain = wikitext_to_plain(raw)
        if cjk_count(plain) < 600:
            continue
        seen[title] = plain
    return sorted(seen.items(), key=lambda kv: kv[0])


def work_units(title: str, plain: str) -> List[Tuple[str, str]]:
    """长页（文集/长篇）按 `==` 标题拆成独立作品单元；短页整体算一篇。"""
    if cjk_count(plain) <= 20000:
        return [(title, plain)]
    units = []
    for idx, (head, body) in enumerate(split_sections(plain)):
        if cjk_count(body) < 600:
            continue
        units.append((f"{title}#{head or idx}", body))
    return units or [(title, plain)]


_SENT_END = "。！？；…\u201d\u201c"


def segment_work(text: str, lo: int = 120, hi: int = 280) -> List[str]:
    """按句读切 120–280 中文字的选段（零随机；纯确定性贪心累加）。"""
    # 先把换行/空白折叠，再按句读断句
    flat = re.sub(r"[ \t\u3000]+", "", text).replace("\n", "")
    sentences: List[str] = []
    buf = ""
    for ch in flat:
        buf += ch
        if ch in _SENT_END and len(buf) >= 12:
            sentences.append(buf)
            buf = ""
    if buf:
        sentences.append(buf)
    out: List[str] = []
    cur = ""
    for sent in sentences:
        if cjk_count(sent) == 0:
            continue
        if cjk_count(cur) + cjk_count(sent) <= hi:
            cur += sent
            continue
        if cjk_count(cur) >= lo:
            out.append(cur)
            cur = ""
            if cjk_count(sent) <= hi:
                cur = sent
            else:
                out.extend(_hard_split(sent, lo, hi))
        else:
            merged = cur + sent
            if cjk_count(merged) <= hi:
                cur = merged
            else:
                if cur:
                    out.append(cur + sent[: max(0, hi - cjk_count(cur))])
                rest = sent[max(0, hi - cjk_count(cur)):]
                cur = ""
                out.extend(_hard_split(rest, lo, hi))
    if cjk_count(cur) >= lo:
        out.append(cur)
    return [s for s in out if lo <= cjk_count(s) <= hi]


def _hard_split(text: str, lo: int, hi: int) -> List[str]:
    """超长句按 `hi` 硬切（保序、零随机）。"""
    out: List[str] = []
    i = 0
    while i < len(text):
        piece = text[i : i + hi]
        if cjk_count(piece) >= lo:
            out.append(piece)
        i += hi
    return out


# --------------------------------------------------------------------------- #
# 3. 选段级切分 / 名字抹除校验 / 物象陷阱对抗样本
# --------------------------------------------------------------------------- #
def _segments_of_works(units: Sequence[Tuple[str, str]]) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    for title, body in units:
        for seg in segment_work(body):
            out.append((title, seg))
    return out


def _contains_any(text: str, needles: Iterable[str]) -> bool:
    return any(n and n in text for n in needles)


def split_works_at_work_level(
    units: Sequence[Tuple[str, str]], test_every: int = 4
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]], List[str], List[str]]:
    """**按单篇作品**隔离切分：`blake2b(title)` 排序后每 `test_every` 篇取 1 篇到测试集。"""
    titles = sorted({t for (t, _b) in units}, key=lambda t: b2hex(t))
    if len(titles) < 4:
        return list(units), [], titles, []
    test_works = titles[:: max(1, int(test_every))]
    test_set = set(test_works)
    train = [(t, b) for (t, b) in units if t not in test_set]
    test = [(t, b) for (t, b) in units if t in test_set]
    return train, test, [t for t in titles if t not in test_set], test_works


def char_document_frequencies(segments: Sequence[str], top: int = 80) -> List[str]:
    """纯统计的「虚词代理」：按**含该字的选段数**取 top-k 单字（零手写停用词表）。"""
    df: Dict[str, int] = {}
    for seg in segments:
        for ch in set(_CJK.findall(seg)):
            df[ch] = df.get(ch, 0) + 1
    ordered = sorted(df.items(), key=lambda kv: (-kv[1], kv[0]))
    return [ch for (ch, _n) in ordered[: int(top)]]


def bigram_document_frequencies(segments: Sequence[str]) -> Dict[str, int]:
    df: Dict[str, int] = {}
    for seg in segments:
        chars = _CJK.findall(seg)
        seen = set()
        for i in range(len(chars) - 1):
            bg = chars[i] + chars[i + 1]
            if bg not in seen:
                seen.add(bg)
                df[bg] = df.get(bg, 0) + 1
    return df


def exclusive_bigrams(
    own: Sequence[str], others: Sequence[str], stop_chars: Sequence[str],
    min_ratio: float = 0.25, limit: int = 120,
) -> List[str]:
    """该作者**专属**的 2-gram 物象候选（在别人训练集里出现次数严格 0，且不含虚词代理字）。"""
    own_df = bigram_document_frequencies(own)
    other_df = bigram_document_frequencies(others)
    stop = set(stop_chars)
    need = max(2, int(round(min_ratio * max(1, len(own)))))
    picks = [
        bg for (bg, n) in own_df.items()
        if n >= need and other_df.get(bg, 0) == 0
        and not any(ch in stop for ch in bg)
        and len(set(bg)) == len(bg)
    ]
    return sorted(picks, key=lambda bg: (-own_df[bg], b2hex(bg)))[: int(limit)]


def _content_positions(text: str, stop_chars: Sequence[str]) -> List[int]:
    """可替换的 2-gram 起点：两字皆非虚词代理字且互异（保证句式/虚词/标点原封不动）。"""
    stop = set(stop_chars)
    nums = [i for (i, ch) in enumerate(text) if _CJK.match(ch)]
    out: List[int] = []
    for k in range(len(nums) - 1):
        i, j = nums[k], nums[k + 1]
        if j != i + 1:
            continue
        a, b = text[i], text[j]
        if a in stop or b in stop or a == b:
            continue
        out.append(i)
    return out


def make_object_trap(
    base: str, donor_words: Sequence[str], donor_author: str, seed: str,
    stop_chars: Sequence[str], n_inject: int = 3,
) -> Optional[Dict[str, object]]:
    """把 `donor_words`（捐赠作者专属物象）逐字替换进 `base`：**只换 2 字实词位**，虚词/句式/标点零改动。"""
    positions = _content_positions(base, stop_chars)
    if not positions or not donor_words:
        return None
    # 捐赠词：按 `blake2b(seed|词)` 的确定序在专属词表里取互异词（零随机源）
    pool = sorted(donor_words, key=lambda w: b2hex(f"{seed}|{w}"))
    order = sorted(range(len(positions)), key=lambda k: b2hex(f"{seed}|pos|{k}"))
    used: List[Tuple[int, str]] = []
    for k in order:
        if len(used) >= int(n_inject) or len(used) >= len(pool):
            break
        pos = positions[k]
        if any(abs(pos - p) < 3 for (p, _w) in used):
            continue
        used.append((pos, pool[len(used)]))
    if not used:
        return None
    chars = list(base)
    for pos, word in used:
        chars[pos] = word[0]
        chars[pos + 1] = word[1]
    return {
        "text": "".join(chars),
        "injected_words": [w for (_p, w) in used],
        "injected_positions": [p for (p, _w) in used],
        "injected_object_donor_author": donor_author,
        "base_text_sha256": sha256_text(base),
        "base_cjk_len": cjk_count(base),
        "trap_cjk_len": cjk_count("".join(chars)),
    }


# --------------------------------------------------------------------------- #
# 4. 作者语料装配：作品级切分 → 选段 → 名字抹除断言 → 物象陷阱
# --------------------------------------------------------------------------- #
MAX_TRAIN_PER_AUTHOR = 60
MAX_TEST_PER_AUTHOR = 20


def _collect_author_units() -> Tuple[Dict[str, Dict[str, object]], List[Dict[str, object]]]:
    per_author: Dict[str, Dict[str, object]] = {}
    page_log: List[Dict[str, object]] = []
    for author, index_page, cats in AUTHORS:
        try:
            works = author_works(author, index_page, cats)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] 作者 {author} 抓取失败: {type(exc).__name__}: {exc}", file=sys.stderr)
            works = []
        units: List[Tuple[str, str]] = []
        for title, plain in works:
            units.extend(work_units(title, plain))
        per_author[author] = {"units": units, "works": [t for (t, _b) in works]}
        page_log.append({"author": author, "index_page": index_page, "categories": list(cats),
                         "num_pages": len(works), "num_work_units": len(units),
                         "sample_titles": [t for (t, _b) in works][:25]})
        print(f"[authors] {author}: pages={len(works)} units={len(units)}")
    if not any(d["units"] for d in per_author.values()):
        raise SystemExit(
            "[FATAL] 作者语料全部不可达（zh.wikisource）——按 TO_ACT 铁律直接中止，绝不造假语料。"
        )
    return per_author, page_log


def build_authors_dataset() -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """抓取 → 作品级切分 → 选段 → 名字抹除断言 → 物象陷阱对抗集。"""
    all_aliases = sorted({a for vals in AUTHOR_ALIASES.values() for a in vals})
    per_author, page_log = _collect_author_units()

    records: List[Dict[str, object]] = []
    split_log: Dict[str, Dict[str, object]] = {}
    train_texts: Dict[str, List[str]] = {}
    test_texts: Dict[str, List[str]] = {}
    seen_hashes: Dict[str, str] = {}
    dropped_name = 0
    dropped_dup = 0

    for author in sorted(per_author):
        units = per_author[author]["units"]
        if not units:
            split_log[author] = {"train_works": [], "test_works": [], "train_segments": 0,
                                 "test_segments": 0, "works_disjoint": True, "status": "no_works"}
            train_texts[author], test_texts[author] = [], []
            continue
        train_u, test_u, train_w, test_w = split_works_at_work_level(units)
        own_titles = {t.split("#")[0] for (t, _b) in units}
        payload: Dict[str, List[str]] = {"train": [], "test": []}
        for split, pool in (("train", train_u), ("test", test_u)):
            for _title, body in _segments_of_works(pool):
                seg = str(body)
                if _contains_any(seg, all_aliases) or _contains_any(seg, own_titles):
                    dropped_name += 1
                    continue
                key = sha256_text(seg)
                if key in seen_hashes:
                    dropped_dup += 1
                    continue
                seen_hashes[key] = author
                payload[split].append(seg)
        for split, cap in (("train", MAX_TRAIN_PER_AUTHOR), ("test", MAX_TEST_PER_AUTHOR)):
            ordered = sorted(payload[split], key=lambda s: b2hex(s))[: int(cap)]
            records.extend(
                {
                    "id": f"{author}:{split}:{i:03d}",
                    "author": author,
                    "split": split,
                    "work": "",
                    "text": seg,
                    "cjk_len": cjk_count(seg),
                    "kind": "genuine",
                    "source": "zh.wikisource",
                }
                for i, seg in enumerate(ordered)
            )
            payload[split] = ordered
        train_texts[author] = payload["train"]
        test_texts[author] = payload["test"]
        split_log[author] = {
            "train_works": train_w, "test_works": test_w,
            "train_segments": len(payload["train"]), "test_segments": len(payload["test"]),
            "works_disjoint": bool(set(train_w).isdisjoint(set(test_w))),
            "status": "ok" if payload["train"] and payload["test"] else "insufficient",
        }

    return _finish_authors(records, split_log, train_texts, test_texts, seen_hashes,
                           dropped_name, dropped_dup, all_aliases, page_log)


def _finish_authors(
    records: List[Dict[str, object]],
    split_log: Dict[str, Dict[str, object]],
    train_texts: Dict[str, List[str]],
    test_texts: Dict[str, List[str]],
    seen_hashes: Dict[str, str],
    dropped_name: int,
    dropped_dup: int,
    all_aliases: Sequence[str],
    page_log: List[Dict[str, object]],
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """物象陷阱构造 + 统计汇总（与抓取解耦，便于离线复算）。"""
    stop_chars = char_document_frequencies([s for v in train_texts.values() for s in v], top=80)
    exclusive = {
        a: exclusive_bigrams(
            train_texts[a],
            [s for b, v in train_texts.items() if b != a for s in v],
            stop_chars,
        )
        for a in sorted(train_texts)
    }
    traps: List[Dict[str, object]] = []
    for target in sorted(test_texts):
        donor_authors = [b for b in sorted(test_texts) if b != target and exclusive.get(b)]
        if not donor_authors:
            continue
        for idx, seg in enumerate(test_texts[target][:6]):
            donor = donor_authors[idx % len(donor_authors)]
            trap = make_object_trap(seg, exclusive[donor], donor, seed=f"{target}|{idx}",
                                    stop_chars=stop_chars, n_inject=3)
            if trap is None:
                continue
            traps.append({
                "id": f"trap:{target}:{len(traps):03d}",
                "author": target,
                "true_style_author": target,
                "split": "trap",
                "work": "",
                "kind": "object_trap",
                "cjk_len": int(trap["trap_cjk_len"]),
                "source": f"zh.wikisource + {donor} exclusive bigrams",
                **trap,
            })
    records.extend(traps)
    genuine = [r for r in records if r.get("kind") == "genuine"]
    stats: Dict[str, object] = {
        "authors": sorted(train_texts.keys()),
        "splits": split_log,
        "num_genuine_segments": len(genuine),
        "num_train_segments": sum(1 for r in genuine if r["split"] == "train"),
        "num_test_segments": sum(1 for r in genuine if r["split"] == "test"),
        "num_object_trap_samples": len(traps),
        "author_name_occurrences_total": int(
            sum(1 for r in records if _contains_any(str(r.get("text", "")), all_aliases))
        ),
        "dropped_for_name_or_title": int(dropped_name),
        "dropped_duplicate_segments": int(dropped_dup),
        "unique_segment_hashes": len(seen_hashes),
        "stop_char_proxy_top80": "".join(stop_chars),
        "exclusive_bigram_counts": {a: len(v) for a, v in exclusive.items()},
        "exclusive_bigram_samples": {a: v[:12] for a, v in exclusive.items()},
        "num_works_disjoint_violations": int(
            sum(1 for d in split_log.values() if d.get("works_disjoint") is False)
        ),
        "pages": page_log,
    }
    return records, stats



# --------------------------------------------------------------------------- #
# 5. 知识图谱语料：LAMA/ConceptNet（en） + Wikidata SPARQL（zh）
# --------------------------------------------------------------------------- #
KG_DOMAIN_BY_PROPERTY = {
    "P36": "geography_org", "P37": "geography_org", "P17": "geography_org",
    "P30": "geography_org", "P47": "geography_org",
    "P31": "taxonomy_role", "P106": "taxonomy_role", "P171": "taxonomy_role",
    "P279": "taxonomy_role", "P27": "taxonomy_role",
}
WD_QUERIES: Sequence[Dict[str, object]] = (
    {"name": "sovereign_state", "cls": "wd:Q3624078",
     "props": ("wdt:P36", "wdt:P37", "wdt:P30", "wdt:P47"), "limit": 320},
    {"name": "country", "cls": "wd:Q6256",
     "props": ("wdt:P36", "wdt:P37", "wdt:P30"), "limit": 260},
    {"name": "city", "cls": "wd:Q515",
     "props": ("wdt:P17", "wdt:P30"), "limit": 260},
    {"name": "animal", "cls": "wd:Q729",
     "props": ("wdt:P171", "wdt:P31"), "limit": 260},
)


def _lama_zip_path() -> str:
    path = os.path.join(DL_DIR, "LAMA_data.zip")
    if not os.path.isfile(path) or os.path.getsize(path) < 1000:
        print("[kg] 下载 LAMA data.zip (≈75 MB, 首次一次) …")
        raw = http_get(LAMA_ZIP_URL, timeout=600)
        with open(path, "wb") as f:
            f.write(raw)
    return path


def _load_lama_relations(zf: zipfile.ZipFile) -> Dict[str, Dict[str, str]]:
    """`data/relations.jsonl`：真实 P-id → 官方英文标签 / 模板（零手工词表）。"""
    meta: Dict[str, Dict[str, str]] = {}
    if "data/relations.jsonl" not in zf.namelist():
        return meta
    with zf.open("data/relations.jsonl") as fh:
        for raw in io.TextIOWrapper(fh, encoding="utf-8"):
            raw = raw.strip()
            if not raw:
                continue
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError:
                continue
            pid = str(rec.get("relation") or "").strip()
            if pid:
                meta[pid] = {"label": str(rec.get("label") or pid).strip(),
                             "template": str(rec.get("template") or "").strip()}
    return meta


def _select_relations_by_entity_reuse(
    groups: Dict[str, Sequence[Tuple[str, str]]], k: int
) -> Tuple[List[str], set]:
    """**零语义**关系选择：贪心最大化「实体复用」。

    先取实体数最多的关系，随后每步取与**已选关系共享实体最多**的关系（并列按 `b2hex` 定序）。
    目的是让真实长尾切片里存在可学习的跨关系共享结构（否则每条关系都是孤立星型，图册
    只能记忆、无法泛化）。返回 `(选中关系, 出现在 >=2 条选中关系里的主语集合)`。
    """
    ent_sets = {r: {str(s) for (s, _o) in rows} for (r, rows) in groups.items() if rows}
    if not ent_sets:
        return [], set()
    order = sorted(ent_sets, key=lambda r: (-len(ent_sets[r]), b2hex(r)))
    chosen: List[str] = [order[0]]
    covered: set = set(ent_sets[order[0]])
    while len(chosen) < min(int(k), len(order)):
        best_name: Optional[str] = None
        best_key: Optional[Tuple[int, int, str]] = None
        for cand in order:
            if cand in chosen:
                continue
            overlap = len(ent_sets[cand] & covered)
            key = (-overlap, -len(ent_sets[cand]), b2hex(cand))
            if best_key is None or key < best_key:
                best_name, best_key = cand, key
        if best_name is None:
            break
        chosen.append(best_name)
        covered |= ent_sets[best_name]
    shared: set = set()
    for idx, rel in enumerate(chosen):
        for other in chosen[idx + 1:]:
            shared |= ent_sets[rel] & ent_sets[other]
    return chosen, shared
def _cap_pairs(
    pairs: Sequence[Tuple[str, str]], cap: int, shared_subjects: set
) -> List[Tuple[str, str]]:
    """按关系截断：**优先保留跨关系复用实体**（长尾图册的可学习骨架），其余 `b2hex` 定序补齐。"""
    uniq = sorted(set(pairs), key=lambda so: b2hex(f"{so[0]}|{so[1]}"))
    keep = [so for so in uniq if str(so[0]) in shared_subjects]
    rest = [so for so in uniq if str(so[0]) not in shared_subjects]
    return (keep + rest)[: int(cap)]


def fetch_lama_trex(
    max_relations: int = 12, max_per_relation: int = 70,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """LAMA/T-REx（真实英文百科）：关系名 = `data/relations.jsonl` 里的官方英文标签。"""
    path = _lama_zip_path()
    groups: Dict[str, List[Tuple[str, str]]] = {}
    pid_of: Dict[str, str] = {}
    with zipfile.ZipFile(path) as zf:
        rel_meta = _load_lama_relations(zf)
        members = sorted(
            n for n in zf.namelist()
            if n.startswith("data/TREx/") and n.endswith(".jsonl")
        )
        for member in members:
            pid = os.path.basename(member)[: -len(".jsonl")].strip()
            if not pid:
                continue
            label = str((rel_meta.get(pid) or {}).get("label") or pid).strip()
            relation = f"T-REx/{label}"
            if relation in pid_of and pid_of[relation] != pid:
                relation = f"T-REx/{label} ({pid})"
            pid_of[relation] = pid
            bucket = groups.setdefault(relation, [])
            with zf.open(member) as fh:
                for raw in io.TextIOWrapper(fh, encoding="utf-8"):
                    raw = raw.strip()
                    if not raw:
                        continue
                    try:
                        rec = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    sub = str(rec.get("sub_label") or "").strip()
                    obj = str(rec.get("obj_label") or "").strip()
                    if not sub or not obj or sub == obj:
                        continue
                    bucket.append((sub, obj))
    chosen, shared = _select_relations_by_entity_reuse(groups, max_relations)
    facts: List[Dict[str, object]] = []
    per_rel: Dict[str, int] = {}
    for relation in sorted(chosen):
        pid = pid_of.get(relation, "")
        picked = _cap_pairs(groups.get(relation, []), max_per_relation, shared)
        per_rel[relation] = len(picked)
        domain = KG_DOMAIN_BY_PROPERTY.get(
            pid, "fold_" + str(int(b2hex(relation)[:4], 16) % 3)
        )
        facts.extend(
            {"subject": sub, "relation": relation, "object": obj, "domain": domain,
             "lang": "en", "source": f"LAMA/TREx/{pid}"}
            for (sub, obj) in picked
        )
    meta = {"relations": per_rel, "num_candidate_relations": len(groups),
            "shared_subjects_selected": len(shared),
            "url": LAMA_ZIP_URL, "has_relation_labels": bool(rel_meta)}
    return facts, meta


def fetch_lama_conceptnet(
    max_relations: int = 8, max_per_relation: int = 60,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """LAMA/ConceptNet：关系名 = 真实 `pred` 字段（`HasSubevent` 等），而非文件名。"""
    path = _lama_zip_path()
    groups: Dict[str, List[Tuple[str, str]]] = {}
    with zipfile.ZipFile(path) as zf:
        members = sorted(
            n for n in zf.namelist()
            if n.startswith("data/ConceptNet/") and n.endswith(".jsonl")
        )
        for member in members:
            with zf.open(member) as fh:
                for raw in io.TextIOWrapper(fh, encoding="utf-8"):
                    raw = raw.strip()
                    if not raw:
                        continue
                    try:
                        rec = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    pred = str(rec.get("pred") or "").strip()
                    sub = str(rec.get("sub_label") or rec.get("sub") or "").strip()
                    obj = str(rec.get("obj_label") or rec.get("obj") or "").strip()
                    if not pred or not sub or not obj or sub == obj:
                        continue
                    groups.setdefault(pred, []).append((sub, obj))
    chosen, shared = _select_relations_by_entity_reuse(groups, max_relations)
    facts: List[Dict[str, object]] = []
    per_rel: Dict[str, int] = {}
    for pred in sorted(chosen):
        relation = f"ConceptNet/{pred}"
        picked = _cap_pairs(groups.get(pred, []), max_per_relation, shared)
        per_rel[relation] = len(picked)
        facts.extend(
            {"subject": sub, "relation": relation, "object": obj,
             "domain": "commonsense", "lang": "en", "source": f"LAMA/ConceptNet/{pred}"}
            for (sub, obj) in picked
        )
    meta = {"relations": per_rel, "num_candidate_relations": len(groups), "url": LAMA_ZIP_URL}
    return facts, meta




def fetch_wikidata_zh() -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """Wikidata SPARQL：真实中文（`zh` 标签）百科事实，关系名 = 属性真实 zh 标签。"""
    facts: List[Dict[str, object]] = []
    log: List[Dict[str, object]] = []
    for spec in WD_QUERIES:
        props = " ".join(str(p) for p in spec["props"])
        query = (
            "SELECT ?sLabel ?p ?pLabel ?oLabel WHERE {"
            f" ?s wdt:P31 {spec['cls']} ."
            f" VALUES ?p {{ {props} }}"
            " ?s ?p ?o . FILTER(isIRI(?o))"
            ' SERVICE wikibase:label { bd:serviceParam wikibase:language "zh". }'
            f" }} LIMIT {int(spec['limit'])}"
        )
        cache = os.path.join(DL_DIR, f"wd_{spec['name']}.json")
        try:
            if os.path.isfile(cache):
                with open(cache, "r", encoding="utf-8") as f:
                    payload = json.load(f)
            else:
                url = WD_SPARQL + "?format=json&query=" + urllib.parse.quote(query)
                payload = json.loads(http_get(url, timeout=240).decode("utf-8"))
                with open(cache, "w", encoding="utf-8") as f:
                    json.dump(payload, f, ensure_ascii=False)
        except Exception as exc:  # noqa: BLE001
            log.append({"query": spec["name"], "error": f"{type(exc).__name__}: {exc}"})
            continue
        rows = (payload.get("results") or {}).get("bindings") or []
        kept = 0
        for row in rows:
            sub = str(row.get("sLabel", {}).get("value", "")).strip()
            rel = str(row.get("pLabel", {}).get("value", "")).strip()
            obj = str(row.get("oLabel", {}).get("value", "")).strip()
            pid = str(row.get("p", {}).get("value", "")).rsplit("/", 1)[-1]
            if not sub or not rel or not obj or sub == obj:
                continue
            if rel.upper() == pid.upper() or re.fullmatch(r"Q\d+", rel):
                continue  # 属性标签缺失 ⇒ 关系名不可用
            facts.append({
                "subject": sub, "relation": rel, "object": obj,
                "domain": KG_DOMAIN_BY_PROPERTY.get(pid, "taxonomy_role"),
                "lang": "zh", "source": f"Wikidata/SPARQL/{spec['name']}/{pid}",
            })
            kept += 1
        log.append({"query": spec["name"], "class": spec["cls"], "rows": len(rows),
                    "kept": kept, "sparql": query})
        print(f"[kg] wikidata {spec['name']}: rows={len(rows)} kept={kept}")
    meta = {"endpoint": WD_SPARQL, "queries": log}
    return facts, meta



# --------------------------------------------------------------------------- #
# 6. 确定性切片（防泄露划分）
# --------------------------------------------------------------------------- #
def _percentiles(values: Sequence[int]) -> Dict[str, float]:
    if not values:
        return {"min": 0, "median": 0, "p95": 0, "max": 0}
    vals = sorted(int(v) for v in values)

    def pick(q: float) -> int:
        idx = min(len(vals) - 1, max(0, int(round(q * (len(vals) - 1)))))
        return int(vals[idx])

    return {"min": vals[0], "median": pick(0.5), "p95": pick(0.95), "max": vals[-1]}


def _clean_pool(
    facts: Sequence[Dict[str, object]], min_facts_per_relation: int
) -> List[Dict[str, object]]:
    """清洗：去空、去自环、三元组去重（保留 `b2hex` 最小来源）+ 关系频次过滤。"""
    best: Dict[Tuple[str, str, str], Dict[str, object]] = {}
    for rec in facts:
        key = (str(rec["subject"]).strip(), str(rec["relation"]).strip(), str(rec["object"]).strip())
        if not all(key) or key[0] == key[2]:
            continue
        tag = b2hex(list(key))
        prev = best.get(key)
        if prev is None or tag < str(prev["_tag"]):
            best[key] = dict(rec, _tag=tag)
    pool = list(best.values())
    rel_counts: Dict[str, int] = {}
    for rec in pool:
        rel_counts[str(rec["relation"])] = rel_counts.get(str(rec["relation"]), 0) + 1
    keep_rel = {r for (r, n) in rel_counts.items() if int(n) >= int(min_facts_per_relation)}
    return [rec for rec in pool if str(rec["relation"]) in keep_rel]


def _split_facts(
    pool: Sequence[Dict[str, object]], n_inductive: int, holdout_entities: int, cap_per_relation: int
) -> Dict[str, object]:
    """多属性实体 → 冷启动实体 / 留出键 / 训练事实（全部 `b2hex` 定序）。"""
    ent_rels: Dict[str, set] = {}
    for rec in pool:
        ent_rels.setdefault(str(rec["subject"]), set()).add(str(rec["relation"]))
    multi = sorted((e for (e, rs) in ent_rels.items() if len(rs) >= 3), key=lambda e: b2hex(e))
    inductive = multi[: int(n_inductive)]
    ind_set = set(inductive)
    trans_pool = [e for e in multi if e not in ind_set][: int(holdout_entities)]
    by_entity: Dict[str, List[Dict[str, object]]] = {}
    for rec in pool:
        by_entity.setdefault(str(rec["subject"]), []).append(rec)
    heldout: List[Dict[str, object]] = []
    held_keys = set()
    for entity in trans_pool:
        cands = sorted(by_entity.get(entity, []), key=lambda r: b2hex([r["relation"], r["object"]]))
        for rec in cands:
            k = (entity, str(rec["relation"]))
            if k in held_keys:
                continue
            held_keys.add(k)
            heldout.append(dict(rec, split="transductive_test"))
            break
    train_all = [
        dict(rec, split="train") for rec in pool
        if str(rec["subject"]) not in ind_set
        and (str(rec["subject"]), str(rec["relation"])) not in held_keys
    ]
    per_rel: Dict[str, List[Dict[str, object]]] = {}
    for rec in train_all:
        per_rel.setdefault(str(rec["relation"]), []).append(rec)
    train_facts: List[Dict[str, object]] = []
    for relation in sorted(per_rel):
        rows = sorted(per_rel[relation], key=lambda r: b2hex([r["subject"], r["object"]]))
        train_facts.extend(rows[: int(cap_per_relation)])
    inductive_rows: List[Dict[str, object]] = []
    for entity in inductive:
        rows = sorted(by_entity.get(entity, []), key=lambda r: b2hex([r["relation"], r["object"]]))
        if len(rows) < 3:
            continue
        context = rows[: min(4, max(2, len(rows) - 1))]
        ctx_rels = {str(r["relation"]) for r in context}
        hidden = [r for r in rows if str(r["relation"]) not in ctx_rels] or rows[len(context):]
        inductive_rows.append({
            "entity": entity,
            "context_facts": [[entity, str(r["relation"]), str(r["object"])] for r in context],
            "query_facts": [[entity, str(r["relation"]), str(r["object"])] for r in hidden[:2]],
        })
    return {"multi": multi, "inductive": inductive_rows, "heldout": heldout,
            "held_keys": held_keys, "train": train_facts, "by_entity": by_entity}


def slice_kg(
    facts: Sequence[Dict[str, object]],
    min_facts_per_relation: int = 30,
    train_cap_per_relation: int = 70,
    n_inductive: int = 40,
    holdout_entities: int = 220,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """按 TO_ACT §1.1.2 做确定性防泄露划分（全部 `blake2b` 排序，零随机）。"""
    pool = _clean_pool(facts, min_facts_per_relation)
    parts = _split_facts(pool, n_inductive, holdout_entities, train_cap_per_relation)
    train_facts: List[Dict[str, object]] = parts["train"]  # type: ignore[assignment]
    heldout: List[Dict[str, object]] = parts["heldout"]  # type: ignore[assignment]
    held_keys = parts["held_keys"]
    train_keys = {(str(r["subject"]), str(r["relation"])) for r in train_facts}
    train_entities = {str(r["subject"]) for r in train_facts}
    ind_set = {str(row["entity"]) for row in parts["inductive"]}  # type: ignore[union-attr]
    leak_trans = sorted(k for k in held_keys if k in train_keys)
    leak_ind = sorted(ind_set & train_entities)
    assert not leak_trans, f"防泄露断言失败：留出键出现在训练集 {leak_trans[:5]}"
    assert not leak_ind, f"防泄露断言失败：冷启动实体出现在训练集 {leak_ind[:5]}"
    subj_deg: Dict[str, int] = {}
    ans_deg: Dict[str, int] = {}
    rel_train: Dict[str, int] = {}
    domains: Dict[str, int] = {}
    langs: Dict[str, int] = {}
    for rec in train_facts:
        subj_deg[str(rec["subject"])] = subj_deg.get(str(rec["subject"]), 0) + 1
        ans_deg[str(rec["object"])] = ans_deg.get(str(rec["object"]), 0) + 1
        rel_train[str(rec["relation"])] = rel_train.get(str(rec["relation"]), 0) + 1
        domains[str(rec["domain"])] = domains.get(str(rec["domain"]), 0) + 1
        langs[str(rec["lang"])] = langs.get(str(rec["lang"]), 0) + 1
    stats: Dict[str, object] = {
        "num_pool_facts": len(pool),
        "num_train_facts": len(train_facts),
        "num_transductive_test_facts": len(heldout),
        "num_inductive_entities": len(parts["inductive"]),  # type: ignore[arg-type]
        "num_relations_train": len(rel_train),
        "relations_train": dict(sorted(rel_train.items())),
        "num_entities_train": len(train_entities),
        "num_multi_attribute_entities": len(parts["multi"]),  # type: ignore[arg-type]
        "entity_degree": _percentiles(list(subj_deg.values())),
        "answer_degree": _percentiles(list(ans_deg.values())),
        "domains_train": dict(sorted(domains.items())),
        "langs_train": dict(sorted(langs.items())),
        "holdout_ratio": round(len(heldout) / max(1, len(train_facts) + len(heldout)), 4),
        "leakage_transductive_keys_in_train": len(leak_trans),
        "leakage_inductive_entities_in_train": len(leak_ind),
    }
    data = {
        "train_facts": [[str(r["subject"]), str(r["relation"]), str(r["object"])] for r in train_facts],
        "transductive_test_facts": [
            [str(r["subject"]), str(r["relation"]), str(r["object"])] for r in heldout
        ],
        "inductive_entities": parts["inductive"],
        "domain_of": {str(r["subject"]): str(r["domain"]) for r in train_facts},
    }
    return data, stats


# --------------------------------------------------------------------------- #
# 7. 落盘与清单
# --------------------------------------------------------------------------- #
def write_jsonl(path: str, rows: Sequence[Dict[str, object]]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _lang_of(text: str) -> str:
    return "zh" if any("\u4e00" <= ch <= "\u9fff" for ch in text) else "en"


def main() -> int:
    ensure_dirs()
    fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print("[zeta-fetch] 目标目录:", OUT_DIR)

    trex_facts, trex_meta = fetch_lama_trex()
    print(f"[kg] LAMA/T-REx: {len(trex_facts)} 条, 关系 {len(trex_meta['relations'])}"
          f" (候选 {trex_meta['num_candidate_relations']}, 复用实体 {trex_meta['shared_subjects_selected']})")
    cn_facts, cn_meta = fetch_lama_conceptnet()
    print(f"[kg] LAMA/ConceptNet: {len(cn_facts)} 条, 关系 {len(cn_meta['relations'])}"
          f" (候选 {cn_meta['num_candidate_relations']})")
    wd_facts, wd_meta = fetch_wikidata_zh()
    print(f"[kg] Wikidata zh: {len(wd_facts)} 条")
    kg_facts = list(trex_facts) + list(cn_facts) + list(wd_facts)
    num_rel = len({str(f["relation"]) for f in kg_facts})
    print(f"[kg] 合计原始三元组 {len(kg_facts)} 条 / 关系 {num_rel}")
    if num_rel < 10:
        raise SystemExit(
            f"[FATAL] 真实 KG 关系种类不足（仅 {num_rel} < 10）——按铁律中止，绝不造假。"
        )

    if len(kg_facts) < 1200:
        raise SystemExit(
            f"[FATAL] 真实 KG 语料不足（仅 {len(kg_facts)} 条 < 1200）——按铁律中止，绝不造假。"
        )
    kg_data, kg_stats = slice_kg(kg_facts)
    provenance = {(str(f["subject"]), str(f["relation"]), str(f["object"])): f for f in kg_facts}
    kg_rows: List[Dict[str, object]] = []
    for split, key in (("train", "train_facts"), ("transductive_test", "transductive_test_facts")):
        for (s, r, o) in kg_data[key]:  # type: ignore[index]
            src = provenance.get((str(s), str(r), str(o)), {})
            kg_rows.append({
                "subject": s, "relation": r, "object": o, "split": split,
                "domain": str(src.get("domain", "commonsense")),
                "lang": str(src.get("lang", _lang_of(f"{s}{r}{o}"))),
                "source": str(src.get("source", "")),
            })
    kg_path = os.path.join(OUT_DIR, "gap6_kg_real.jsonl")
    write_jsonl(kg_path, kg_rows)
    ind_rows = [
        {
            "entity": str(row["entity"]),
            "context_facts": row["context_facts"],
            "query_facts": row["query_facts"],
        }
        for row in kg_data["inductive_entities"]  # type: ignore[index]
    ]
    ind_path = os.path.join(OUT_DIR, "gap6_kg_inductive.jsonl")
    write_jsonl(ind_path, ind_rows)


    author_rows, author_stats = build_authors_dataset()
    author_path = os.path.join(OUT_DIR, "gap6_authors_real.jsonl")
    write_jsonl(author_path, author_rows)

    def samples(rows: Sequence[Dict[str, object]], n: int = 3) -> List[Dict[str, object]]:
        keys = ("subject", "relation", "object", "author", "true_style_author",
                "injected_object_donor_author", "text")
        return [{k: r[k] for k in keys if k in r} for r in rows[:n]]

    manifest: Dict[str, object] = {
        "generated_at_utc": fetched_at,
        "generator": "fetch_gap6_corpora.py (python stdlib only)",
        "real_corpus_only": True,
        "kg": {
            "path": "gap6_kg_real.jsonl",
            "sha256": sha256_file(kg_path),
            "bytes": os.path.getsize(kg_path),
            "num_rows": len(kg_rows),
            "sources": {"lama_trex": trex_meta, "lama_conceptnet": cn_meta,
                        "wikidata_sparql": wd_meta},
            "stats": kg_stats,
            "raw_samples": samples(kg_rows, 4),
        },
        "kg_inductive": {
            "path": "gap6_kg_inductive.jsonl",
            "sha256": sha256_file(ind_path),
            "num_rows": len(ind_rows),
        },
        "authors": {
            "path": "gap6_authors_real.jsonl",
            "sha256": sha256_file(author_path),
            "bytes": os.path.getsize(author_path),
            "num_rows": len(author_rows),
            "stats": author_stats,
            "raw_samples": samples([r for r in author_rows if r.get("kind") == "genuine"], 3),
            "trap_samples": samples([r for r in author_rows if r.get("kind") == "object_trap"], 3),
        },
    }
    manifest_path = os.path.join(OUT_DIR, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("\n[zeta-fetch] 完成")
    print(f"  KG     : {len(kg_rows)} 行 -> {kg_path}")
    print(f"           训练 {kg_stats['num_train_facts']} / 留出 "
          f"{kg_stats['num_transductive_test_facts']} / 冷启动实体 "
          f"{kg_stats['num_inductive_entities']} / 关系 {kg_stats['num_relations_train']} / 实体 "
          f"{kg_stats['num_entities_train']}")
    print(f"  作者   : {len(author_rows)} 行 -> {author_path}")
    print(f"           训练 {author_stats['num_train_segments']} / 测试 "
          f"{author_stats['num_test_segments']} / 陷阱 {author_stats['num_object_trap_samples']}"
          f" / 名字出现 {author_stats['author_name_occurrences_total']}")
    print(f"  manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())