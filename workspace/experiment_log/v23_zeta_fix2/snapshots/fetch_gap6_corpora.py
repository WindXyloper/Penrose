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
)
# Z-4：第 3 位公版中文作者按优先级**逐个尝试**，取首个真正满足
# `train_works >= 8 / test_works >= 3 / train_segments >= 40 / test_segments >= 15` 的作家
# （原 `老舍` 在该站只有 2 篇可用作品、0 测试段 ⇒ 3 分类退化成 2 分类）。
THIRD_AUTHOR_CANDIDATES: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = (
    ("郁达夫", "作者:郁達夫", ()),
    ("丰子恺", "作者:豐子愷", ()),
    ("冰心", "作者:冰心", ()),
    ("徐志摩", "作者:徐志摩", ()),
    ("沈从文", "作者:沈從文", ()),
)
AUTHOR_ALIASES: Dict[str, Tuple[str, ...]] = {
    "鲁迅": ("鲁迅", "魯迅", "周树人", "周樹人", "豫才", "豫山", "豫亭", "周樟壽", "周樟寿"),
    "朱自清": ("朱自清", "佩弦", "朱佩弦"),
    "老舍": ("老舍", "舒庆春", "舒慶春", "舒舍予", "絜青"),
    "郁达夫": ("郁达夫", "郁達夫", "达夫", "達夫", "郁文"),
    "丰子恺": ("丰子恺", "豐子愷", "子恺", "子愷", "丰仁"),
    "冰心": ("冰心", "謝婉瑩", "谢婉莹"),
    "徐志摩": ("徐志摩", "志摩", "徐章垿"),
    "沈从文": ("沈从文", "沈從文", "从文", "從文", "沈岳煥", "沈岳焕"),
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
    min_docs: int = 3, fallback_docs: int = 2, limit: int = 120,
) -> List[str]:
    r"""该作者**专属**的 2-gram 物象候选（在别人训练集里出现次数严格 0，且不含虚词代理字）。

    F-3 修正：旧口径 `min_ratio = 0.25`（要在 25% 选段出现）在 60 段/作者的语料上等价于
    `need = 15` 段，实测把朱自清/郁达夫压到 **0 个词**、鲁迅只剩 1 个（`先前`），导致
    「陷阱」全部只贴同一个词且全为单向。新口径改为**布尔存在性**：在本人 `>= min_docs`
    个选段出现、在另外两位作者的训练集里严格 0 次（零词频加权，`min_docs` 只是存在性谓词）；
    若不足 8 个再退到 `fallback_docs`。
    """
    own_df = bigram_document_frequencies(own)
    other_df = bigram_document_frequencies(others)
    stop = set(stop_chars)

    def _pick(need: int) -> List[str]:
        picks = [
            bg for (bg, n) in own_df.items()
            if n >= int(need) and other_df.get(bg, 0) == 0
            and not any(ch in stop for ch in bg)
            and len(set(bg)) == len(bg)
        ]
        return sorted(picks, key=lambda bg: (-own_df[bg], b2hex(bg)))[: int(limit)]

    picked = _pick(int(min_docs))
    if len(picked) < 8:
        picked = _pick(int(fallback_docs))
    return picked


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


def _author_units(
    author: str, index_page: str, cats: Sequence[str], *,
    max_works: int = 40, max_attempts: int = 140,
) -> Tuple[List[Tuple[str, str]], List[str]]:
    """抓一位作者 → `(work_units, works_titles)`（失败只告警，绝不编造）。"""
    try:
        works = author_works(author, index_page, cats,
                             max_works=max_works, max_attempts=max_attempts)
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] 作者 {author} 抓取失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        works = []
    units: List[Tuple[str, str]] = []
    for title, plain in works:
        units.extend(work_units(title, plain))
    return units, [t for (t, _b) in works]


def _build_author_split(
    author: str,
    units: Sequence[Tuple[str, str]],
    *,
    other_aliases: Sequence[str],
    all_aliases: Sequence[str],
    seen_hashes: Dict[str, str],
) -> Dict[str, object]:
    r"""作品级切分 → 选段 → **名字/互评/重复**过滤（Z-4 的互评剔除去在这里）。

    Z-4：`朱自清` 的训练集原本混入《魯迅先生的中國語文觀》《魯迅先生的雜感》这类**跨作者互评**
    篇目 —— 它们既是作者本人的文字、又以另一位目标作者为中心，会同时污染「文风」与
    「物象」两条路径。这里在**作品级**过滤：作品标题里出现任何**其他目标作者**姓名/笔名的
    篇目整篇丢弃，并逐条记入 `cross_author_reviews_dropped`。
    """
    if not units:
        return {
            "train": [], "test": [], "train_works": [], "test_works": [],
            "works_disjoint": True, "status": "no_works",
            "dropped_name": 0, "dropped_dup": 0, "cross_author_reviews_dropped": [],
            "num_units_all": 0, "num_units_kept": 0, "num_titles_all": 0,
        }
    titles = sorted({str(t) for (t, _b) in units})
    kept_units = [
        (t, b) for (t, b) in units if not _contains_any(str(t), other_aliases)
    ]
    cross_dropped = sorted({str(t) for (t, _b) in units if _contains_any(str(t), other_aliases)})
    train_u, test_u, train_w, test_w = split_works_at_work_level(kept_units)
    own_titles = {str(t).split("#")[0] for (t, _b) in kept_units}
    payload: Dict[str, List[str]] = {"train": [], "test": []}
    dropped_name = 0
    dropped_dup = 0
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
        payload[split] = sorted(payload[split], key=lambda s: b2hex(s))[: int(cap)]
    status = "ok" if payload["train"] and payload["test"] else "insufficient"
    return {
        "train": payload["train"],
        "test": payload["test"],
        "train_works": train_w,
        "test_works": test_w,
        "works_disjoint": bool(set(train_w).isdisjoint(set(test_w))),
        "status": status,
        "dropped_name": int(dropped_name),
        "dropped_dup": int(dropped_dup),
        "cross_author_reviews_dropped": cross_dropped,
        "num_units_all": int(len(units)),
        "num_units_kept": int(len(kept_units)),
        "num_titles_all": int(len(titles)),
    }


def _meets_author_thresholds(payload: Dict[str, object]) -> bool:
    r"""Z-4 硬门槛：`train_works>=8 / test_works>=3 / train_segments>=40 / test_segments>=15`。"""
    return bool(
        len(payload.get("train_works") or []) >= 8
        and len(payload.get("test_works") or []) >= 3
        and len(payload.get("train") or []) >= 40
        and len(payload.get("test") or []) >= 15
    )


def build_authors_dataset() -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """抓取 → 作品级切分 → 选段 → 名字抹除/互评剔除断言 → 物象陷阱对抗集。"""
    all_aliases = sorted({a for vals in AUTHOR_ALIASES.values() for a in vals})
    records: List[Dict[str, object]] = []
    split_log: Dict[str, Dict[str, object]] = {}
    train_texts: Dict[str, List[str]] = {}
    test_texts: Dict[str, List[str]] = {}
    seen_hashes: Dict[str, str] = {}
    page_log: List[Dict[str, object]] = []
    dropped_name = 0
    dropped_dup = 0
    third_attempts: List[Dict[str, object]] = []

    def _register(author: str, index_page: str, cats: Sequence[str],
                  payload: Dict[str, object], works: Sequence[str]) -> None:
        for split in ("train", "test"):
            for i, seg in enumerate(payload[split]):  # type: ignore[union-attr]
                records.append({
                    "id": f"{author}:{split}:{i:03d}",
                    "author": author,
                    "split": split,
                    "work": "",
                    "text": str(seg),
                    "cjk_len": cjk_count(str(seg)),
                    "kind": "genuine",
                    "source": "zh.wikisource",
                })
        train_texts[author] = [str(s) for s in payload["train"]]  # type: ignore[union-attr]
        test_texts[author] = [str(s) for s in payload["test"]]    # type: ignore[union-attr]
        split_log[author] = {
            "train_works": payload["train_works"], "test_works": payload["test_works"],
            "train_segments": len(train_texts[author]), "test_segments": len(test_texts[author]),
            "works_disjoint": payload["works_disjoint"], "status": payload["status"],
            "cross_author_reviews_dropped": payload.get("cross_author_reviews_dropped"),
            "num_units_all": payload.get("num_units_all"),
            "num_units_kept": payload.get("num_units_kept"),
        }
        page_log.append({
            "author": author, "index_page": index_page, "categories": list(cats),
            "num_pages": len(works), "num_work_units": payload.get("num_units_all"),
            "sample_titles": list(works)[:25],
        })

    # ---- 固定作者（鲁迅 / 朱自清：站点缓存已存在，不重复联网抓取）
    for author, index_page, cats in AUTHORS:
        units, works = _author_units(author, index_page, cats)
        other_aliases = sorted({
            x for name, vals in AUTHOR_ALIASES.items() if name != author for x in vals
        })
        payload = _build_author_split(
            author, units, other_aliases=other_aliases,
            all_aliases=all_aliases, seen_hashes=seen_hashes,
        )
        dropped_name += int(payload["dropped_name"])  # type: ignore[arg-type]
        dropped_dup += int(payload["dropped_dup"])    # type: ignore[arg-type]
        _register(author, index_page, cats, payload, works)
        print(f"[authors] {author}: pages={len(works)} units={payload.get('num_units_kept')}"
              f" train={len(train_texts[author])} test={len(test_texts[author])}")

    # ---- Z-4 第 3 位作者：按优先级逐个尝试，取首个真正达标的公版作家
    chosen_third = ""
    for candidate, index_page, cats in THIRD_AUTHOR_CANDIDATES:
        units, works = _author_units(
            candidate, index_page, cats, max_works=30, max_attempts=90
        )
        other_aliases = sorted({
            x for name, vals in AUTHOR_ALIASES.items() if name != candidate for x in vals
        })
        payload = _build_author_split(
            candidate, units, other_aliases=other_aliases,
            all_aliases=all_aliases, seen_hashes=seen_hashes,
        )
        ok = _meets_author_thresholds(payload)
        third_attempts.append({
            "candidate": candidate,
            "num_pages": len(works),
            "num_units": payload.get("num_units_all"),
            "train_works": len(payload.get("train_works") or []),
            "test_works": len(payload.get("test_works") or []),
            "train_segments": len(payload.get("train") or []),
            "test_segments": len(payload.get("test") or []),
            "accepted": bool(ok),
        })
        print(f"[authors] 候选 {candidate}: pages={len(works)}"
              f" train_works={len(payload.get('train_works') or [])}"
              f" test_works={len(payload.get('test_works') or [])}"
              f" train_seg={len(payload.get('train') or [])}"
              f" test_seg={len(payload.get('test') or [])} accepted={ok}")
        if not ok:
            # 未达标 ⇒ 该候选的选段全部撤回（绝不污染 3 分类干净性）
            for split in ("train", "test"):
                for seg in payload.get(split) or []:
                    seen_hashes.pop(sha256_text(str(seg)), None)
            continue
        dropped_name += int(payload["dropped_name"])  # type: ignore[arg-type]
        dropped_dup += int(payload["dropped_dup"])    # type: ignore[arg-type]
        _register(candidate, index_page, cats, payload, works)
        chosen_third = candidate
        break

    if not train_texts:
        raise SystemExit(
            "[FATAL] 作者语料全部不可达（zh.wikisource）——按铁律直接中止，绝不造假语料。"
        )
    bad = [a for (a, d) in split_log.items() if str(d.get("status")) != "ok"]
    if "鲁迅" not in train_texts or not chosen_third or bad:
        raise SystemExit(
            f"[FATAL] Z-4 断言失败：需至少 3 位真实作者（必含鲁迅）全部 status=ok；"
            f"实际 status≠ok = {bad}；第三位候选尝试 {third_attempts} —— 按铁律中止，绝不造假。"
        )

    return _finish_authors(
        records, split_log, train_texts, test_texts, seen_hashes,
        dropped_name, dropped_dup, all_aliases, page_log,
        third_attempts=third_attempts, chosen_third=chosen_third,
    )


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
    *,
    third_attempts: Sequence[Dict[str, object]] = (),
    chosen_third: str = "",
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
    trap_directions: Dict[str, int] = {}
    for target in sorted(test_texts):
        donor_authors = [b for b in sorted(test_texts) if b != target and exclusive.get(b)]
        if not donor_authors:
            continue
        for idx, seg in enumerate(test_texts[target]):
            donor = donor_authors[idx % len(donor_authors)]
            trap = make_object_trap(seg, exclusive[donor], donor, seed=f"{target}|{idx}",
                                    stop_chars=stop_chars, n_inject=3)
            if trap is None:
                continue
            key = f"{donor}->{target}"
            trap_directions[key] = trap_directions.get(key, 0) + 1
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
    luxun = next((a for a in train_texts if "迅" in a), "")
    luxun_trap_in = sum(
        n for (k, n) in trap_directions.items() if k.startswith(str(luxun) + "->")
    )
    luxun_trap_out = sum(
        n for (k, n) in trap_directions.items() if k.endswith("->" + str(luxun))
    )
    stats: Dict[str, object] = {
        "authors": sorted(train_texts.keys()),
        "chosen_third_author": str(chosen_third),
        "third_author_attempts": list(third_attempts),
        "splits": split_log,
        "num_genuine_segments": len(genuine),
        "num_train_segments": sum(1 for r in genuine if r["split"] == "train"),
        "num_test_segments": sum(1 for r in genuine if r["split"] == "test"),
        "num_object_trap_samples": len(traps),
        "num_trap_directions": len(trap_directions),
        "trap_directions": dict(sorted(trap_directions.items())),
        "num_traps_donated_by_luxun": int(luxun_trap_in),
        "num_traps_donated_to_luxun": int(luxun_trap_out),
        "author_name_occurrences_total": int(
            sum(1 for r in records if _contains_any(str(r.get("text", "")), all_aliases))
        ),
        "dropped_for_name_or_title": int(dropped_name),
        "dropped_duplicate_segments": int(dropped_dup),
        "cross_author_reviews_dropped_total": int(
            sum(len(d.get("cross_author_reviews_dropped") or []) for d in split_log.values())
        ),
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
def _relation_degree_within(
    groups: Dict[str, Sequence[Tuple[str, str]]], chosen: Sequence[str]
) -> Dict[str, int]:
    """**跨选中关系**统计每个主语的 `deg_rel(e)`（TO_ACT F-2：先汇总再切片，绝不盲截）。"""
    rel_of: Dict[str, set] = {}
    for rel in chosen:
        for (sub, _obj) in groups.get(rel, []):
            rel_of.setdefault(str(sub), set()).add(str(rel))
    return {e: len(rs) for (e, rs) in rel_of.items()}


def _cap_pairs(
    pairs: Sequence[Tuple[str, str]],
    cap: int,
    shared_subjects: set,
    degree: Optional[Dict[str, int]] = None,
    prefer_deg: int = 3,
) -> List[Tuple[str, str]]:
    r"""按关系截断，**分三档**（同一档内 `b2hex` 定序，零随机）：

    1. 档 0：`deg_rel(e) >= prefer_deg` 的真实多属性实体（F-2 的核心：这样抽走 1 个留出键后，
       该实体在训练集里仍有 `>= 2` 种关系，`unique_u` 才不会坍缩成 `0 + q_pulse`）；
    2. 档 1：出现在 `>= 2` 条选中关系里的复用实体；
    3. 档 2：其余长尾实体。
    """
    uniq = sorted(set(pairs), key=lambda so: b2hex(f"{so[0]}|{so[1]}"))
    deg = degree or {}

    def tier(so: Tuple[str, str]) -> int:
        sub = str(so[0])
        if int(deg.get(sub, 0)) >= int(prefer_deg):
            return 0
        return 1 if sub in shared_subjects else 2

    ordered = sorted(uniq, key=lambda so: (tier(so), b2hex(f"{so[0]}|{so[1]}")))
    return ordered[: int(cap)]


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
    degree = _relation_degree_within(groups, chosen)
    facts: List[Dict[str, object]] = []
    per_rel: Dict[str, int] = {}
    for relation in sorted(chosen):
        pid = pid_of.get(relation, "")
        picked = _cap_pairs(groups.get(relation, []), max_per_relation, shared, degree)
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
            "subjects_with_deg_rel_ge3": int(sum(1 for v in degree.values() if int(v) >= 3)),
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
    degree = _relation_degree_within(groups, chosen)
    facts: List[Dict[str, object]] = []
    per_rel: Dict[str, int] = {}
    for pred in sorted(chosen):
        relation = f"ConceptNet/{pred}"
        picked = _cap_pairs(groups.get(pred, []), max_per_relation, shared, degree)
        per_rel[relation] = len(picked)
        facts.extend(
            {"subject": sub, "relation": relation, "object": obj,
             "domain": "commonsense", "lang": "en", "source": f"LAMA/ConceptNet/{pred}"}
            for (sub, obj) in picked
        )
    meta = {"relations": per_rel, "num_candidate_relations": len(groups),
            "subjects_with_deg_rel_ge3": int(sum(1 for v in degree.values() if int(v) >= 3)),
            "url": LAMA_ZIP_URL}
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


def _relation_degree(pool: Sequence[Dict[str, object]]) -> Dict[str, int]:
    """每个实体的**不同关系种类数** `deg_rel(e)`（真实多属性度的几何口径）。"""
    rel_of: Dict[str, set] = {}
    for rec in pool:
        rel_of.setdefault(str(rec["subject"]), set()).add(str(rec["relation"]))
    return {e: len(rs) for (e, rs) in rel_of.items()}


def _filter_by_relation_degree(
    pool: Sequence[Dict[str, object]], *, prefer_deg: int = 3, min_deg: int = 2,
    target_facts: int = 1500,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    r"""Z-3a：**剔除度-1 孤立实体**（优先只保留 `deg_rel >= 3` 的真实多属性实体）。

    为什么必须做：反自泄露（候选原子不得锁行为向量轴）之后，`deg_rel = 1` 的实体在流形上
    只剩一条行为向量，其坐标几乎坍缩成 `u = 0 + q_pulse` 的假退化；这类行无法被任何几何
    区分，只会把 `rel_err` 抬成噪声。把 `deg_rel >= 2`（优先 `>= 3`）的实体留下后，
    `entity_degree.min >= 2`、`median >= 3` 才可能成立。
    """
    deg = _relation_degree(pool)
    strict = [rec for rec in pool if deg.get(str(rec["subject"]), 0) >= int(prefer_deg)]
    relaxed = [rec for rec in pool if deg.get(str(rec["subject"]), 0) >= int(min_deg)]
    if len(strict) >= int(target_facts):
        kept, used = strict, int(prefer_deg)
    elif len(relaxed) >= len(strict):
        kept, used = relaxed, int(min_deg)
    else:
        kept, used = strict, int(prefer_deg)
    info = {
        "relation_degree_threshold_used": int(used),
        "num_facts_before_degree_filter": int(len(pool)),
        "num_facts_after_degree_filter": int(len(kept)),
        "num_degree1_entities_dropped": int(
            sum(1 for (e, d) in deg.items() if d < int(used))
        ),
        "num_entities_after_degree_filter": int(
            len({str(rec["subject"]) for rec in kept})
        ),
    }
    return kept, info


def _split_facts(
    pool: Sequence[Dict[str, object]], n_inductive: int, holdout_entities: int, cap_per_relation: int
) -> Dict[str, object]:
    """多属性实体 → 冷启动实体 / 留出键（含 `gold_set`）/ 训练事实（全部 `b2hex` 定序）。"""
    ent_rels: Dict[str, set] = {}
    for rec in pool:
        ent_rels.setdefault(str(rec["subject"]), set()).add(str(rec["relation"]))
    multi = sorted((e for (e, rs) in ent_rels.items() if len(rs) >= 3), key=lambda e: b2hex(e))
    inductive = multi[: int(n_inductive)]
    ind_set = set(inductive)
    # F-2 硬要求：留出键**严格只从 `deg_rel >= 3` 的实体抽**——抽走 1 个 `(e,r)` 后，该实体在
    # 训练集里仍有 `>= 2` 种不同关系，`unique_u` 才不会坍缩回 `0 + q_pulse` 的零向量
    # （`v23_zeta_fix` 里 1245 个唯一键只剩 995 条约束，正是 250 条这样的坍缩）。
    trans_candidates = sorted(
        (e for (e, rs) in ent_rels.items() if len(rs) >= 3 and e not in ind_set),
        key=lambda e: b2hex(e),
    )
    trans_pool = trans_candidates[: int(holdout_entities)]
    by_entity: Dict[str, List[Dict[str, object]]] = {}
    for rec in pool:
        by_entity.setdefault(str(rec["subject"]), []).append(rec)
    # 每个留出实体只留一个 `(e, r)` 键，但保留该键在**真实原始池**里的全部合法答案
    gold_by_key: Dict[Tuple[str, str], List[str]] = {}
    for rec in pool:
        gold_by_key.setdefault(
            (str(rec["subject"]), str(rec["relation"])), []
        ).append(str(rec["object"]))
    heldout: List[Dict[str, object]] = []
    held_keys = set()
    for entity in trans_pool:
        cands = sorted(by_entity.get(entity, []), key=lambda r: b2hex([r["relation"], r["object"]]))
        for rec in cands:
            k = (entity, str(rec["relation"]))
            if k in held_keys:
                continue
            held_keys.add(k)
            golds = sorted(set(gold_by_key.get(k, [str(rec["object"])])))
            for gold in golds:
                heldout.append(dict(rec, object=gold, gold_set=golds,
                                    split="transductive_test"))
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
    train_rel_deg = _relation_degree(train_facts)
    train_deg_min = int(min(train_rel_deg.values())) if train_rel_deg else 0
    assert train_deg_min >= 2, (
        f"F-2 断言失败：训练集里仍有实体的 `deg_rel = {train_deg_min} < 2`（会导致 `unique_u` 坍缩）"
    )
    return {"multi": multi, "inductive": inductive_rows, "heldout": heldout,
            "held_keys": held_keys, "train": train_facts, "by_entity": by_entity,
            "gold_by_key": gold_by_key, "train_rel_deg": train_rel_deg}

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
    train_cap_per_relation: int = 400,
    n_inductive: int = 40,
    holdout_entities: int = 200,
    prefer_deg: int = 3,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """确定性防泄露划分（全部 `blake2b` 排序，零随机）+ Z-3a 度-1 剔除。"""
    raw_pool = _clean_pool(facts, min_facts_per_relation)
    pool, degree_info = _filter_by_relation_degree(raw_pool, prefer_deg=prefer_deg)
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
    rel_deg = _relation_degree(train_facts)
    rel_deg_min = int(min(rel_deg.values())) if rel_deg else 0
    assert rel_deg_min >= 2, (
        f"F-2 断言失败：训练集最小关系度 {rel_deg_min} < 2 ⇒ 存在 `unique_u` 坍缩行"
    )
    held_subjects = {str(k[0]) for k in held_keys}
    subj_deg_clean = {e: n for (e, n) in subj_deg.items() if e not in held_subjects}
    multi_valued = sum(
        1 for k, v in (parts["gold_by_key"] or {}).items()  # type: ignore[union-attr]
        if len(set(v)) > 1 and k in held_keys
    )
    stats: Dict[str, object] = {
        "num_pool_facts_raw": len(raw_pool),
        "num_pool_facts": len(pool),
        "num_train_facts": len(train_facts),
        "num_transductive_test_facts": len(heldout),
        "num_transductive_test_keys": int(len(held_keys)),
        "num_multi_valued_held_keys": int(multi_valued),
        "num_inductive_entities": len(parts["inductive"]),  # type: ignore[arg-type]
        "num_relations_train": len(rel_train),
        "relations_train": dict(sorted(rel_train.items())),
        "num_entities_train": len(train_entities),
        "num_multi_attribute_entities": len(parts["multi"]),  # type: ignore[arg-type]
        "entity_degree": _percentiles(list(subj_deg.values())),
        "entity_degree_excluding_held_subjects": _percentiles(list(subj_deg_clean.values())),
        "entity_degree_note": "留出键所在实体在训练集里必然少一条键 ⇒ 全局 min 会 =1；"
                              "排除留出实体后才是真实多属性度分布",
        "entity_relation_degree": _percentiles(list(rel_deg.values())),
        "entity_relation_degree_min": int(rel_deg_min),
        "entity_relation_degree_note": "留出键已改从 `deg_rel>=3` 实体抽取（F-2）⇒ 训练集最小关系度只是 \( >= 2 \) 的观测证明",
        "answer_degree": _percentiles(list(ans_deg.values())),
        "degree_filter": degree_info,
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
        "transductive_test_gold": {
            f"{str(r['subject'])}||{str(r['relation'])}": list(r.get("gold_set") or [])
            for r in heldout
        },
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

    trex_facts, trex_meta = fetch_lama_trex(max_relations=12, max_per_relation=110)
    print(f"[kg] LAMA/T-REx: {len(trex_facts)} 条, 关系 {len(trex_meta['relations'])}"
          f" (候选 {trex_meta['num_candidate_relations']}, 复用实体 {trex_meta['shared_subjects_selected']})")
    cn_facts, cn_meta = fetch_lama_conceptnet(max_relations=8, max_per_relation=100)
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
    slice_total = int(kg_stats["num_train_facts"]) + int(kg_stats["num_transductive_test_facts"])
    if slice_total < 1500:
        print(f"[warn] 度>=3 切片规模不足（{slice_total} < 1500），回退到度>=2（仍剔除度-1 孤立实体）")
        kg_data, kg_stats = slice_kg(kg_facts, prefer_deg=2)
        slice_total = int(kg_stats["num_train_facts"]) + int(kg_stats["num_transductive_test_facts"])
    print(f"[kg] 切片：事实 {slice_total}（训练 {kg_stats['num_train_facts']} / 留出 "
          f"{kg_stats['num_transductive_test_facts']} 行 / 键 {kg_stats['num_transductive_test_keys']}）"
          f" 关系 {kg_stats['num_relations_train']} / 实体 {kg_stats['num_entities_train']}"
          f" · 实体度 {kg_stats['entity_degree']} · 关系度 {kg_stats['entity_relation_degree']}")
    print(f"[kg] 度过滤：{kg_stats['degree_filter']}；多值留出键 {kg_stats['num_multi_valued_held_keys']}")
    if slice_total < 1500:
        raise SystemExit(
            f"[FATAL] 真实 KG 切片规模不足（{slice_total} < 1500）——按铁律中止，绝不用合成数据补齐。"
        )
    if int(kg_stats["num_transductive_test_keys"]) < 120:
        raise SystemExit(
            f"[FATAL] 留出关系键不足（{kg_stats['num_transductive_test_keys']} < 120）"
            "——按铁律中止，绝不用合成数据补齐。"
        )
    provenance = {(str(f["subject"]), str(f["relation"]), str(f["object"])): f for f in kg_facts}
    gold_map: Dict[str, List[str]] = dict(kg_data.get("transductive_test_gold") or {})  # type: ignore[arg-type]
    kg_rows: List[Dict[str, object]] = []
    for split, key in (("train", "train_facts"), ("transductive_test", "transductive_test_facts")):
        for (s, r, o) in kg_data[key]:  # type: ignore[index]
            src = provenance.get((str(s), str(r), str(o)), {})
            row: Dict[str, object] = {
                "subject": s, "relation": r, "object": o, "split": split,
                "domain": str(src.get("domain", "commonsense")),
                "lang": str(src.get("lang", _lang_of(f"{s}{r}{o}"))),
                "source": str(src.get("source", "")),
            }
            if split == "transductive_test":
                row["gold_set"] = list(gold_map.get(f"{s}||{r}", [str(o)]))
            kg_rows.append(row)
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