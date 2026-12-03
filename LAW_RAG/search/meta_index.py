# -*- coding: utf-8 -*-
"""向量索引的 sidecar 标量倒排索引。

为什么不改 embedding / .npy
--------------------------
向量矩阵只负责算相似度，元数据是另一回事。把 region/category/validity/year
编进向量没有意义，还会逼着 45 万条向量全量重算。这里只维护一份与
`vecs.ids.json` 行序严格对齐的 posting list：

    field=value  ->  np.ndarray[int32]   # 向量矩阵里的行号

检索时先把 Filters 编译成一组行号，交集/并集都在这里做完，再交给
VectorIndex.search(rows=...) 只在这些行上算点积。地方法规不进候选池时，
连 45 万 × 512 的全库矩阵乘都不用做。

落盘文件
--------
    LAW_database/vec_meta_postings.npz    # 压缩后的 posting arrays
    LAW_database/vec_meta_postings.json   # 值 → array key 的映射 + 指纹

指纹包含 law.db / vecs.ids.json / vecs.fp32.npy 的 size + mtime_ns；
任何一个变了就重建，避免行号和向量错位。
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import time
from collections import defaultdict
from functools import reduce
from pathlib import Path

import numpy as np

SCHEMA_VERSION = 3
NPZ_NAME = "vec_meta_postings.npz"
MANIFEST_NAME = "vec_meta_postings.json"

NATIONAL_CATEGORIES = ("宪法", "法律", "行政法规", "司法解释", "监察法规", "指导性案例")

# 用户口语里可能出现的地域词。LAW_RAG 不依赖 logic，这里自带一份；
# 新增城市时两边同步即可（见 logic/retrieval/query_enhance.py）。
REGION_TOKENS = (
    "北京", "上海", "天津", "重庆", "河北", "山西", "辽宁", "吉林", "黑龙江",
    "江苏", "浙江", "安徽", "福建", "江西", "山东", "河南", "湖北", "湖南",
    "广东", "广西", "海南", "四川", "贵州", "云南", "陕西", "甘肃", "青海",
    "内蒙古", "西藏", "宁夏", "新疆",
    "保定", "石家庄", "太原", "沈阳", "大连", "长春", "哈尔滨", "南京", "苏州",
    "杭州", "宁波", "合肥", "福州", "厦门", "南昌", "济南", "青岛", "郑州",
    "武汉", "长沙", "广州", "深圳", "佛山", "成都", "贵阳", "昆明", "西安",
    "兰州", "海口", "无锡", "温州", "东莞", "中山", "烟台", "潍坊",
)

_SUFFIXES = (
    "壮族自治区", "回族自治区", "维吾尔自治区", "特别行政区", "地方法规",
    "自治区", "自治州", "地区", "省", "市", "盟",
)


def normalize_region(text: str) -> str:
    """'河北地方法规' / '保定市' / '广西壮族自治区' → '河北' / '保定' / '广西'。"""
    s = (text or "").strip()
    if not s:
        return ""
    for suf in _SUFFIXES:
        if s.endswith(suf) and len(s) > len(suf):
            s = s[: -len(suf)]
            break
    return s


def _fingerprint(paths: tuple[Path, ...]) -> list[list]:
    out = []
    for p in paths:
        try:
            st = os.stat(p)
            out.append([p.name, st.st_size, st.st_mtime_ns])
        except OSError:
            out.append([p.name, -1, -1])
    return out


class MetaIndex:
    """与向量行序对齐的标量倒排索引。线程安全靠调用方；构建是一次性的。"""

    def __init__(self, db_dir, sqlite_path, ids_file=None, *, verbose=True):
        self.db_dir = Path(db_dir)
        self.sqlite = Path(sqlite_path)
        self.ids_file = Path(ids_file or self.db_dir / "vecs.ids.json")
        self.npy_file = self.db_dir / "vecs.fp32.npy"
        self.npz_file = self.db_dir / NPZ_NAME
        self.manifest_file = self.db_dir / MANIFEST_NAME
        self.verbose = verbose
        self.maps: dict[str, dict[str, str]] = {}
        self.arrays: dict[str, np.ndarray] = {}
        self.error = ""
        self._cache: dict[tuple, np.ndarray | None] = {}
        self._ready = False

    # ------------------------------------------------------------------ 基础
    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def empty(self) -> np.ndarray:
        return np.empty(0, dtype=np.int32)

    def _paths(self) -> tuple[Path, ...]:
        return (self.sqlite, self.ids_file, self.npy_file)

    def ensure(self) -> bool:
        """有现成且指纹一致的索引就加载，否则构建。失败返回 False。"""
        if self._ready:
            return True
        try:
            if self._load():
                self._ready = True
                return True
            self.build()
            self._ready = self._load()
            return self._ready
        except Exception as exc:                     # noqa: BLE001
            self.error = f"{type(exc).__name__}: {exc}"
            self._log(f"[meta] 倒排索引不可用：{self.error}")
            return False

    def _load(self) -> bool:
        if not (self.manifest_file.exists() and self.npz_file.exists()):
            return False
        try:
            man = json.loads(self.manifest_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if (man.get("version") != SCHEMA_VERSION
                or man.get("fingerprint") != _fingerprint(self._paths())):
            return False
        try:
            with np.load(self.npz_file, allow_pickle=False) as data:
                arrays = {k: data[k] for k in data.files}
        except (OSError, ValueError):
            return False
        maps = man.get("maps") or {}
        if not isinstance(maps, dict) or not arrays:
            return False
        self.maps, self.arrays, self._cache = maps, arrays, {}
        return True

    def build(self, *, force: bool = False) -> bool:
        """从 law.db 扫一遍，构建 posting list。约 452k 行，一次性成本。"""
        if self._ready and not force:
            return True
        t0 = time.perf_counter()
        ids = json.loads(self.ids_file.read_text(encoding="utf-8"))
        pos = {cid: i for i, cid in enumerate(ids)}
        n = len(ids)
        acc: dict[tuple[str, str], list[int]] = defaultdict(list)

        def add(field: str, value, row: int) -> None:
            v = str(value or "")
            if v:
                acc[(field, v)].append(row)

        con = sqlite3.connect(f"file:{self.sqlite}?mode=ro", uri=True, timeout=60)
        try:
            cur = con.execute("""
                SELECT c.chunk_id, d.validity, d.category, d.region, d.title,
                       d.publish_date
                FROM chunks c JOIN documents d USING (doc_id)
            """)
            for cid, validity, category, region, title, pdate in cur:
                row = pos.get(cid)
                if row is None:
                    continue
                add("v", validity, row)
                add("c", category, row)
                y = str(pdate or "")[:4]
                if y.isdigit():
                    add("y", y, row)

                raw = normalize_region(region)
                if category in NATIONAL_CATEGORIES:
                    add("r", "全国", row)
                else:
                    # 市级法规的 region 字段只到省，城市名在标题里；
                    # 用户说"保定"时必须能把保定市的条例召回。
                    if raw:
                        add("r", raw, row)
                    text = f"{region or ''} {title or ''}"
                    for token in REGION_TOKENS:
                        if token in text:
                            add("r", token, row)
        finally:
            con.close()

        arrays: dict[str, np.ndarray] = {}
        maps: dict[str, dict[str, str]] = defaultdict(dict)
        for (field, value), rows in sorted(acc.items()):
            key = f"p{len(arrays)}"
            arrays[key] = np.asarray(sorted(set(rows)), dtype=np.int32)
            maps[field][value] = key

        man = {
            "version": SCHEMA_VERSION,
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "n_rows": n,
            "fingerprint": _fingerprint(self._paths()),
            "fields": sorted({f for f, _ in acc}),
            "maps": dict(maps),
        }
        tmp_npz = self.db_dir / "vec_meta_postings.tmp.npz"
        tmp_man = self.manifest_file.with_suffix(".json.tmp")
        try:
            np.savez_compressed(tmp_npz, **arrays)
            tmp_man.write_text(json.dumps(man, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp_npz, self.npz_file)
            os.replace(tmp_man, self.manifest_file)
        finally:
            for p in (tmp_npz, tmp_man):
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass

        self._ready = False
        self._cache = {}
        self._log(f"[meta] 倒排索引就绪：{len(arrays)} 个 posting，"
                  f"{n:,} 行，用时 {time.perf_counter() - t0:.2f}s")
        return True

    # ------------------------------------------------------------------ 查询
    def _posting(self, field: str, value: str) -> np.ndarray | None:
        key = (self.maps.get(field) or {}).get(str(value or ""))
        return self.arrays.get(key) if key else None

    def _union(self, field: str, values) -> np.ndarray | None:
        got = [self._posting(field, v) for v in values]
        got = [g for g in got if g is not None and len(g)]
        if not got:
            return None
        if len(got) == 1:
            return got[0]
        return reduce(np.union1d, got).astype(np.int32, copy=False)

    def rows_for(self, f=None, *, national_only=False, local_only=False,
                 validity="有效") -> np.ndarray | None:
        """把 Filters 编译成向量行号。None 表示"不过滤，全库"。"""
        if not self.ensure():
            return None

        validity = getattr(f, "validity", validity) if f is not None else validity
        cats = tuple(getattr(f, "categories", ()) or ()) if f is not None else ()
        regs = tuple(getattr(f, "regions", ()) or ()) if f is not None else ()
        yf = getattr(f, "year_from", None) if f is not None else None
        yt = getattr(f, "year_to", None) if f is not None else None
        key = (validity, cats, regs, yf, yt, national_only, local_only)
        if key in self._cache:
            return self._cache[key]

        groups: list[np.ndarray] = []
        if validity:
            p = self._posting("v", validity)
            groups.append(p if p is not None else self.empty)
        if cats:
            p = self._union("c", cats)
            groups.append(p if p is not None else self.empty)
        if regs:
            tokens = [normalize_region(r) for r in regs]
            p = self._union("r", [t for t in tokens if t])
            groups.append(p if p is not None else self.empty)
        if national_only:
            p = self._union("c", NATIONAL_CATEGORIES)
            groups.append(p if p is not None else self.empty)
        if local_only:
            local_cats = [c for c in (self.maps.get("c") or {})
                          if c not in NATIONAL_CATEGORIES]
            p = self._union("c", local_cats)
            groups.append(p if p is not None else self.empty)
        if yf or yt:
            years = []
            for y in (self.maps.get("y") or {}):
                if y.isdigit():
                    iy = int(y)
                    if (yf is None or iy >= int(yf)) and (yt is None or iy <= int(yt)):
                        years.append(y)
            p = self._union("y", years)
            groups.append(p if p is not None else self.empty)

        if not groups:
            result = None
        else:
            result = groups[0]
            for g in groups[1:]:
                result = np.intersect1d(result, g, assume_unique=True)
                if not len(result):
                    break
            result = result.astype(np.int32, copy=False)
        self._cache[key] = result
        return result


def main() -> None:
    ap = argparse.ArgumentParser(description="重建向量库元数据倒排索引")
    HERE = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--db-dir", default=os.path.normpath(os.path.join(HERE, "..", "LAW_database")))
    ap.add_argument("--sqlite", default="")
    ap.add_argument("--force", action="store_true", help="即使指纹一致也重建")
    args = ap.parse_args()
    db_dir = Path(args.db_dir)
    MetaIndex(db_dir, Path(args.sqlite or db_dir / "law.db")).build(force=args.force)


if __name__ == "__main__":
    main()
