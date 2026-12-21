#!/usr/bin/env python3
"""生成 WindGird 误报审计报告（HTML + Markdown）。

数据源：fp_audit/fp_results.json + fp_audit/*.npy（均为修正 extract_ember.py 之后的重跑结果）
用法：python3 make_report.py <out_html> <out_md>
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "fp_results.json"), encoding="utf-8"))
MODELS = R["models"]

ORDER = [
    "v3", "v3_int8", "v3_mini", "v3_mini_int8",
    "v3.1_ultra", "v3.1_max", "v3.1", "v3.1_lite", "v3.1_lite_int8",
    "v3.2_ultra", "v3.2_turbo", "v3.2_max_init", "v3.2_max", "v3.2",
    "v3.2_speedy", "v3.2_speedy_int8", "m1", "m1_int8",
]
DISP = {
    "v3": "V3", "v3_int8": "V3 int8", "v3_mini": "V3 mini", "v3_mini_int8": "V3 mini int8",
    "v3.1_ultra": "V3.1 Ultra", "v3.1_max": "V3.1 Max", "v3.1": "V3.1",
    "v3.1_lite": "V3.1 Lite", "v3.1_lite_int8": "V3.1 Lite int8",
    "v3.2_ultra": "V3.2 Ultra", "v3.2_turbo": "V3.2 Turbo", "v3.2_max_init": "V3.2 Max (init)",
    "v3.2_max": "V3.2 Max", "v3.2": "V3.2", "v3.2_speedy": "V3.2 Speedy",
    "v3.2_speedy_int8": "V3.2 Speedy int8", "m1": "M1", "m1_int8": "M1 int8",
}
TRAIN = {
    "v3": "V3 数据集 1220 维（train 14.9 万 / val 1.66 万）",
    "v3_int8": "V3 动态 int8",
    "v3_mini": "V3 蒸馏学生（25 万参数）",
    "v3_mini_int8": "V3 mini 动态 int8",
    "v3.1_ultra": "EMBER2024 Win64 全量 96 万（仅 64 位 PE）",
    "v3.1_max": "Win64 80% 分层抽样",
    "v3.1": "Win64 60% 分层抽样",
    "v3.1_lite": "Ultra→Lite 蒸馏（Max 初始化）",
    "v3.1_lite_int8": "V3.1 Lite 动态 int8",
    "v3.2_ultra": "Win64+Win32 全量 392 万",
    "v3.2_turbo": "v32_all：Win64+Win32+PDF+theZoo",
    "v3.2_max_init": "Win64+Win32 80% 分层抽样（Max 蒸馏初始化）",
    "v3.2_max": "Ultra→Max 蒸馏",
    "v3.2": "Win64+Win32 60% 分层抽样",
    "v3.2_speedy": "Turbo→Speedy 蒸馏",
    "v3.2_speedy_int8": "V3.2 Speedy 动态 int8",
    "m1": "v32_all 九教师混合蒸馏（Max init 初始化）",
    "m1_int8": "M1 动态 int8",
}
# 各切片：是否被该模型训练见过（leak）。'train' = 训练集直接包含；'teacher' = 蒸馏教师见过
LEAK = {
    "v3.2_turbo": {"w64v": "train", "w32v": "train", "pdft": "train"},
    "m1": {"w64v": "train", "w32v": "train", "pdft": "train"},
    "m1_int8": {"w64v": "train", "w32v": "train", "pdft": "train"},
    "v3.2_speedy": {"w64v": "teacher", "w32v": "teacher"},
    "v3.2_speedy_int8": {"w64v": "teacher", "w32v": "teacher"},
}
SLICES = ["w64v", "w32v", "pdfv", "pdft", "v3v", "pe", "winpe"]
SLABEL = {
    "w64v": "Win64 val 良性", "w32v": "Win32 val 良性", "pdfv": "PDF val 良性",
    "pdft": "PDF train 良性", "v3v": "V3_1220 val 良性", "pe": "真实PE .NET 程序集",
    "winpe": "真实PE 原生 wheel",
}

# 汇总「真实 PE」合并切片的计数
REALPE = {}
for k in ORDER:
    m = MODELS[k]
    if "pe" in m["slices"]:
        p = np.concatenate([np.load(os.path.join(HERE, f"pe_scores_{k}.npy")),
                            np.load(os.path.join(HERE, f"winpe_scores_{k}.npy"))])
        REALPE[k] = {
            "n": int(p.size), "fp05": int((p >= 0.5).sum()), "fp09": int((p >= 0.9).sum()),
            "fp099": int((p >= 0.99).sum()), "max": float(p.max()), "mean": float(p.mean()),
        }


def row(k: str, s: str):
    return MODELS[k]["slices"].get(s)


def pct(x: float, nd: int = 2) -> str:
    return f"{x * 100:.{nd}f}%"


def heat(rate: float) -> str:
    """按误报率返回浅色底纹。"""
    if rate == 0:
        return "#e8f6ee"
    if rate < 0.01:
        return "#f1faf3"
    if rate < 0.03:
        return "#fff7dc"
    if rate < 0.08:
        return "#ffe9c7"
    if rate < 0.2:
        return "#ffd9c2"
    return "#ffc9c9"


# ----------------------------------------------------------------------------- 统计计算
def build_stats():
    st = {}
    # 1) 全模型矩阵
    matrix = []
    for k in ORDER:
        m = MODELS[k]
        cells = {}
        for s in SLICES:
            v = m["slices"].get(s)
            if v is None:
                continue
            leak = LEAK.get(k, {}).get(s)
            cells[s] = {"k": v["fp"]["0.5"]["k"], "rate": v["fp"]["0.5"]["rate"], "n": v["n"], "leak": leak}
        if k in REALPE:
            cells["realpe"] = {"k": REALPE[k]["fp05"], "rate": REALPE[k]["fp05"] / REALPE[k]["n"], "n": REALPE[k]["n"], "leak": None}
        matrix.append({"key": k, "disp": DISP[k], "dim": m["dim"], "kind": m["kind"], "train": TRAIN[k], "cells": cells})
    st["matrix"] = matrix

    # 2) hard-core
    models1537 = [k for k in ORDER if MODELS[k]["dim"] == 1537]
    hc = {}
    for s in ("w64v", "w32v"):
        from collections import Counter
        c = Counter()
        for k in models1537:
            idx = np.nonzero(np.load(os.path.join(HERE, f"scores_{s}_{k}.npy")) >= 0.5)[0]
            for i in idx:
                c[int(i)] += 1
        dist = Counter(c.values())
        core = sum(1 for v in c.values() if v == len(models1537))
        hc[s] = {"n": row("v3.2_ultra", s)["n"], "nmodels": len(models1537), "core": core,
                 "any": len(c), "dist": dict(sorted(dist.items()))}
    st["hardcore"] = hc

    # 3) int8 对比
    pairs = [("v3_int8", "v3"), ("v3_mini_int8", "v3_mini"), ("v3.1_lite_int8", "v3.1_lite"),
             ("v3.2_speedy_int8", "v3.2_speedy"), ("m1_int8", "m1")]
    i8 = []
    for a, b in pairs:
        cells = []
        for s in SLICES:
            va, vb = row(a, s), row(b, s)
            if va is None or vb is None:
                continue
            cells.append({"s": s, "int8": va["fp"]["0.5"]["k"], "fp32": vb["fp"]["0.5"]["k"],
                          "rate_i8": va["fp"]["0.5"]["rate"], "rate_f32": vb["fp"]["0.5"]["rate"]})
        i8.append({"int8": DISP[a], "fp32": DISP[b], "cells": cells,
                   "real_i8": REALPE.get(a, {}).get("fp05"), "real_f32": REALPE.get(b, {}).get("fp05"),
                   "real_n": REALPE.get(a, {}).get("n")})
    st["int8"] = i8

    # 4) 真实 PE 明细
    pe_rows = []
    for k in ORDER:
        m = MODELS[k]
        if "pe" not in m["slices"]:
            continue
        vp, vw = m["slices"]["pe"], m["slices"]["winpe"]
        r = REALPE[k]
        pe_rows.append({"key": k, "disp": DISP[k], "kind": m["kind"], "pe_k": vp["fp"]["0.5"]["k"], "win_k": vw["fp"]["0.5"]["k"],
                        "pe_09": vp["fp"]["0.9"]["k"], "win_09": vw["fp"]["0.9"]["k"],
                        "fp05": r["fp05"], "fp09": r["fp09"], "fp099": r["fp099"], "max": r["max"], "mean": r["mean"],
                        "pe_max": vp["max"], "win_max": vw["max"], "pe_p999": vp["p999"], "win_p99": vw["p99"], "win_mean": vw["mean"],
                        "pe_mean": vp["mean"]})
    st["pe_rows"] = pe_rows

    # 5) PE 命中文件清单
    pm, wm = R["pe_meta"], R["winpe_meta"]
    hits = []
    for k in ORDER:
        if "pe" not in MODELS[k]["slices"]:
            continue
        p = np.load(os.path.join(HERE, f"pe_scores_{k}.npy"))
        w = np.load(os.path.join(HERE, f"winpe_scores_{k}.npy"))
        hi_p = np.nonzero(p >= 0.5)[0]
        hi_w = np.nonzero(w >= 0.5)[0]
        if len(hi_p) or len(hi_w):
            files = []
            for i in hi_p:
                files.append({"name": pm["names"][i], "cat": pm["cats"][i], "score": float(p[i]), "kind": "managed", "size": pm["sizes"][i]})
            for i in hi_w:
                files.append({"name": wm["names"][i], "cat": wm["pkgs"][i].replace("win-wheel:", ""), "score": float(w[i]), "kind": "native", "size": wm["sizes"][i]})
            files.sort(key=lambda t: -t["score"])
            hits.append({"disp": DISP[k], "files": files})
    st["pe_hits"] = hits

    # 6) 阈值表：干净切片上达到 FP=0 / FPR<=1e-3 / <=1e-2 所需阈值（多切片取最严格 = 各切片最大值）
    clean_slices_1537 = ["w64v", "w32v", "pdfv", "pe", "winpe"]
    thr = []
    for k in ORDER:
        m = MODELS[k]
        if m["dim"] != 1537:
            continue
        leak = LEAK.get(k, {})
        sl = [s for s in clean_slices_1537 if s not in leak]
        t0 = max(m["slices"][s]["max"] for s in sl)
        t3 = max(m["slices"][s]["thr"]["1e-3"] for s in sl)
        t2 = max(m["slices"][s]["thr"]["1e-2"] for s in sl)
        # 对应阈值下的合并误报计数（只统计干净切片）
        def cnt(t, s):
            v = m["slices"][s]
            # 近似：用 fp@0.5/0.9/0.99 不精确，直接读 npy 算
            return None
        thr.append({"key": k, "disp": DISP[k], "t2": t2, "t3": t3, "t0": t0, "clean": sl})
    st["thr"] = thr

    # 7) 每模型误报画像（干净切片最大值）
    prof = []
    for k in ORDER:
        m = MODELS[k]
        if m["dim"] == 1220:
            v = m["slices"]["v3v"]
            prof.append({"key": k, "disp": DISP[k], "worst": v["fp"]["0.5"]["rate"], "worst_slice": "v3v",
                         "fp09": v["fp"]["0.9"]["rate"], "realpe": None, "realmax": None, "n_clean": 1})
            continue
        leak = LEAK.get(k, {})
        clean = [s for s in ("w64v", "w32v", "pdfv", "pdft") if s not in leak]
        ws = max(clean, key=lambda s: m["slices"][s]["fp"]["0.5"]["rate"])
        prof.append({"key": k, "disp": DISP[k], "worst": m["slices"][ws]["fp"]["0.5"]["rate"], "worst_slice": ws,
                     "fp09": m["slices"][ws]["fp"]["0.9"]["rate"], "realpe": REALPE[k]["fp05"] / REALPE[k]["n"],
                     "realmax": REALPE[k]["max"], "n_clean": len(clean)})
    st["prof"] = prof
    return st


def zero_fp_count(k: str, s: str, t: float) -> int:
    fn = {"w64v": f"scores_w64v_{k}.npy", "w32v": f"scores_w32v_{k}.npy", "pdfv": f"scores_pdfv_{k}.npy",
          "pdft": f"scores_pdft_{k}.npy", "v3v": f"scores_v3v_{k}.npy", "pe": f"pe_scores_{k}.npy", "winpe": f"winpe_scores_{k}.npy"}[s]
    arr = np.load(os.path.join(HERE, fn))
    return int((arr >= t).sum())


# ----------------------------------------------------------------------------- HTML
def esc(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def build_html(st) -> str:
    css = """
:root{--bg:#f6f8fb;--card:#fff;--ink:#16212e;--sub:#5a6b7d;--line:#e3e9f0;--pri:#2563eb;--pri-bg:#eef4ff;--warn:#b45309;--bad:#b91c1c;--ok:#15803d}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.7 -apple-system,"PingFang SC","Microsoft YaHei","Noto Sans SC",sans-serif}
.wrap{max-width:1180px;margin:0 auto;padding:28px 22px 80px}
header.top{background:linear-gradient(180deg,#ffffff 0%,#f2f6fd 100%);border:1px solid var(--line);border-radius:16px;padding:28px 30px 24px;margin-bottom:18px}
.eyebrow{font-size:12px;letter-spacing:.14em;color:var(--pri);font-weight:700;text-transform:uppercase}
h1{font-size:30px;margin:8px 0 6px;letter-spacing:-.01em}
.meta{color:var(--sub);font-size:13.5px}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0 6px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px}
.kpi .n{font-size:24px;font-weight:750;letter-spacing:-.01em;line-height:1.25}
.kpi .t{font-size:12.5px;color:var(--sub);margin-top:3px}
.kpi.ok .n{color:var(--ok)}.kpi.warn .n{color:var(--warn)}.kpi.bad .n{color:var(--bad)}.kpi.pri .n{color:var(--pri)}
nav.toc{display:flex;flex-wrap:wrap;gap:6px 8px;margin:16px 0 6px}
nav.toc a{font-size:13px;color:var(--ink);text-decoration:none;background:var(--card);border:1px solid var(--line);border-radius:999px;padding:5px 12px}
nav.toc a:hover{border-color:var(--pri);color:var(--pri)}
section{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:24px 28px;margin-top:16px}
h2{font-size:21px;margin:0 0 4px;letter-spacing:-.01em}h2 .no{color:var(--pri);font-weight:800;margin-right:8px}
h3{font-size:16.5px;margin:22px 0 6px}
p{margin:8px 0}.sub{color:var(--sub);font-size:13.5px}
.lead{font-size:15.5px}
ul.tight{margin:6px 0 6px;padding-left:20px}ul.tight li{margin:4px 0}
.tablewrap{overflow-x:auto;margin:10px 0 4px}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{border:1px solid var(--line);padding:5px 8px;text-align:center;white-space:nowrap}
th{background:#f4f7fb;font-weight:650;color:#2b3b4d;position:sticky;top:0}
td.l,th.l{text-align:left}
td.model{font-weight:650;text-align:left;background:#fafcff}
td.sep,th.sep{border-left:2px solid #c9d5e3}
small.dag{color:var(--warn);font-weight:700}
.badge{display:inline-block;font-size:11.5px;padding:1px 8px;border-radius:999px;border:1px solid var(--line);background:#f8fafc;color:var(--sub);margin-left:4px;font-weight:500}
.badge.b-ok{background:#e8f6ee;border-color:#bfe5cd;color:var(--ok)}
.badge.b-warn{background:#fff4d6;border-color:#f2d68a;color:#92400e}
.badge.b-bad{background:#ffe4e4;border-color:#f5b5b5;color:var(--bad)}
.badge.b-pri{background:var(--pri-bg);border-color:#c7d8fb;color:var(--pri)}
.callout{border-left:4px solid var(--pri);background:#f5f8ff;border-radius:0 10px 10px 0;padding:10px 14px;margin:12px 0;font-size:14px}
.callout.warn{border-color:#e0a106;background:#fff9ea}
.callout.bad{border-color:#dc2626;background:#fff1f1}
.callout.ok{border-color:#16a34a;background:#f0fbf3}
.card{border:1px solid var(--line);border-radius:12px;padding:16px 18px;margin:10px 0;background:#fcfdff}
.card h4{margin:0 0 4px;font-size:15px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.legend{display:flex;gap:8px;align-items:center;font-size:12px;color:var(--sub);flex-wrap:wrap;margin-top:6px}
.legend i{display:inline-block;width:14px;height:14px;border-radius:3px;border:1px solid #d5dde7;margin-right:4px;vertical-align:-2px}
code{background:#f1f5f9;border:1px solid #e2e8f0;border-radius:4px;padding:1px 5px;font-size:12.5px;font-family:"SFMono-Regular",Consolas,monospace}
pre{background:#f6f8fb;border:1px solid var(--line);border-radius:10px;padding:12px 14px;overflow-x:auto;font-size:12.5px}
.foot{color:var(--sub);font-size:12.5px;margin-top:22px;text-align:center}
@media(max-width:900px){.kpis{grid-template-columns:repeat(2,1fr)}.grid2{grid-template-columns:1fr}}
"""

    # ---------- KPI
    kpis = [
        ("pri", "18", "受测 checkpoint：12 主模型 + 5 个 int8 + 1 个中间产物 (Max init)"),
        ("pri", "122,608", "良性测试样本，7 个切片（EMBER2024 验证周 + 真实 PE）"),
        ("ok", "0 / 3,454", "V3.2 全系 6 个模型 + M1 在真实 Windows PE 上误报数（阈值 0.5）"),
        ("warn", "≤ 10 / 3,454", "V3.1 族在真实 PE 上的误报（仅 Ultra 10 个、Lite 2–3 个）"),
        ("bad", "16.7%", "最严重：V3.1 Ultra 扫 32 位 Win32 良性 PE 的误报率"),
        ("bad", "99.5%", "最严重：V3.2 扫 PDF 良性文件的误报率（该模型没训过 PDF）"),
        ("ok", "5 处", "特征提取器口径 bug，已修复；修复前真实 PE 误报是假象"),
        ("ok", "0 个", "int8 量化带来的显著误报回退（与 fp32 相差 ≤ 0.15 个百分点）"),
    ]
    kpi_html = "".join(f'<div class="kpi {c}"><div class="n">{n}</div><div class="t">{t}</div></div>' for c, n, t in kpis)

    # ---------- §3 matrix
    mth = "<tr><th class='l'>模型</th><th>维度</th><th class='l'>训练数据</th><th class='sep'>Win64 val<br><span style='font-weight:400'>20,000</span></th><th>Win32 val<br><span style='font-weight:400'>60,000</span></th><th>PDF val<br><span style='font-weight:400'>2,000</span></th><th>PDF train<br><span style='font-weight:400'>24,000</span></th><th class='sep'>V3_1220 val<br><span style='font-weight:400'>13,154</span></th><th class='sep'>真实 PE<br><span style='font-weight:400'>3,454</span></th></tr>"
    for r0 in st["matrix"]:
        tds = [f"<td class='model'>{esc(r0['disp'])}</td><td>{r0['dim']}</td><td class='l sub'>{esc(r0['train'])}</td>"]
        for s in ["w64v", "w32v", "pdfv", "pdft", "v3v", "realpe"]:
            c = r0["cells"].get(s)
            if c is None:
                tds.append("<td class='sep sub'>—</td>" if s in ("v3v", "realpe") else "<td class='sub'>—</td>")
                continue
            sep = " sep" if s in ("v3v", "realpe") else ""
            if c["rate"] == 0:
                txt = "0"
            elif c["k"] < 10:
                txt = f"{c['k']} <span class='sub'>({pct(c['rate'])})</span>"
            else:
                txt = f"{c['k']:,} <span class='sub'>({pct(c['rate'])})</span>"
            dag = ""
            if c.get("leak") == "train":
                dag = " <small class='dag' title='训练集包含该切片'>†</small>"
            elif c.get("leak") == "teacher":
                dag = " <small class='dag' title='蒸馏教师见过该切片'>‡</small>"
            tds.append(f"<td{sep} style='background:{heat(c['rate'])}'>{txt}{dag}</td>")
        mth += "<tr>" + "".join(tds) + "</tr>"
    mth += "</table>"

    # ---------- §4.1 real PE rows
    pe_th = "<tr><th class='l'>模型</th><th class='sep'>.NET 程序集命中<br><span style='font-weight:400'>/3,063</span></th><th>原生 wheel 命中<br><span style='font-weight:400'>/391</span></th><th class='sep'>合计 FP@0.5</th><th>FP@0.9</th><th>FP@0.99</th><th class='sep'>分数均值</th><th>P99.9 / 原生P99</th><th>最大值</th></tr>"
    for r0 in st["pe_rows"]:
        flag = ""
        if r0["fp05"] == 0:
            flag = " <span class='badge b-ok'>0 误报</span>"
        elif r0["fp05"] <= 10:
            flag = " <span class='badge b-warn'>轻微</span>"
        pe_th += (f"<tr><td class='model'>{esc(r0['disp'])}{flag}</td><td class='sep'>{r0['pe_k']}</td><td>{r0['win_k']}</td>"
                  f"<td class='sep' style='background:{heat(r0['fp05'] / 3454)}'><b>{r0['fp05']}</b></td><td>{r0['fp09']}</td><td>{r0['fp099']}</td>"
                  f"<td class='sep'>{r0['mean']:.5f}</td><td>{r0['pe_p999']:.3f} / {r0['win_p99']:.3f}</td><td>{r0['max']:.3f}</td></tr>")
    pe_th += "</table>"

    # PE hits list
    hits_html = ""
    for h in st["pe_hits"]:
        rows = "".join(
            f"<tr><td class='l'><code>{esc(f['name'])}</code></td><td>{'托管 .NET' if f['kind']=='managed' else '原生'}</td><td>{esc(f['cat'])}</td><td>{f['size']/1024:.0f} KB</td><td style='background:{heat(f['score'])}'><b>{f['score']:.3f}</b></td></tr>"
            for f in h["files"])
        hits_html += (f"<div class='card'><h4>{esc(h['disp'])} · 真实 PE 误报 {len(h['files'])} 个（score ≥ 0.5）</h4>"
                      "<div class='tablewrap'><table><tr><th class='l'>文件</th><th>类型</th><th>来源分类</th><th>大小</th><th>score</th></tr>" + rows + "</table></div></div>")
    if not hits_html:
        hits_html = "<div class='callout ok'>所有模型在真实 PE 上均无 ≥0.5 的命中。</div>"

    # ---------- §4.2 hard-core
    hc = st["hardcore"]
    hc_rows = ""
    for k in ["v3.1_ultra", "v3.1_max", "v3.1", "v3.1_lite", "v3.2_ultra", "v3.2_max_init", "v3.2_max", "v3.2",
              "v3.2_turbo", "v3.2_speedy", "m1"]:
        v = row(k, "w64v")
        core = hc["w64v"]["core"]
        fp = v["fp"]["0.5"]["k"]
        fph = min(fp, core)
        hc_rows += (f"<tr><td class='model'>{esc(DISP[k])}</td><td>{fp}</td><td>{fph}</td><td>{fp - fph}"
                    f"<span class='sub'> ({pct((fp - fph) / 20000)})</span></td><td>{pct(fp / 20000)}</td><td>{pct((fp - fph) / 20000)}</td></tr>")

    # ---------- §4.4 PDF table
    pdf_rows = ""
    for k in ["v3.1_ultra", "v3.1_max", "v3.1", "v3.1_lite", "v3.1_lite_int8", "v3.2_ultra", "v3.2_max_init",
              "v3.2_max", "v3.2", "v3.2_turbo", "v3.2_speedy", "v3.2_speedy_int8", "m1", "m1_int8"]:
        a, b = row(k, "pdfv"), row(k, "pdft")
        rec = "已训 PDF" if k.startswith(("v3.2_turbo", "v3.2_speedy", "m1")) else "未训 PDF"
        badge = "b-ok" if "已训" in rec else "b-warn"
        pdf_rows += (f"<tr><td class='model'>{esc(DISP[k])}</td><td><span class='badge {badge}'>{rec}</span></td>"
                     f"<td style='background:{heat(a['fp']['0.5']['rate'])}'>{a['fp']['0.5']['k']} <span class='sub'>({pct(a['fp']['0.5']['rate'])})</span></td>"
                     f"<td>{a['fp']['0.9']['k']}</td><td>{a['median']:.4f}</td><td>{a['max']:.4f}</td>"
                     f"<td style='background:{heat(b['fp']['0.5']['rate'])}'>{b['fp']['0.5']['k']:,} <span class='sub'>({pct(b['fp']['0.5']['rate'])})</span></td>"
                     f"<td>{b['fp']['0.9']['k']:,}</td><td>{b['median']:.4f}</td></tr>")

    # ---------- Win32 table
    w32_rows = ""
    for k in ["v3.1_ultra", "v3.1_max", "v3.1", "v3.1_lite", "v3.1_lite_int8", "v3.2_ultra", "v3.2_max_init", "v3.2_max",
              "v3.2", "v3.2_turbo", "v3.2_speedy", "v3.2_speedy_int8", "m1", "m1_int8"]:
        v = row(k, "w32v")
        tr = "仅训 Win64" if k.startswith("v3.1") else "已训 Win32"
        badge = "b-warn" if tr == "仅训 Win64" else "b-ok"
        leak = " †" if LEAK.get(k, {}).get("w32v") == "train" else (" ‡" if LEAK.get(k, {}).get("w32v") == "teacher" else "")
        w32_rows += (f"<tr><td class='model'>{esc(DISP[k])}</td><td><span class='badge {badge}'>{tr}</span></td>"
                     f"<td style='background:{heat(v['fp']['0.5']['rate'])}'>{v['fp']['0.5']['k']:,} <span class='sub'>({pct(v['fp']['0.5']['rate'])})</span>{leak}</td>"
                     f"<td>{v['fp']['0.9']['k']:,}</td><td>{v['fp']['0.99']['k']:,}</td><td>{v['median']:.5f}</td><td>{v['p99']:.4f}</td><td>{v['p999']:.4f}</td></tr>")

    # ---------- Win64 table
    w64_rows = ""
    for k in ["v3.1_ultra", "v3.1_max", "v3.1", "v3.1_lite", "v3.1_lite_int8", "v3.2_ultra", "v3.2_max_init", "v3.2_max",
              "v3.2", "v3.2_turbo", "v3.2_speedy", "v3.2_speedy_int8", "m1", "m1_int8"]:
        v = row(k, "w64v")
        leak = " †" if LEAK.get(k, {}).get("w64v") == "train" else (" ‡" if LEAK.get(k, {}).get("w64v") == "teacher" else "")
        w64_rows += (f"<tr><td class='model'>{esc(DISP[k])}</td>"
                     f"<td style='background:{heat(v['fp']['0.5']['rate'])}'>{v['fp']['0.5']['k']} <span class='sub'>({pct(v['fp']['0.5']['rate'])})</span>{leak}</td>"
                     f"<td>{v['fp']['0.7']['k']}</td><td>{v['fp']['0.9']['k']}</td><td>{v['fp']['0.99']['k']}</td><td>{v['median']:.5f}</td><td>{v['p99']:.4f}</td><td>{v['p999']:.4f}</td><td>{v['max']:.4f}</td></tr>")

    # ---------- §5 threshold table
    thr_rows = ""
    for t in st["thr"]:
        m = MODELS[t["key"]]
        sl = t["clean"]
        k2 = sum(zero_fp_count(t["key"], s, t["t2"]) for s in sl)
        n2 = sum(m["slices"][s]["n"] for s in sl)
        k3 = sum(zero_fp_count(t["key"], s, t["t3"]) for s in sl)
        k0 = sum(zero_fp_count(t["key"], s, t["t0"]) for s in sl)
        note = "含 PDF 切片" if True else ""
        thr_rows += (f"<tr><td class='model'>{esc(t['disp'])}</td><td>{t['t2']:.4f}</td><td>{k2} <span class='sub'>({k2 / n2 * 100:.3f}%)</span></td>"
                     f"<td>{t['t3']:.4f}</td><td>{k3}</td><td>{t['t0']:.4f}</td><td>{k0}</td><td class='sub l'>{len(sl)} 个干净切片合并 {n2:,} 条</td></tr>")

    # ---------- §6 int8
    i8_rows = ""
    for p in st["int8"]:
        cells = []
        for c in p["cells"]:
            d = c["int8"] - c["fp32"]
            sign = "±0" if d == 0 else (f"+{d}" if d > 0 else f"{d}")
            cells.append(f"<td>{c['fp32']} → <b>{c['int8']}</b> <span class='sub'>({sign})</span></td>")
        real = "—"
        if p["real_i8"] is not None:
            real = f"{p['real_f32']} → <b>{p['real_i8']}</b>"
        i8_rows += f"<tr><td class='model'>{esc(p['fp32'])} → {esc(p['int8'])}</td>" + "".join(cells) + f"<td class='sep'>{real}</td></tr>"

    # ---------- §7 profiles/recommendation
    rec = {
        "v3": ("自有 1220 维场景", "b-pri", "仅适用于 1220 维 V3 特征线，与 EMBER2024 1537 维特征不可互换；v3v 误报 0.87%。"),
        "v3_int8": ("自有 1220 维场景（轻量）", "b-pri", "int8 与 fp32 误报持平（121 vs 114 / 13,154）。"),
        "v3_mini": ("自有 1220 维场景（端侧）", "b-pri", "0.87%，与 V3 一致。"),
        "v3_mini_int8": ("自有 1220 维场景（端侧）", "b-pri", "0.87%，与 fp32 一致。"),
        "v3.1_ultra": ("仅限 64 位 PE 扫描", "b-warn", "Win32 良性误报 16.7%、真实 PE 10 个；PDF 3.7%。不要用于真实机器全盘扫描的默认模型。"),
        "v3.1_max": ("64 位 PE 扫描", "b-warn", "Win32 良性 13.2%；真实 PE 0；PDF 0.1%。比 Ultra 稳。"),
        "v3.1": ("64 位 PE 扫描", "b-warn", "Win32 良性 14.0%；真实 PE 0；PDF 1.25%。"),
        "v3.1_lite": ("64 位 PE 扫描（端侧）", "b-warn", "Win32 良性 14.9%；PDF 9.9%；真实 PE 2 个（最高 0.57）。"),
        "v3.1_lite_int8": ("64 位 PE 扫描（端侧）", "b-warn", "与 Lite 基本一致，真实 PE 3 个（最高 0.64）。"),
        "v3.2_ultra": ("Win64+Win32 PE 扫描", "b-ok", "PE 类误报全系最低之一（Win64 0.66% / Win32 1.47% / 真实 PE 0）；未训 PDF，不能扫 PDF。"),
        "v3.2_turbo": ("全模态扫描（PE + PDF）", "b-ok", "Win64 0.66% / Win32 0.81% / PDF 0.45% / 真实 PE 0；验证周被训练见过，EMBER 指标偏乐观。"),
        "v3.2_max_init": ("中间产物，不建议单独用", "b-warn", "Max 的蒸馏初始化；PDF 95.5%，其余同 Ultra 系。"),
        "v3.2_max": ("Win64+Win32 PE 扫描（蒸馏版，推荐）", "b-ok", "Win64 0.73% / Win32 1.48% / 真实 PE 0，分数上限 0.31；未训 PDF。"),
        "v3.2": ("Win64+Win32 PE 扫描", "b-warn", "Win64 1.58% / Win32 1.90% / 真实 PE 0；PDF 99.5%（未训）。"),
        "v3.2_speedy": ("全模态默认首选（PE + PDF）", "b-ok", "Win64 0.66% / Win32 0.81% / PDF 0.40% / 真实 PE 0（最大分 0.031）；EMBER 列因教师泄漏偏乐观。"),
        "v3.2_speedy_int8": ("全模态端侧首选（2 MB）", "b-ok", "与 Speedy fp32 完全一致；真实 PE 最大分 0.018。"),
        "m1": ("全模态、最保守选择", "b-ok", "PDF 1.40% / 真实 PE 0（最大分 0.28）；分数上限低（PDF 最高 0.69）适合低误报优先。"),
        "m1_int8": ("全模态端侧、最保守", "b-ok", "与 M1 fp32 基本一致（+0.01 个百分点内）。"),
    }
    rec_rows = ""
    for k in ORDER:
        a, b, c = rec[k]
        prof = next(p for p in st["prof"] if p["key"] == k)
        if prof["realpe"] is None:
            real = "—"
            worst = f"{pct(prof['worst'])} <span class='sub'>({SLABEL[prof['worst_slice']]})</span>"
        else:
            real = f"{REALPE[k]['fp05']}/{REALPE[k]['n']} <span class='sub'>(max {REALPE[k]['max']:.3f})</span>"
            wl = prof["worst_slice"]
            leak = " †" if LEAK.get(k, {}).get(wl) else ""
            worst = f"{pct(prof['worst'])} <span class='sub'>({SLABEL[wl]}){leak}</span>"
        rec_rows += (f"<tr><td class='model'>{esc(DISP[k])}</td><td class='l'><span class='badge {b}'>{esc(a)}</span></td>"
                     f"<td>{worst}</td><td>{real}</td><td class='l sub' style='white-space:normal;min-width:280px'>{esc(c)}</td></tr>")

    # ---------- hard-core dist text
    d64 = hc["w64v"]["dist"]; d32 = hc["w32v"]["dist"]
    hc_dist64 = "、".join(f"{k} 个模型={v}" for k, v in sorted(d64.items(), reverse=True)[:4])
    hc_dist32 = "、".join(f"{k} 个模型={v}" for k, v in sorted(d32.items(), reverse=True)[:4])

    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>WindGird / Availtr 全量误报审计报告 · 2026-12-21</title>
<style>{css}</style></head>
<body><div class="wrap">

<header class="top">
  <div class="eyebrow">WindGird · Availtr 引擎 · 误报审计</div>
  <h1>12 模型全量误报审计报告</h1>
  <div class="meta">审计日期：2026-12-21 &nbsp;·&nbsp; 测试对象：18 个 checkpoint（12 主模型 + 5 个 int8 + 1 个中间产物）&nbsp;·&nbsp; 良性样本 122,608 条 &nbsp;·&nbsp; 推理环境：云主机 CPU（PyTorch fp32 / 动态 int8）</div>
  <div class="kpis">{kpi_html}</div>
</header>

<nav class="toc">
  <a href="#s1">1 结论摘要</a><a href="#s2">2 测试设计</a><a href="#s3">3 总览矩阵</a><a href="#s4">4 逐切片分析</a>
  <a href="#s5">5 阈值参考</a><a href="#s6">6 根因分析</a><a href="#s7">7 选型与行动</a><a href="#s8">8 附录</a>
</nav>

<!-- ===== 1 结论摘要 ===== -->
<section id="s1">
<h2><span class="no">01</span>结论摘要</h2>
<p class="lead">一句话：<b>修掉特征提取器的口径 bug 之后，V3.2 全系和 M1 在 3,454 个真实 Windows PE 上零误报</b>；真正的误报风险只剩两类「训练没喂过的数据形态」——V3.1 族遇到 32 位 PE、V3.2 Ultra/Max/V3.2 遇到 PDF。</p>
<ul class="tight">
  <li><b>真实环境（3,454 个真实 PE：3,063 个 .NET 程序集 + 391 个 Python 原生扩展）</b>：V3.2 Ultra / Turbo / Max(init) / Max / V3.2 / Speedy / M1 及 int8 全部 <b>0 个 ≥0.5</b>，最高分 ≤ 0.36；V3.1 族只有 Ultra 10 个、Lite 2–3 个、V3.1 Lite int8 3 个（多为 <code>DumpMinitool</code>、<code>CodeAnalysis.*.resources.dll</code> 这类开发工具文件）。</li>
  <li><b>V3.1 族（只训了 Win64）扫 32 位 Win32 良性 PE：误报 13.2%–16.7%</b>（6 万条里 7,936–10,046 个）。它们从没见过 32 位样本。这是目前最大的误报源，<b>V3.1 系不要用于 32 位程序</b>。</li>
  <li><b>V3.2 Ultra / Max(init) / Max / V3.2（没训 PDF）扫 PDF 良性：误报 92.6%–99.5%</b>（PDF val 2,000 条里 1,851–1,990 个）。<b>这几款不能用来扫 PDF/文档</b>；需要 PDF 能力就用 Turbo / Speedy / M1（0.40%–1.40%）。</li>
  <li><b>训练过 Win64+Win32 的模型</b>（V3.2 Ultra / Max / V3.2 / Speedy）在 EMBER Win64 val 上误报 0.66%–1.58%，Win32 val 上 0.81%–1.90%；其中约 0.46% 是「被 14 个 1537 维模型全部判 ≥0.5」的硬核样本，疑似 EMBER2024 良性侧标注噪声，并非单个模型的问题。</li>
  <li><b>验证集泄漏</b>：Turbo 与 M1 的训练集（v32_all）里包含了 Win64 / Win32 验证周，因此它们在那两列上的数字是样本内成绩，不能当泛化指标；Speedy 以 Turbo 为教师，同两列也偏乐观。三者的 <b>PDF val 与真实 PE 是干净的</b>，结论不受影响。</li>
  <li><b>int8 量化</b>：5 组 int8 与 fp32 判定差异 ≤ 0.15 个百分点，真实 PE 误报没有增加；Speedy int8 的分数上限甚至更低（0.018）。</li>
  <li><b>特征提取器 bug（重要）</b>：首轮测试时 V3.2 族在真实 PE 上「误报 ~85%」，追查后确认是 <code>training/extract_ember.py</code> 与 EMBER2024 官方特征口径有 5 处不一致导致的<b>假象</b>。修复后重提特征、重跑全部模型，结果才如上。该文件已修复并同步进仓库；<b>Windows 客户端里的 C# 特征提取器需要按同一口径核对</b>（见 §6.4）。</li>
</ul>
<div class="callout ok"><b>选型速查</b>：端侧默认 → <b>V3.2 Speedy int8</b>（2 MB，PE/PDF 全模态）；高精度 → <b>V3.2 Max</b>（PE 场景）或 <b>V3.2 Turbo</b>（PE+PDF）；低误报优先 → <b>M1</b>；<b>不要</b>再把 V3.1 系当通用扫描引擎，也不要用 V3.2 Ultra/Max/V3.2 去扫 PDF。</div>
</section>

<!-- ===== 2 测试设计 ===== -->
<section id="s2">
<h2><span class="no">02</span>测试设计</h2>
<p>原则：<b>只测良性</b>，任何 score ≥ 阈值（默认 0.5）都记为一次误报（FP）。切片分为「EMBER2024 官方划分的良性侧」与「独立收集的真实 PE」两大类，后者对全部模型天然干净（不在任何训练集内）。</p>
<div class="tablewrap"><table>
<tr><th class="l">切片</th><th>维度</th><th>样本数</th><th class="l">来源与构成</th><th class="l">干净性说明</th></tr>
<tr><td class="l"><b>w64v</b> · Win64 val 良性</td><td>1537</td><td>20,000</td><td class="l">EMBER2024 Win64 验证集最后 4 周（去重后）</td><td class="l">V3.1 族、V3.2 Ultra/Max/V3.2/Speedy 干净；<b>Turbo、M1 训练集包含（†）</b>；Speedy 教师见过（‡）</td></tr>
<tr><td class="l"><b>w32v</b> · Win32 val 良性</td><td>1537</td><td>60,000</td><td class="l">EMBER2024 Win32 验证集（去重后）</td><td class="l">同上；对 V3.1 族是<b>训练没见过的 32 位域</b></td></tr>
<tr><td class="l"><b>pdfv</b> · PDF val 良性</td><td>1537</td><td>2,000</td><td class="l">EMBER2024 PDF 验证集（最后 4 个文件取 2,000）</td><td class="l">对全部 1537 维模型干净</td></tr>
<tr><td class="l"><b>pdft</b> · PDF train 良性</td><td>1537</td><td>24,000</td><td class="l">EMBER2024 PDF 训练集良性（抽样）</td><td class="l">对 Turbo、M1 是训练集（†）；其余模型干净</td></tr>
<tr><td class="l"><b>v3v</b> · V3_1220 val 良性</td><td>1220</td><td>13,154</td><td class="l">V3 数据集的验证集良性侧</td><td class="l">仅适用于 V3 / V3 mini 四个 checkpoint</td></tr>
<tr><td class="l"><b>pe</b> · 真实 PE · .NET 程序集</td><td>1537</td><td>3,063</td><td class="l">本机 .NET 运行时/SDK/参考程序集/NuGet 包（3,046 个托管 PE + 17 个原生）</td><td class="l">独立收集，所有模型天然干净</td></tr>
<tr><td class="l"><b>winpe</b> · 真实 PE · 原生 wheel</td><td>1537</td><td>391</td><td class="l">14 个 PyPI <code>win_amd64</code> wheel 解出的 <code>.pyd/.dll/.exe</code>（numpy/scipy/pandas/pillow/lxml/cryptography/pywin32/pycryptodome/pyinstaller/psutil/onnxruntime/cffi 等），全部原生无托管</td><td class="l">独立收集，所有模型天然干净</td></tr>
</table></div>
<p class="sub"><b>去重</b>：EMBER2024 每周文件由「前半 + 后半」重复行构成，仅取前半后再合并。<b>缺省说明</b>：V3 / V3 mini 使用 1220 维特征，与 1537 维模型不可互换，只在 v3v 上测；v3v 之外的切片没有 1220 维特征来源。</p>
<div class="callout warn"><b>读表符号</b>：<b style="color:#b45309">†</b> = 该切片被训练集直接包含（样本内成绩，仅作上限参考）；<b style="color:#b45309">‡</b> = 该切片被蒸馏教师见过（间接泄漏）。无符号 = 干净。</div>
</section>

<!-- ===== 3 总览矩阵 ===== -->
<section id="s3">
<h2><span class="no">03</span>总览矩阵（FP@0.5，score ≥ 0.5）</h2>
<p class="sub">单元格 = 误报个数（误报率）。底色：绿 = 0；浅绿 &lt;1%；黄 1–3%；橙 3–8%；深橙 8–20%；红 &gt;20%。</p>
<div class="tablewrap"><table>{mth}</table></div>
<div class="legend"><span><i style="background:#e8f6ee"></i>0</span><span><i style="background:#f1faf3"></i>&lt;1%</span><span><i style="background:#fff7dc"></i>1–3%</span><span><i style="background:#ffe9c7"></i>3–8%</span><span><i style="background:#ffd9c2"></i>8–20%</span><span><i style="background:#ffc9c9"></i>&gt;20%</span></div>
</section>

<!-- ===== 4 逐切片分析 ===== -->
<section id="s4">
<h2><span class="no">04</span>逐切片分析</h2>

<h3>4.1 真实 Windows PE（3,454 个，最贴近客户端真实使用）</h3>
<p>这是唯一一个「所有模型都没见过、且来自真实软件分发」的测试面。<b>结论：V3.2 全系 + M1 完全零误报；V3.1 族只有少量命中，且几乎全在 Ultra。</b></p>
<div class="tablewrap"><table>{pe_th}</table></div>
<p class="sub">「合计」= 两个真实 PE 切片合并（3,063 + 391）。V3 / V3 mini 为 1220 维，不参与本表。</p>
{hits_html}
<div class="callout"><b>命中特征</b>：V3.1 Ultra 的 10 个命中集中在开发工具类文件——<code>Microsoft.CodeAnalysis.VisualBasic.resources.dll</code>（0.90）、<code>FSharp.Compiler.Service.resources.dll</code>（0.85）、<code>DumpMinitool.arm64.exe</code>（0.61），以及 PyInstaller 引导程序 <code>run*.exe</code>（0.57–0.83）；V3.1 Lite 命中 <code>dotnet-watch.dll</code>、<code>DumpMinitool.arm64.exe</code>、<code>CodeCoverage.exe</code>。这些都是 .NET SDK 里的资源/测试工具，恰好是安全软件的常见误报对象。</div>

<h3>4.2 EMBER2024 Win64 validation 良性（20,000）</h3>
<div class="tablewrap"><table><tr><th class="l">模型</th><th>FP@0.5</th><th>FP@0.7</th><th>FP@0.9</th><th>FP@0.99</th><th>中位数</th><th>P99</th><th>P99.9</th><th>最大值</th></tr>{w64_rows}</table></div>
<p class="sub">V3.1 族在 Win64 val 上 1.85%–2.07%；V3.2 Ultra / Turbo / Speedy 最低（0.66%），其中 92 个（0.46%）是被全部 14 个模型同时判 ≥0.5 的「硬核」样本（见 §6.2）。† / ‡ 同 §2。</p>

<h3>4.3 EMBER2024 Win32 validation 良性（60,000）</h3>
<p><b>这是 V3.1 族的「死穴」</b>：V3.1 只用了 EMBER2024 Win64 训练，从未见过 32 位 PE，误报 13.2%–16.7%。V3.2 系（Win64+Win32 联合训练）把这一数字压到 0.81%–1.90%。</p>
<div class="tablewrap"><table><tr><th class="l">模型</th><th>训练覆盖</th><th>FP@0.5</th><th>FP@0.9</th><th>FP@0.99</th><th>中位数</th><th>P99</th><th>P99.9</th></tr>{w32_rows}</table></div>
<p class="sub">Win32 val 里同样有 298 个（0.50%）被全部 14 个模型同时判 ≥0.5 的硬核样本，属于 EMBER 良性侧的系统性噪声，V3.2 系每个模型的 FP 都包含全部 298 个（例如 Turbo 489 个中占 298 个）。</p>

<h3>4.4 EMBER2024 PDF 良性（val 2,000 + train 24,000）</h3>
<div class="tablewrap"><table><tr><th class="l">模型</th><th>是否训练过 PDF</th><th>PDF val FP@0.5</th><th>PDF val FP@0.9</th><th>val 中位数</th><th>val 最大值</th><th>PDF train FP@0.5</th><th>PDF train FP@0.9</th><th>train 中位数</th></tr>{pdf_rows}</table></div>
<p><b>两派对立非常明显</b>：没训过 PDF 的 V3.2 Ultra / Max(init) / Max / V3.2 把 PDF 文件几乎全部判成恶意（中位数 0.89–0.997，误报 92.6%–99.5%）；训练过 PDF 的 Turbo / Speedy / M1 中位数只有 0.004–0.24，误报 0.40%–2.33%。V3.1 族没训 PDF 但表现尚可（0.01%–9.9%，Lite 档最差）。</p>

<h3>4.5 V3 线（1220 维，v3v 13,154）</h3>
<div class="tablewrap"><table><tr><th class="l">模型</th><th>FP@0.5</th><th>FP@0.9</th><th>FP@0.99</th><th>中位数</th><th>P99</th><th>最大值</th></tr>
{"".join(f"<tr><td class='model'>{esc(DISP[k])}</td><td>{row(k,'v3v')['fp']['0.5']['k']} <span class='sub'>({pct(row(k,'v3v')['fp']['0.5']['rate'])})</span></td><td>{row(k,'v3v')['fp']['0.9']['k']}</td><td>{row(k,'v3v')['fp']['0.99']['k']}</td><td>{row(k,'v3v')['median']:.5f}</td><td>{row(k,'v3v')['p99']:.4f}</td><td>{row(k,'v3v')['max']:.4f}</td></tr>" for k in ['v3','v3_int8','v3_mini','v3_mini_int8'])}
</table></div>
<p class="sub">四个 checkpoint 一致：0.87%–0.92%（114–121 / 13,154），int8 与 fp32 无差别。</p>
</section>

<!-- ===== 5 阈值参考 ===== -->
<section id="s5">
<h2><span class="no">05</span>阈值参考</h2>
<p>把各模型的干净切片合并（Win64 val + Win32 val + PDF val + 两个真实 PE，五者合计 85,454 条；排除泄漏切片），找到使合并误报达到指定水平所需的<b>最低统一阈值</b>（跨切片取最严格值）：</p>
<div class="tablewrap"><table>
<tr><th class="l">模型</th><th>FPR≈1% 阈值</th><th>该阈值下误报数</th><th>FPR≈0.1% 阈值</th><th>误报数</th><th>零误报阈值（&gt;此值）</th><th>误报数</th><th class="l">说明</th></tr>
{thr_rows}
</table></div>
<p class="sub">零误报阈值 = 该模型在全部干净切片上出现过的最高良性分数（取最大值），设成比它略高即可做到「干净集 0 误报」。注意：这些阈值来自有限样本，上线时可再留 0.01 余量。<b>如果不想动默认 0.5 阈值</b>：V3.2 Speedy / Turbo / M1 在 0.5 下全模态（含 PDF、真实 PE）误报都已 ≤ 1.4%。</p>
</section>

<!-- ===== 6 根因 ===== -->
<section id="s6">
<h2><span class="no">06</span>误报根因分析</h2>

<h3>6.1 覆盖面缺口（贡献了 99% 的误报）</h3>
<div class="grid2">
<div class="card"><h4>V3.1 族 × 32 位 PE → 13%–17%</h4><p class="sub">训练集只有 EMBER2024 Win64（64 位），特征空间相同但 32 位 PE 的字段分布（节区、导入表、签名等）对模型是分布外数据。V3.1 四档全部中招，且得分普遍接近 1.0（P99 已到 1.000），说明是系统性判别错误而非边界样本。</p></div>
<div class="card"><h4>V3.2 Ultra / Max / Max(init) / V3.2 × PDF → 93%–99.5%</h4><p class="sub">这四款的训练集是 Win64+Win32 的 PE 只有，不含任何 PDF 良性。PDF 的 EMBER 特征向量与 PE 差异巨大，模型把未见过的形态一律判恶意。V3.1 族碰巧对 PDF 温和（0.1%–10%）属于运气，不能当作泛化保证。</p></div>
</div>
<p class="sub">经验规则：<b>一个 Availtr 模型只在它训练覆盖过的文件类型上可信</b>。上线前务必确认目标扫描范围（32 位 EXE/DLL？PDF/Office？脚本？）与所选模型的训练覆盖面一致。</p>

<h3>6.2 EMBER2024 良性侧标注噪声（硬核样本）</h3>
<p>在 Win64 val 的 20,000 条良性样本里，把「被全部 {hc['w64v']['nmodels']} 个 1537 维模型（含 int8）同时判 ≥0.5」的样本挑出来，有 <b>{hc['w64v']['core']} 个（{pct(hc['w64v']['core']/20000)}）</b>；被 ≥12 个模型同时命中的有 {sum(v for k,v in d64.items() if k>=12)} 个。被至少一个模型命中过的共有 {hc['w64v']['any']} 个（{pct(hc['w64v']['any']/20000)}）。分布：{hc_dist64}。Win32 val 同理：全部 {hc['w32v']['nmodels']} 个模型同时判 ≥0.5 的有 {hc['w32v']['core']} 个（{pct(hc['w32v']['core']/60000)}），分布：{hc_dist32}。</p>
<div class="tablewrap"><table><tr><th class="l">模型（Win64 val）</th><th>FP@0.5 总数</th><th>其中硬核（{hc['w64v']['core']} 个）</th><th>非硬核误报</th><th>原始误报率</th><th>剔除硬核后误报率</th></tr>{hc_rows}</table></div>
<p class="sub">12 个族内模型对同一批 92+298 个「良性」给出一致的高置信恶意分，说明更可能是 EMBER2024 良性标签混入了 PUP/灰产/标签错误样本，而不是模型集体过拟合。V3.2 Ultra / Turbo / Speedy 的 FP 里硬核占大头（131 里占 92 个），其余仅 39 个（0.19%）；V3.1 族和 V3.2 在非硬核样本上仍有 1.1%–1.6% 的真实误报，是它们自身分辨力较弱。</p>

<h3>6.3 验证集泄漏（影响指标可信度，不影响真实 PE 结论）</h3>
<div class="tablewrap"><table>
<tr><th class="l">模型</th><th class="l">泄漏来源</th><th>受影响切片</th><th>不受影响（干净）</th></tr>
<tr><td class="l">V3.2 Turbo</td><td class="l">训练集 v32_all = Win64 train + Win32 train + PDF train + theZoo <b>+ Win64 val + Win32 val</b></td><td>Win64 val、Win32 val、PDF train</td><td>PDF val、真实 PE</td></tr>
<tr><td class="l">M1 / M1 int8</td><td class="l">同上（在 v32_all 上九教师蒸馏）</td><td>Win64 val、Win32 val、PDF train</td><td>PDF val、真实 PE</td></tr>
<tr><td class="l">V3.2 Speedy / int8</td><td class="l">教师 Turbo 见过 Win64/Win32 val（软标签间接泄漏）</td><td>Win64 val、Win32 val（偏乐观）</td><td>PDF val、PDF train、真实 PE</td></tr>
</table></div>
<p class="sub">因此 Speedy 的 0.99937 AUC / 0.944 TPR、Turbo 的 0.99500 / 0.898、M1 的 0.98271 / 0.820 都应视为「偏乐观的样本内指标」，对外引用以本审计的误报测试结果和真实 PE 表现为准。V3.2 Ultra / Max / V3.2 的训练脚本只读了 train 文件，不透支 val。<br>另外 Turbo / M1 的训练依赖 <code>v32_all</code> 全模态集，它把 Win64/Win32 验证周混进 train 是一次流水线设计疏忽，下次训练应把 val 从 train 里剔掉再评估。</p>

<h3>6.4 特征提取器口径 bug（本轮最重要发现）</h3>
<p><code>training/extract_ember.py</code> 是给 theZoo 与真实 PE 提取 1537 维 EMBER2024 特征的工具。它和 EMBER2024 官方记录 schema（训练缓存用的口径）有 <b>5 处不一致</b>：</p>
<div class="tablewrap"><table>
<tr><th class="l">#</th><th class="l">问题</th><th class="l">旧实现</th><th class="l">官方口径（已改）</th></tr>
<tr><td class="l">1</td><td class="l"><code>dll_characteristics</code> 位桶</td><td class="l"><code>1 &lt;&lt; i</code>（1,2,4,… 位）</td><td class="l">官方从 0x0020 (HIGH_ENTROPY_VA) 起算的位掩码元组</td></tr>
<tr><td class="l">2</td><td class="l"><code>section</code> props 名称</td><td class="l"><code>MEM_CNT_CODE</code> 等</td><td class="l"><code>CNT_CODE</code> 等官方 9 项 + 补齐 <code>ALIGN_*</code></td></tr>
<tr><td class="l">3</td><td class="l"><code>data_directories</code></td><td class="l">少官方第 0 项 <code>{{has_relocs, has_dynamic_relocs}}</code></td><td class="l">补上首项后整体对位，共 16 项</td></tr>
<tr><td class="l">4</td><td class="l"><code>optional_header.magic</code></td><td class="l">字符串（"PE32"/"PE32+"）</td><td class="l">整数（523 / 267）</td></tr>
<tr><td class="l">5</td><td class="l"><code>string_counts</code> 关键词</td><td class="l">旧版键名/数量不同</td><td class="l">重写为官方 32 键（btc_wallet, cookie, http://, ipv4_addr, …）</td></tr>
</table></div>
<div class="callout bad"><b>影响</b>：用旧提取器算出来的真实 PE 特征与训练分布的字段是<b>错位</b>的——最常见的是 <code>data_directories[0]</code> 恒为 0 而训练集中该位对应「有重定位」的良性文件多为 1，加上节区属性整组错位、dll_characteristics 全 0。首轮审计时这直接伪造出了「V3.2 族在真实 PE 上误报 84%–88%」的结论；修复后同一批 PE 的误报降为 <b>0</b>。修复后抽检 <code>_cffi_backend.cp312-win_amd64.pyd</code> 的 dllchar 位桶、datadirs 值域均与 EMBER 良性分布一致。</div>
<ul class="tight">
  <li><b>已做</b>：<code>ember-work/training/extract_ember.py</code> 已修复并重新提取了 pe（3,063）与 winpe（391）两份特征，全部 18 个 checkpoint 已在新特征上重跑（本报告全部数字均出自修复后的结果）。修复版已同步进模型仓库 <code>training/extract_ember.py</code>。</li>
  <li><b>待确认（高优先级）</b>：WindGird Plus 客户端如果用 C# 实现了同一套特征提取（dll_characteristics 位、section 属性枚举名、data directories 是否含第 0 项、magic 类型、字符串关键词表），请按上表逐项核对——<b>客户端若沿用旧口径，就会复现「客户机上正常文件大量误报」的现象</b>（这与早前看到的 pidgenx.dll 误报截图是同一类问题的典型表现）。</li>
  <li><b>数据卫生</b>：<code>datasets/thezoo/thezoo_X.f16.npy</code>（1,930×1537）及 <code>/home/user/thezoo-work/ember/</code> 里的同名矩阵是旧 buggy 提取器产物（dllchar 位桶几乎全 0、datadirs 错位、keywords 稀疏），Turbo 与 M1 训练时把它当正样本用了。目前实测 Turbo/M1 在真实 PE 上表现最好（最大分 0.031），说明 1,930 条相对 426 万条占比太小、未造成可见危害；但口径不一致仍然是隐患，<b>建议</b>用修复版重提 theZoo 的 1,930 条特征并把 Turbo / M1 重训一遍（是否重训待拍板）。</li>
</ul>

<h3>6.5 int8 量化影响</h3>
<div class="tablewrap"><table><tr><th class="l">量化对</th><th>Win64 val</th><th>Win32 val</th><th>PDF val</th><th>PDF train</th><th>V3_1220 val</th><th class="sep">真实 PE</th></tr>{i8_rows}</table></div>
<p class="sub">单元格为「fp32 → int8（差值）」，按 FP@0.5 计数。5 组里差异全部在 ±0.15 个百分点以内，有几组 int8 误报反而更低（量化平滑了边界概率）。<b>4 个 int8 产物可以作为发布 / 端侧默认。</b>（V3 / V3 mini 无 int8 真实 PE 数据，因维度不同不适用。）</p>
</section>

<!-- ===== 7 选型与行动 ===== -->
<section id="s7">
<h2><span class="no">07</span>选型建议与行动清单</h2>
<h3>7.1 按场景选模型</h3>
<div class="tablewrap"><table><tr><th class="l">模型</th><th class="l">推荐定位</th><th>干净切片最差误报率</th><th>真实 PE 误报（/3,454）</th><th class="l">备注</th></tr>{rec_rows}</table></div>
<p class="sub">「干净切片最差误报率」取该模型所有未泄漏的 EMBER 切片中的最大 FP@0.5（V3 线为 v3v）。† / ‡ 同 §2。</p>

<h3>7.2 行动清单</h3>
<ul class="tight">
  <li><b>立刻</b>：<code>training/extract_ember.py</code> 修复版已同步至仓库（本次提交）；核对 Windows 客户端 C# 特征提取器是否与 EMBER2024 口径一致（§6.4 五点），不一致就修——这是真实环境误报的最大嫌疑源。</li>
  <li><b>立刻</b>：产品默认模型切换到 <b>V3.2 Speedy int8</b>（全模态，2 MB）或 <b>V3.2 Max</b>（只要 PE）；下架 V3.1 系作为「通用扫描」默认；V3.2 Ultra / Max / V3.2 不得用于 PDF。</li>
  <li><b>本周</b>：把 Turbo / M1 的验证集泄漏修掉（v32_all 的 train 剔除 win64/win32 val 后重训一版）再对外引用它们的 AUC / TPR；若不重训，至少在 README 中标注指标偏乐观（本次已在 METRICS 的 note 里标注）。</li>
  <li><b>可选</b>：用修复版提取器重提 theZoo 1,930 条特征并重训 Turbo / M1；重提后 theZoo 的 1,930 条也可以作为独立的「真实恶意」回归集加入 CI。</li>
  <li><b>持续</b>：把本审计的 <code>fp_audit/</code> 脚本（run_fp_audit.py、score_winpe.py）和 <code>fp_results.json</code> 作为回归基线，每次出新模型必须过一遍「真实 PE = 0 误报」这条红线。</li>
</ul>
</section>

<!-- ===== 8 附录 ===== -->
<section id="s8">
<h2><span class="no">08</span>附录：方法与可复现性</h2>
<ul class="tight">
  <li><b>打分方式</b>：直接加载各 checkpoint（best 权重；int8 为动态量化权重），前向 sigmoid 得 score ∈ [0,1]。全部在 CPU 上跑，18 个 checkpoint 单轮全切片耗时约 1 分钟。</li>
  <li><b>判定规则</b>：score ≥ 0.5 计 FP（主口径）；另统计 0.7 / 0.9 / 0.95 / 0.99 与按分位数（P90 / P99 / P99.9）的分布，以及使 FPR 达到 1e-2 / 1e-3 / 1e-4 的阈值。</li>
  <li><b>特征</b>：1537 维 EMBER2024 特征。EMBER 切片来自官方缓存/特征文件；真实 PE 用修复后的 <code>training/extract_ember.py</code> 从原始二进制提取。原始 ≤ 4MB 的样本才纳入（与 EMBER 训练一致）。</li>
  <li><b>真实 PE 池</b>：<code>fp_audit/pe_pool.json</code>（3,063 个 .NET 程序集，分类：dotnet-sdk-tools 2,022、dotnet-ref-assemblies 422、nuget-packages 195、dotnet-runtime 168、aspnetcore 139、dotnet-packs-other 117）；<code>fp_audit/win_pe_pool.json</code>（391 个原生 PE，来自 14 个 PyPI win_amd64 wheel）。原始文件未入库。</li>
  <li><b>数据文件</b>：<code>ember-work/fp_audit/fp_results.json</code>（各模型 × 各切片的完整分布、多阈值计数、top 命中名单）；<code>scores_*.npy</code> / <code>pe_scores_*.npy</code> / <code>winpe_scores_*.npy</code>（逐样本分数）；<code>verify_onnx.log</code>（ONNX 校验记录）；报告生成脚本 <code>fp_audit/make_report.py</code>。</li>
  <li><b>已知局限</b>：① 良性测试面以 EMBER2024 的官方划分与 .NET / Python 生态文件为主，覆盖不到 Office 文档、脚本（JS/VBS/PS1）、压缩包等形态；② v3v 只有 1220 维一个来源，V3 线缺少真实 PE 对照；③ 「真实 PE」虽为独立收集，但均为开发/运行库文件，不含游戏、驱动、安装包等更杂的 PE；④ Turbo / M1 / Speedy 的 EMBER 指标存在泄漏（已标注），其泛化结论只能依赖 PDF val 与真实 PE 两列。</li>
</ul>
<div class="callout"><b>一句话收尾</b>：本轮把「误报」从猜测变成了可量化结果——<b>真实的系统性误报只有两处（V3.1×32 位、V3.2 四款×PDF），都源于训练覆盖面而非模型本身</b>；客户端若仍有误报，优先排查特征提取口径是否与训练一致。</div>
</section>

<div class="foot">WindGird · Availtr 误报审计报告 · 2026-12-21 · 数据源 fp_audit/fp_results.json</div>
</div></body></html>"""
    return html


# ----------------------------------------------------------------------------- Markdown
def build_md(st) -> str:
    L = []
    A = L.append
    A("# WindGird / Availtr 全量误报审计报告（2026-12-21）\n")
    A("> 测试对象：18 个 checkpoint（12 主模型 + 5 个 int8 + 1 个中间产物 V3.2 Max init） × 122,608 条良性样本（7 个切片）。所有数字均为修正 `training/extract_ember.py` 特征提取口径后的结果。\n")
    A("## 1. 结论摘要\n")
    A("- **真实环境（3,454 个真实 PE：3,063 个 .NET 程序集 + 391 个 Python 原生扩展）**：V3.2 全系（Ultra / Turbo / Max(init) / Max / V3.2 / Speedy）+ M1 及 int8 全部 **0 误报**（score ≥ 0.5），最高分 ≤ 0.36；V3.1 族仅 Ultra 10 个、Lite 2–3 个。")
    A("- **V3.1 族（只训 Win64）扫 Win32 良性 PE：误报 13.2%–16.7%**（7,936–10,046 / 60,000）。V3.1 系不可用于 32 位 PE。")
    A("- **V3.2 Ultra / Max(init) / Max / V3.2（未训 PDF）扫 PDF 良性：误报 92.6%–99.5%**。这几款不可用于 PDF；需要 PDF 用 Turbo / Speedy / M1（0.40%–2.33%）。")
    A("- **验证集泄漏**：Turbo、M1 的训练集 v32_all 含 Win64/Win32 验证周；Speedy 教师 Turbo 见过。三者 EMBER Win64/Win32 列偏乐观；PDF val 与真实 PE 干净。")
    A("- **int8 量化**：5 组与 fp32 差异 ≤ 0.15 个百分点，真实 PE 误报无增加。")
    A("- **特征提取器 bug**：`training/extract_ember.py` 与 EMBER2024 官方 schema 有 5 处不一致（dll_characteristics 位移位、section props 命名、data_directories 缺首项导致错位 1、magic 类型、string_counts 键名），修复前在真实 PE 上伪造出 ~85% 的误报。已修复并重跑全部模型。\n")
    A("**选型速查**：端侧默认 V3.2 Speedy int8；高精度 V3.2 Max（PE）或 V3.2 Turbo（全模态）；低误报优先 M1；V3.1 系不要当通用引擎，V3.2 Ultra/Max/V3.2 不要扫 PDF。\n")
    A("## 2. 测试切片\n")
    A("| 切片 | 维度 | 样本数 | 来源 | 干净性 |")
    A("|---|---|---|---|---|")
    A("| w64v | 1537 | 20,000 | EMBER2024 Win64 val 最后 4 周（去重） | Turbo/M1 训练集包含（†）；Speedy 教师见过（‡）；其余干净 |")
    A("| w32v | 1537 | 60,000 | EMBER2024 Win32 val（去重） | 同上；对 V3.1 族是未见的 32 位域 |")
    A("| pdfv | 1537 | 2,000 | EMBER2024 PDF val | 全部干净 |")
    A("| pdft | 1537 | 24,000 | EMBER2024 PDF train 良性抽样 | Turbo/M1 训练集（†）；其余干净 |")
    A("| v3v | 1220 | 13,154 | V3_1220 val 良性 | 仅 V3 线 |")
    A("| pe | 1537 | 3,063 | 本机 .NET 程序集（3,046 托管 + 17 原生） | 全部干净 |")
    A("| winpe | 1537 | 391 | PyPI win_amd64 wheel 原生 PE（14 个包） | 全部干净 |\n")
    A("符号：† = 训练集直接包含；‡ = 蒸馏教师见过。无符号 = 干净。\n")
    A("## 3. 总览矩阵（FP@0.5 个数 / 误报率）\n")
    A("| 模型 | 维度 | 训练数据 | w64v | w32v | pdfv | pdft | v3v | 真实PE |")
    A("|---|---|---|---|---|---|---|---|---|")
    for r0 in st["matrix"]:
        cells = []
        for s in ["w64v", "w32v", "pdfv", "pdft", "v3v", "realpe"]:
            c = r0["cells"].get(s)
            if c is None:
                cells.append("—"); continue
            dag = "†" if c.get("leak") == "train" else ("‡" if c.get("leak") == "teacher" else "")
            cells.append(f"{c['k']:,} ({pct(c['rate'])}){dag}")
        A(f"| {r0['disp']} | {r0['dim']} | {r0['train']} | " + " | ".join(cells) + " |")
    A("")
    A("## 4. 真实 PE（3,454）\n")
    A("| 模型 | .NET 命中 /3,063 | 原生 wheel 命中 /391 | 合计 FP@0.5 | FP@0.9 | 均值 | 最大分 |")
    A("|---|---|---|---|---|---|---|")
    for r0 in st["pe_rows"]:
        A(f"| {r0['disp']} | {r0['pe_k']} | {r0['win_k']} | **{r0['fp05']}** | {r0['fp09']} | {r0['mean']:.5f} | {r0['max']:.3f} |")
    A("")
    for h in st["pe_hits"]:
        A(f"**{h['disp']}** 命中文件（score ≥ 0.5）：\n")
        A("| 文件 | 类型 | 来源 | 大小 | score |")
        A("|---|---|---|---|---|")
        for f in h["files"]:
            A(f"| `{f['name']}` | {'托管 .NET' if f['kind']=='managed' else '原生'} | {f['cat']} | {f['size']/1024:.0f} KB | {f['score']:.3f} |")
        A("")
    A("## 5. Win64 val 良性（20,000）\n")
    A("| 模型 | FP@0.5 | FP@0.7 | FP@0.9 | FP@0.99 | 中位数 | P99 | P99.9 | 最大 |")
    A("|---|---|---|---|---|---|---|---|---|")
    for k in ["v3.1_ultra", "v3.1_max", "v3.1", "v3.1_lite", "v3.1_lite_int8", "v3.2_ultra", "v3.2_max_init", "v3.2_max", "v3.2", "v3.2_turbo", "v3.2_speedy", "v3.2_speedy_int8", "m1", "m1_int8"]:
        v = row(k, "w64v"); lk = LEAK.get(k, {}).get("w64v"); dag = "†" if lk == "train" else ("‡" if lk == "teacher" else "")
        A(f"| {DISP[k]} | {v['fp']['0.5']['k']} ({pct(v['fp']['0.5']['rate'])}){dag} | {v['fp']['0.7']['k']} | {v['fp']['0.9']['k']} | {v['fp']['0.99']['k']} | {v['median']:.5f} | {v['p99']:.4f} | {v['p999']:.4f} | {v['max']:.4f} |")
    A("")
    A("## 6. Win32 val 良性（60,000）\n")
    A("| 模型 | 训练覆盖 | FP@0.5 | FP@0.9 | FP@0.99 | 中位数 | P99 | P99.9 |")
    A("|---|---|---|---|---|---|---|---|")
    for k in ["v3.1_ultra", "v3.1_max", "v3.1", "v3.1_lite", "v3.1_lite_int8", "v3.2_ultra", "v3.2_max_init", "v3.2_max", "v3.2", "v3.2_turbo", "v3.2_speedy", "v3.2_speedy_int8", "m1", "m1_int8"]:
        v = row(k, "w32v"); lk = LEAK.get(k, {}).get("w32v"); dag = "†" if lk == "train" else ("‡" if lk == "teacher" else "")
        tr = "仅 Win64" if k.startswith("v3.1") else "已训 Win32"
        A(f"| {DISP[k]} | {tr} | {v['fp']['0.5']['k']:,} ({pct(v['fp']['0.5']['rate'])}){dag} | {v['fp']['0.9']['k']:,} | {v['fp']['0.99']['k']:,} | {v['median']:.5f} | {v['p99']:.4f} | {v['p999']:.4f} |")
    A("")
    A("## 7. PDF 良性（val 2,000 / train 24,000）\n")
    A("| 模型 | 是否训练 PDF | val FP@0.5 | val FP@0.9 | val 中位数 | val 最大 | train FP@0.5 | train FP@0.9 | train 中位数 |")
    A("|---|---|---|---|---|---|---|---|---|")
    for k in ["v3.1_ultra", "v3.1_max", "v3.1", "v3.1_lite", "v3.1_lite_int8", "v3.2_ultra", "v3.2_max_init", "v3.2_max", "v3.2", "v3.2_turbo", "v3.2_speedy", "v3.2_speedy_int8", "m1", "m1_int8"]:
        a, b = row(k, "pdfv"), row(k, "pdft"); rec = "已训" if k.startswith(("v3.2_turbo", "v3.2_speedy", "m1")) else "未训"
        A(f"| {DISP[k]} | {rec} | {a['fp']['0.5']['k']} ({pct(a['fp']['0.5']['rate'])}) | {a['fp']['0.9']['k']} | {a['median']:.4f} | {a['max']:.4f} | {b['fp']['0.5']['k']:,} ({pct(b['fp']['0.5']['rate'])}) | {b['fp']['0.9']['k']:,} | {b['median']:.4f} |")
    A("")
    A("## 8. V3 线（1220 维，v3v 13,154）\n")
    A("| 模型 | FP@0.5 | FP@0.9 | FP@0.99 | 中位数 | P99 | 最大 |")
    A("|---|---|---|---|---|---|---|")
    for k in ["v3", "v3_int8", "v3_mini", "v3_mini_int8"]:
        v = row(k, "v3v")
        A(f"| {DISP[k]} | {v['fp']['0.5']['k']} ({pct(v['fp']['0.5']['rate'])}) | {v['fp']['0.9']['k']} | {v['fp']['0.99']['k']} | {v['median']:.5f} | {v['p99']:.4f} | {v['max']:.4f} |")
    A("")
    hc = st["hardcore"]
    A("## 9. 硬核样本（EMBER 良性侧标注噪声）\n")
    A(f"- Win64 val 20,000 中，被全部 {hc['w64v']['nmodels']} 个 1537 维模型同时判 ≥0.5 的有 **{hc['w64v']['core']} 个（{pct(hc['w64v']['core']/20000)}）**；被任一模型命中的共 {hc['w64v']['any']} 个。")
    A(f"- Win32 val 60,000 中，被全部 {hc['w32v']['nmodels']} 个模型同时判 ≥0.5 的有 **{hc['w32v']['core']} 个（{pct(hc['w32v']['core']/60000)}）**。")
    A("- 12 个模型对同一批样本给出一致的高置信恶意分，更可能是 EMBER2024 良性标签混入 PUP/灰产/错标，而非模型集体过拟合。\n")
    A("| 模型（Win64 val） | FP@0.5 | 其中硬核 | 非硬核误报 | 原始误报率 | 剔除硬核后 |")
    A("|---|---|---|---|---|---|")
    for k in ["v3.1_ultra", "v3.1_max", "v3.1", "v3.1_lite", "v3.2_ultra", "v3.2_max_init", "v3.2_max", "v3.2", "v3.2_turbo", "v3.2_speedy", "m1"]:
        fp = row(k, "w64v")["fp"]["0.5"]["k"]; core = hc["w64v"]["core"]; fph = min(fp, core)
        A(f"| {DISP[k]} | {fp} | {fph} | {fp - fph} ({pct((fp - fph) / 20000)}) | {pct(fp / 20000)} | {pct((fp - fph) / 20000)} |")
    A("")
    A("## 10. 阈值参考（干净切片合并 85,454 条）\n")
    A("| 模型 | FPR≈1% 阈值 | 误报数 | FPR≈0.1% 阈值 | 误报数 | 零误报阈值（>此值） | 误报数 |")
    A("|---|---|---|---|---|---|---|")
    for t in st["thr"]:
        m = MODELS[t["key"]]; sl = t["clean"]
        k2 = sum(zero_fp_count(t["key"], s, t["t2"]) for s in sl); n2 = sum(m["slices"][s]["n"] for s in sl)
        k3 = sum(zero_fp_count(t["key"], s, t["t3"]) for s in sl); k0 = sum(zero_fp_count(t["key"], s, t["t0"]) for s in sl)
        A(f"| {t['disp']} | {t['t2']:.4f} | {k2} ({k2 / n2 * 100:.3f}%) | {t['t3']:.4f} | {k3} | {t['t0']:.4f} | {k0} |")
    A("")
    A("## 11. int8 vs fp32（FP@0.5 计数：fp32 → int8）\n")
    A("| 量化对 | Win64 val | Win32 val | PDF val | PDF train | V3_1220 val | 真实 PE |")
    A("|---|---|---|---|---|---|---|")
    for p in st["int8"]:
        cells = []
        for c in p["cells"]:
            d = c["int8"] - c["fp32"]; sign = "±0" if d == 0 else (f"+{d}" if d > 0 else f"{d}")
            cells.append(f"{c['fp32']} → {c['int8']} ({sign})")
        real = f"{p['real_f32']} → {p['real_i8']}" if p["real_i8"] is not None else "—"
        A(f"| {p['fp32']} → {p['int8']} | " + " | ".join(cells) + f" | {real} |")
    A("")
    A("## 12. 关键发现：extract_ember.py 口径 bug\n")
    A("| # | 问题 | 旧实现 | 官方口径（已改） |")
    A("|---|---|---|---|")
    A("| 1 | dll_characteristics 位桶 | `1 << i` | 官方 0x0020 起的位掩码元组 |")
    A("| 2 | section props 名称 | `MEM_CNT_CODE` 等 | `CNT_CODE` 等 9 项 + 补 `ALIGN_*` |")
    A("| 3 | data_directories | 缺官方第 0 项 `{has_relocs, has_dynamic_relocs}` | 补首项后 16 项对位 |")
    A("| 4 | optional_header.magic | 字符串 | 整数 523 / 267 |")
    A("| 5 | string_counts 关键词 | 旧键名/数量不同 | 官方 32 键 |")
    A("")
    A("- 修复前真实 PE 特征与训练分布错位，伪造出 V3.2 族约 85% 的误报；修复后为 0/3,454。")
    A("- 修复版已同步到本仓库 `training/extract_ember.py`；**客户端 C# 特征提取器需按同样口径核对**。")
    A("- `datasets/thezoo/thezoo_X.f16.npy`（1,930×1537）及 `/home/user/thezoo-work/ember/` 中同名矩阵是旧 buggy 提取器产物，Turbo/M1 训练时使用过；占比小、实测未见危害，建议用修复版重提并重训（待拍板）。\n")
    A("## 13. 选型建议\n")
    A("| 模型 | 推荐定位 | 说明 |")
    A("|---|---|---|")
    rec = {
        "v3": "自有 1220 维场景", "v3_int8": "自有 1220 维（轻量）", "v3_mini": "自有 1220 维（端侧）", "v3_mini_int8": "自有 1220 维（端侧）",
        "v3.1_ultra": "仅限 64 位 PE", "v3.1_max": "64 位 PE", "v3.1": "64 位 PE", "v3.1_lite": "64 位 PE（端侧）", "v3.1_lite_int8": "64 位 PE（端侧）",
        "v3.2_ultra": "Win64+Win32 PE", "v3.2_turbo": "全模态（PE+PDF）", "v3.2_max_init": "中间产物，不单独用", "v3.2_max": "Win64+Win32 PE（推荐）",
        "v3.2": "Win64+Win32 PE", "v3.2_speedy": "全模态默认首选", "v3.2_speedy_int8": "全模态端侧首选（2 MB）", "m1": "全模态、最保守", "m1_int8": "全模态端侧、最保守",
    }
    note = {
        "v3.1_ultra": "Win32 误报 16.7%、真实 PE 10 个、PDF 3.7%，不建议做默认",
        "v3.1_max": "Win32 13.2%、真实 PE 0、PDF 0.1%",
        "v3.1": "Win32 14.0%、真实 PE 0、PDF 1.25%",
        "v3.1_lite": "Win32 14.9%、PDF 9.9%、真实 PE 2 个",
        "v3.1_lite_int8": "与 Lite 基本一致，真实 PE 3 个",
        "v3.2_ultra": "Win64 0.66% / Win32 1.47% / 真实 PE 0；未训 PDF（96%），不可扫 PDF",
        "v3.2_turbo": "Win64 0.66 / Win32 0.81 / PDF 0.45 / 真实 PE 0；验证集泄漏，EMBER 指标偏乐观",
        "v3.2_max_init": "Max 蒸馏初始化；PDF 95.5%",
        "v3.2_max": "Win64 0.73% / Win32 1.48% / 真实 PE 0（最大分 0.31）；未训 PDF",
        "v3.2": "Win64 1.58% / Win32 1.90% / 真实 PE 0；PDF 99.5%",
        "v3.2_speedy": "Win64 0.66% / Win32 0.81% / PDF 0.40% / 真实 PE 0（最大分 0.031）",
        "v3.2_speedy_int8": "与 Speedy fp32 一致；真实 PE 最大分 0.018",
        "m1": "PDF 1.40% / 真实 PE 0（最大分 0.28）；分数上限低",
        "m1_int8": "与 M1 fp32 基本一致",
        "v3": "v3v 0.87%", "v3_int8": "v3v 0.92%", "v3_mini": "v3v 0.87%", "v3_mini_int8": "v3v 0.87%",
    }
    for k in ORDER:
        A(f"| {DISP[k]} | {rec[k]} | {note.get(k, '')} |")
    A("")
    A("## 14. 局限\n")
    A("- 良性面以 EMBER2024 官方划分与 .NET / Python 生态文件为主，未覆盖 Office、脚本（JS/VBS/PS1）、压缩包等形态。")
    A("- V3 线（1220 维）只有 v3v 一个良性来源，缺真实 PE 对照。")
    A("- 「真实 PE」均为开发/运行库文件，不含游戏、驱动、安装包等更杂的 PE。")
    A("- Turbo / M1 / Speedy 的 EMBER Win64/Win32 列存在泄漏（已标注），泛化结论以 PDF val 与真实 PE 为准。\n")
    A("数据源：`fp_audit/fp_results.json`；完整版报告见对话交付的 HTML。")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    out_html = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "fp_audit_report.html")
    out_md = sys.argv[2] if len(sys.argv) > 2 else None
    st = build_stats()
    html = build_html(st)
    open(out_html, "w", encoding="utf-8").write(html)
    print("[report] html ->", out_html, len(html), "chars")
    if out_md:
        md = build_md(st)
        open(out_md, "w", encoding="utf-8").write(md)
        print("[report] md ->", out_md, len(md), "chars")