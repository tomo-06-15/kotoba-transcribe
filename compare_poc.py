# -*- coding: utf-8 -*-
"""PoC 出力の精度比較（対 cpu 基準）。NPUクラッシュで未完だった判定を単独で行う。"""
import difflib
from pathlib import Path

ROOT = Path(r"C:\個人\文字起こし")


def read(name, ext):
    p = ROOT / f"_poc_{name}.{ext}"
    return p.read_text(encoding="utf-8") if p.exists() else None


names = ["cpu", "igpu_fp16", "igpu_int8"]
base = read("cpu", "txt")

print("=== テキスト一致率（対 cpu / difflib ratio）===")
for name in names:
    txt = read(name, "txt")
    if txt is None:
        print(f"{name:12} ファイル無し")
        continue
    ratio = difflib.SequenceMatcher(None, base, txt).ratio() if base else 0.0
    srt = read(name, "srt") or ""
    spk = read(name, "speakers.txt") or ""
    print(f"{name:12} 一致率={ratio:.4f}  本文字数={len(txt)}  srtキュー={srt.count(' --> ')}  話者ブロック={spk.count('話者')}")

print("\n=== 各構成の本文（全文）===")
for name in names:
    txt = read(name, "txt") or "(無し)"
    print(f"\n--- {name}.txt ---\n{txt}")

print("\n=== .srt 先頭8行（cpu と igpu_fp16 でタイムスタンプ比較）===")
for name in ["cpu", "igpu_fp16"]:
    srt = read(name, "srt") or "(無し)"
    print(f"\n--- {name}.srt ---")
    print("\n".join(srt.splitlines()[:8]))
