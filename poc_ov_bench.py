#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""OpenVINO iGPU/NPU PoC ベンチ。

test_meeting.wav で CPU基準 + {iGPU,NPU}×{fp16,int8} を実行し、
速度（全体/文字起こし部）と精度（対CPU一致率・srt整合）を比較する。
.venv-ov（torch CPU + openvino + optimum-intel）で実行すること:
  .venv-ov\\Scripts\\python.exe poc_ov_bench.py
"""
import sys
import time
import difflib
import json
import traceback
from pathlib import Path

ROOT = Path(r"C:\個人\文字起こし")
sys.path.insert(0, str(ROOT))

import transcribe as T  # 既存の変換/出力/パッチ/進捗を流用

OV_DIR = {
    "fp16": ROOT / "ov_models" / "kw-v2.2-ov-fp16",
    "int8": ROOT / "ov_models" / "kw-v2.2-ov-int8",
}
CACHE_DIR = str(ROOT / "ov_models" / ".ovcache")
WAV_SRC = ROOT / "test_meeting.wav"

# (名前, OVデバイス or None=CPU, 精度キー or None)
CONFIGS = [
    ("cpu",       None,  None),
    ("igpu_fp16", "GPU", "fp16"),
    ("igpu_int8", "GPU", "int8"),
    ("npu_fp16",  "NPU", "fp16"),
    ("npu_int8",  "NPU", "int8"),
]


def build_pipe(batch_size=1):
    import torch
    from transformers import pipeline
    T._patch_speechbrain_lazy_import()
    return pipeline(
        model="kotoba-tech/kotoba-whisper-v2.2",
        torch_dtype=torch.float32, device="cpu",
        batch_size=batch_size, trust_remote_code=True,
    )


def swap_to_ov(pipe, ov_dir, ov_device):
    """pipe.model のみ OpenVINO Whisper に差し替える。"""
    from optimum.intel import OVModelForSpeechSeq2Seq
    ov_model = OVModelForSpeechSeq2Seq.from_pretrained(
        str(ov_dir), device=ov_device,
        ov_config={"CACHE_DIR": CACHE_DIR}, compile=False,
    )
    # language/task/suppress_tokens 等を取りこぼさないよう CPU版から引き継ぐ
    ov_model.generation_config = pipe.model.generation_config
    ov_model.config.max_source_positions = pipe.model.config.max_source_positions
    ov_model.compile()
    pipe.model = ov_model


def run_once(pipe, wav, out_base):
    T._PROG.update({"total_chunks": None, "done_chunks": 0, "t0": None})
    t0 = time.time()
    result = pipe(str(wav), chunk_length_s=15, add_punctuation=True)
    t1 = time.time()
    chunks = list(result.get("chunks", []) or [])
    chunks.sort(key=lambda c: (c.get("timestamp") or [0.0])[0] or 0.0)
    segs = []
    for c in chunks:
        ts = c.get("timestamp") or [None, None]
        segs.append({"start": ts[0], "end": ts[1] if len(ts) > 1 else None,
                     "text": (c.get("text") or "").strip(),
                     "speaker": c.get("speaker_id")})
    T.write_outputs(segs, out_base)
    diar_done = T._PROG.get("t0")           # 話者分離完了時刻＝文字起こし開始
    asr = (t1 - diar_done) if diar_done else None
    return {"total": round(t1 - t0, 1), "asr": (round(asr, 1) if asr else None),
            "n_seg": len(segs)}


def srt_cues(path):
    p = Path(path)
    return p.read_text(encoding="utf-8").count(" --> ") if p.exists() else 0


def main():
    wavdir = ROOT / "_poc_tmp"
    wavdir.mkdir(exist_ok=True)
    wav = wavdir / "audio16k.wav"
    print("音声を16kHzに変換中...", flush=True)
    T.to_wav16k(WAV_SRC, wav)
    dur = T.wav_duration(wav)
    print(f"音声長 {dur:.1f}秒", flush=True)

    results = {}
    for name, ov_device, prec in CONFIGS:
        if ov_device and not OV_DIR[prec].exists():
            print(f"[SKIP] {name}: OVモデル未エクスポート {OV_DIR[prec]}", flush=True)
            results[name] = {"status": "skip", "reason": "model missing"}
            continue
        print(f"\n===== 構成 {name} =====", flush=True)
        try:
            pipe = build_pipe(batch_size=1)
            if ov_device:
                print(f"  OV差し替え device={ov_device} dir={OV_DIR[prec].name}", flush=True)
                swap_to_ov(pipe, OV_DIR[prec], ov_device)
            T._install_kotoba_progress(pipe)
            runs = []
            for i in (1, 2):   # 1回目=コンパイル含む / 2回目=CACHEヒット
                print(f"  run {i} ...", flush=True)
                r = run_once(pipe, wav, str(ROOT / f"_poc_{name}"))
                runs.append(r)
                print(f"    total={r['total']}s asr={r['asr']}s seg={r['n_seg']}", flush=True)
            results[name] = {"status": "ok", "runs": runs,
                             "srt_cues": srt_cues(ROOT / f"_poc_{name}.srt")}
        except Exception as e:
            print(f"  [FAIL] {name}: {e}", flush=True)
            traceback.print_exc()
            results[name] = {"status": "fail", "reason": str(e)}

    # ---- 判定（対CPU基準） ----
    base_txt_p = ROOT / "_poc_cpu.txt"
    base_txt = base_txt_p.read_text(encoding="utf-8") if base_txt_p.exists() else None
    base_asr = None
    if results.get("cpu", {}).get("status") == "ok":
        base_asr = results["cpu"]["runs"][-1]["asr"]

    print("\n\n========== 判定表（2回目＝キャッシュ後） ==========", flush=True)
    print(f"{'構成':<12}{'状態':<7}{'ASR秒':<8}{'倍率':<7}{'一致率':<9}{'srt':<5}", flush=True)
    for name, _, _ in CONFIGS:
        r = results.get(name, {})
        if r.get("status") != "ok":
            print(f"{name:<12}{r.get('status','?'):<7}{r.get('reason','')}", flush=True)
            continue
        asr2 = r["runs"][-1]["asr"]
        speedup = round(base_asr / asr2, 2) if (base_asr and asr2) else "-"
        ratio = "-"
        tp = ROOT / f"_poc_{name}.txt"
        if base_txt is not None and tp.exists():
            ratio = round(difflib.SequenceMatcher(
                None, base_txt, tp.read_text(encoding="utf-8")).ratio(), 4)
        print(f"{name:<12}{'ok':<7}{str(asr2):<8}{str(speedup):<7}{str(ratio):<9}{r['srt_cues']:<5}", flush=True)

    (ROOT / "_poc_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n結果 → _poc_results.json / 各構成出力 → _poc_<名前>.txt/.speakers.txt/.srt", flush=True)


if __name__ == "__main__":
    main()
