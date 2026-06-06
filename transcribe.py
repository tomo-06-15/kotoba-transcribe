#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""高精度・日本語文字起こし CLI

エンジン:
  kotoba : kotoba-whisper-v2.2（話者分離＋句読点つき・既定・高精度）
  faster : faster-whisper + kotoba-whisper-v2.0-faster（CPU高速・話者分離なし）

出力（既定では入力と同じ場所に生成）:
  <name>.txt           プレーンテキスト
  <name>.speakers.txt  話者ラベル付き（話者1: ...）
  <name>.srt           字幕（タイムスタンプ＋話者ラベル）

使用例:
  python transcribe.py 会議.m4a --num-speakers 3
  python transcribe.py 講義.mp4 --engine faster
"""
import argparse
import contextlib
import math
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

# Windowsコンソールでも日本語を出力できるように
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


def to_wav16k(src: Path, dst: Path) -> None:
    """ffmpegで16kHz/mono/PCMのwavに変換（動画・各種音声に対応）。"""
    cmd = ["ffmpeg", "-y", "-i", str(src),
           "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dst)]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        sys.stderr.write((proc.stderr or "")[-2000:] + "\n")
        raise RuntimeError("ffmpegでの音声変換に失敗しました。")


def wav_duration(path: Path) -> float:
    with contextlib.closing(wave.open(str(path), "r")) as wf:
        return wf.getnframes() / float(wf.getframerate())


def fmt_ts(sec) -> str:
    """秒(float) -> SRTタイムコード HH:MM:SS,mmm"""
    ms = int(round((sec or 0.0) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1_000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


class SpeakerNamer:
    """SPEAKER_00 -> 話者1 のように出現順で日本語ラベルを割り当てる。"""
    def __init__(self):
        self._map = {}

    def label(self, spk):
        if not spk:
            return ""
        if spk not in self._map:
            self._map[spk] = f"話者{len(self._map) + 1}"
        return self._map[spk]


def _patch_speechbrain_lazy_import() -> None:
    """speechbrain の LazyModule が dunder 属性アクセス（inspect 等による
    hasattr(module, "__file__") など）で lazy import を暴発させないようにする。
    これが無いと pytorch_lightning の inspect.stack() が
    speechbrain.integrations.k2_fsa の lazy import を誘発し、optional 依存の
    k2 が未導入のため "No module named 'k2'" で落ちる。site-packages を
    書き換えず、実行時パッチで回避する。"""
    try:
        from speechbrain.utils import importutils as _imp
    except Exception:
        return
    if getattr(_imp.LazyModule, "_dunder_guard_patched", False):
        return
    _orig_getattr = _imp.LazyModule.__getattr__

    def _guarded(self, attr):
        if attr.startswith("__") and attr.endswith("__"):
            raise AttributeError(attr)
        return _orig_getattr(self, attr)

    _imp.LazyModule.__getattr__ = _guarded
    _imp.LazyModule._dunder_guard_patched = True


# OpenVINO(iGPU) 用モデル/キャッシュの場所。--device igpu のとき使用（別venv .venv-ov 必須）。
OV_MODEL_DIR = Path(__file__).resolve().parent / "ov_models" / "kw-v2.2-ov-fp16"
OV_CACHE_DIR = Path(__file__).resolve().parent / "ov_models" / ".ovcache"

# kotobaエンジンの進捗（残り時間）計測用の共有状態。処理中に更新される。
_PROG = {"total_chunks": None, "done_chunks": 0, "t0": None}


def _fmt_dur(sec) -> str:
    """秒 -> 「m:ss」または「h:mm:ss」の短い表記。"""
    sec = int(max(0, round(sec)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _install_kotoba_progress(pipe) -> None:
    """kotobaのカスタムpipelineに実行時パッチを当て、残り時間を出力させる。

    kotoba-whisper-v2.2 は「話者分離 → 区間をchunkに刻んでWhisper推論」と進む。
    推論はカスタムpipelineの _forward がチャンク単位で繰り返し呼ばれるので、
      (1) 話者分離の直後に総チャンク数を見積もり、
      (2) _forward が呼ばれるたびに進捗と残り時間を stdout に出す。
    site-packagesは無改変・実行時パッチのみ。torch/pyannote等のバージョンには
    一切依存しない（speechbrainパッチと同じ方針）。
    """
    CHUNK_LENGTH_S = 15            # run_kotoba が渡す chunk_length_s と一致させること
    STEP_S = CHUNK_LENGTH_S * 2.0 / 3.0  # chunk_iter の前進幅（stride=chunk/6 を両側に取るため）

    # --- 話者分離: 完了直後に総チャンク数を確定する ---
    sd_cls = type(pipe.model_speaker_diarization)
    if not getattr(sd_cls, "_prog_patched", False):
        _orig_call = sd_cls.__call__

        def _sd_call(self, audio, sampling_rate, num_speakers=None,
                     min_speakers=None, max_speakers=None, **kw):
            print("[進捗] 話者分離中...（完了するまで割合は出ません）", flush=True)
            t = time.time()
            ann = _orig_call(self, audio, sampling_rate=sampling_rate,
                             num_speakers=num_speakers, min_speakers=min_speakers,
                             max_speakers=max_speakers, **kw)
            total = 0
            for spk in ann.labels():
                for seg in ann.label_timeline(spk):
                    total += max(1, math.ceil(seg.duration / STEP_S))
            _PROG["total_chunks"] = max(total, 1)
            _PROG["done_chunks"] = 0
            _PROG["t0"] = time.time()
            print(f"[進捗] 話者分離完了（{time.time() - t:.1f}秒）。"
                  f"文字起こし対象 {_PROG['total_chunks']} チャンク", flush=True)
            return ann

        sd_cls.__call__ = _sd_call
        sd_cls._prog_patched = True

    # --- 文字起こし: チャンクが1つ終わるごとに残り時間を外挿して出す ---
    pipe_cls = type(pipe)
    if not getattr(pipe_cls, "_prog_patched", False):
        _orig_fwd = pipe_cls._forward

        def _fwd(self, model_inputs, **generate_kwargs):
            # このforwardで処理されるチャンク数（バッチサイズ）を先に把握する。
            # batch_size>1 では複数チャンクが束ねられるため、_forwardの呼び出し回数
            # ではなくバッチ内チャンク数で数える必要がある。
            feats = model_inputs.get("input_features")
            try:
                n_batch = int(feats.shape[0]) if feats is not None else 1
            except Exception:
                n_batch = 1
            out = _orig_fwd(self, model_inputs, **generate_kwargs)
            total = _PROG.get("total_chunks")
            if total:
                _PROG["done_chunks"] += n_batch
                done = min(_PROG["done_chunks"], total)
                el = time.time() - _PROG["t0"]
                pct = 100 if done >= total else min(int(done * 100 / total), 99)
                eta = el * (total - done) / done if done else 0.0
                print(f"[進捗] 文字起こし {pct}% ({done}/{total}) "
                      f"経過 {_fmt_dur(el)} / 残り約 {_fmt_dur(eta)}", flush=True)
            return out

        pipe_cls._forward = _fwd
        pipe_cls._prog_patched = True


def _swap_whisper_to_openvino(pipe) -> None:
    """pipe.model（Whisper）のみ OpenVINO の Intel Arc iGPU 実行に差し替える。
    話者分離(pyannote)・feature_extractor・tokenizer・句読点はCPU側を共有するため、
    出力は CPU版と一致する（PoCで一致率1.0000・タイムスタンプ一致を確認済み）。"""
    try:
        from optimum.intel import OVModelForSpeechSeq2Seq
    except ImportError:
        sys.exit("iGPU実行には .venv-ov 環境が必要です"
                 "（.venv-ov\\Scripts\\python.exe transcribe.py ... で実行してください）。")
    if not OV_MODEL_DIR.exists():
        sys.exit(f"OpenVINOモデルが見つかりません: {OV_MODEL_DIR}\n"
                 "先に optimum-cli export openvino でエクスポートしてください。")
    print("OpenVINO(iGPU)モデルを読み込み中...", flush=True)
    ov_model = OVModelForSpeechSeq2Seq.from_pretrained(
        str(OV_MODEL_DIR), device="GPU",
        ov_config={"CACHE_DIR": str(OV_CACHE_DIR)}, compile=False)
    # language/task/suppress_tokens 等を CPU版から引き継ぎ、config値も合わせる
    ov_model.generation_config = pipe.model.generation_config
    ov_model.config.max_source_positions = pipe.model.config.max_source_positions
    ov_model.compile()
    pipe.model = ov_model


def build_kotoba_pipe(args):
    """kotoba pipeline を1回だけ構築（speechbrainパッチ→pipeline→(iGPUなら)OV差替→進捗パッチ）。
    複数ファイル処理でもモデルロードを1回に抑えるため、構築と1ファイル処理を分離している。"""
    import torch
    from transformers import pipeline

    # speechbrain の lazy import 暴発を防いでから pipeline を構築する。
    _patch_speechbrain_lazy_import()

    # task を明示せず model だけ渡すことで、v2.2 のカスタムpipeline
    # （話者分離＋句読点を統合）が選択される。
    # iGPU(OpenVINO)では batch_size=1 が最速（自己回帰生成のバッチ化は逆に遅い）。CPUは従来通り。
    batch_size = 1 if getattr(args, "device", "cpu") == "igpu" else args.batch_size
    print("モデルを読み込み中...（初回は数十秒かかります）", flush=True)
    pipe = pipeline(
        model="kotoba-tech/kotoba-whisper-v2.2",
        torch_dtype=torch.float32,
        device="cpu",
        batch_size=batch_size,
        trust_remote_code=True,
    )

    # iGPU指定時は Whisper 計算のみ OpenVINO(Intel Arc iGPU) に差し替える
    # （話者分離・句読点はCPUのまま＝精度維持。OV系は遅延importでCPU実行に影響なし）
    if getattr(args, "device", "cpu") == "igpu":
        _swap_whisper_to_openvino(pipe)

    # 残り時間を表示できるよう、進捗計測の実行時パッチを当てる
    # （バージョン非依存・site-packagesは無改変）
    _install_kotoba_progress(pipe)
    return pipe


def transcribe_one_kotoba(pipe, wav: Path, args) -> list:
    """構築済み pipe で1ファイルを文字起こし（pipeを複数ファイルで使い回す）。"""
    # 前ファイルの進捗カウンタが残らないよう明示リセット
    # （SpeakerDiarizationラッパでも pipe() のたびに再設定されるが二重防御）。
    _PROG["total_chunks"] = None
    _PROG["done_chunks"] = 0
    _PROG["t0"] = None

    kwargs = {"chunk_length_s": 15, "add_punctuation": not args.no_punctuation}
    if args.num_speakers:
        kwargs["num_speakers"] = args.num_speakers
    if args.min_speakers:
        kwargs["min_speakers"] = args.min_speakers
    if args.max_speakers:
        kwargs["max_speakers"] = args.max_speakers

    result = pipe(str(wav), **kwargs)
    chunks = list(result.get("chunks", []) or [])
    # timestamp[0] で時系列に並べ替え（話者ごとにまとまっている場合の対策）
    chunks.sort(key=lambda c: (c.get("timestamp") or [0.0])[0] or 0.0)

    segs = []
    for c in chunks:
        ts = c.get("timestamp") or [None, None]
        segs.append({
            "start": ts[0],
            "end": ts[1] if len(ts) > 1 else None,
            "text": (c.get("text") or "").strip(),
            "speaker": c.get("speaker_id"),
        })
    return segs


def run_kotoba(wav: Path, args) -> list:
    """後方互換: 1回構築して1ファイル処理（旧API）。"""
    return transcribe_one_kotoba(build_kotoba_pipe(args), wav, args)


def build_faster_model(args):
    """faster-whisper モデルを1回だけ構築。"""
    from faster_whisper import WhisperModel
    print("モデルを読み込み中...（初回は数十秒かかります）", flush=True)
    return WhisperModel(args.model, device="cpu", compute_type="int8")


def transcribe_one_faster(model, wav: Path, args) -> list:
    """構築済み model で1ファイルを文字起こし（話者分離なし）。"""
    segments, _info = model.transcribe(
        str(wav), language="ja", beam_size=5, vad_filter=True,
    )
    segs = []
    for s in segments:
        segs.append({"start": s.start, "end": s.end,
                     "text": s.text.strip(), "speaker": None})
    return segs


def run_faster(wav: Path, args) -> list:
    """後方互換: 1回構築して1ファイル処理（旧API）。"""
    return transcribe_one_faster(build_faster_model(args), wav, args)


def write_outputs(segs: list, out_base: str) -> None:
    namer = SpeakerNamer()

    # 1) プレーンテキスト
    with open(out_base + ".txt", "w", encoding="utf-8") as f:
        f.write("".join(s["text"] for s in segs))

    # 2) 話者ラベル付き
    with open(out_base + ".speakers.txt", "w", encoding="utf-8") as f:
        last = None
        for s in segs:
            lbl = namer.label(s["speaker"])
            if lbl and lbl != last:
                f.write(f"\n{lbl}:\n")
                last = lbl
            f.write(s["text"])
            if not s["text"].endswith(("。", "、", "！", "？", ".", "!", "?")):
                f.write("\n")

    # 3) SRT字幕
    with open(out_base + ".srt", "w", encoding="utf-8") as f:
        for i, s in enumerate(segs, 1):
            lbl = namer.label(s["speaker"])
            prefix = f"[{lbl}] " if lbl else ""
            f.write(f"{i}\n{fmt_ts(s['start'])} --> {fmt_ts(s['end'])}\n"
                    f"{prefix}{s['text']}\n\n")


def _resolve_out_base(out_dir: Path, stem: str, used: set) -> str:
    """出力ベースパスを決める。同一バッチ内で重複する場合のみ _2,_3... を付ける
    （別フォルダの同名ファイルを1つの --output-dir に出すときの自己上書きを防ぐ）。
    1ファイル・非衝突時は従来どおり stem のまま＝出力は不変。"""
    candidate = str(out_dir / stem)
    n = 2
    while candidate in used:
        candidate = str(out_dir / f"{stem}_{n}")
        n += 1
    used.add(candidate)
    return candidate


def main():
    ap = argparse.ArgumentParser(
        description="高精度・日本語文字起こし（話者分離つき）")
    ap.add_argument("input", nargs="+", help="音声または動画ファイル（複数指定可・キュー処理）")
    ap.add_argument("--engine", choices=["kotoba", "faster"], default="kotoba",
                    help="kotoba=高精度・話者分離(既定) / faster=高速")
    ap.add_argument("--num-speakers", type=int, help="話者数が分かっている場合に指定")
    ap.add_argument("--min-speakers", type=int, help="最小話者数")
    ap.add_argument("--max-speakers", type=int, help="最大話者数")
    ap.add_argument("--no-punctuation", action="store_true", help="句読点付与を無効化")
    ap.add_argument("--batch-size", type=int, default=8, help="kotobaエンジンのバッチサイズ")
    ap.add_argument("--model", default="kotoba-tech/kotoba-whisper-v2.0-faster",
                    help="fasterエンジンのモデル")
    ap.add_argument("--device", choices=["cpu", "igpu"], default="cpu",
                    help="cpu=従来(既定) / igpu=Intel Arc iGPUでWhisperを高速化（kotobaのみ・.venv-ov必須）")
    ap.add_argument("--output-dir", help="出力先（既定は入力と同じ場所）")
    args = ap.parse_args()

    inputs = [Path(p) for p in args.input]
    total = len(inputs)

    # モデル/pipe は1回だけ構築し、全ファイルで使い回す（特にiGPUのロードは重いため）。
    if args.engine == "kotoba":
        engine_obj = build_kotoba_pipe(args)
    else:
        engine_obj = build_faster_model(args)

    ok, failed, used = [], [], set()
    for idx, src in enumerate(inputs, 1):
        print(f"[ファイル] {idx}/{total} {src.name}", flush=True)
        try:
            if not src.exists():
                raise FileNotFoundError(f"入力が見つかりません: {src}")
            out_dir = Path(args.output_dir) if args.output_dir else src.parent
            out_dir.mkdir(parents=True, exist_ok=True)
            out_base = _resolve_out_base(out_dir, src.stem, used)

            t0 = time.time()
            with tempfile.TemporaryDirectory() as td:
                wav = Path(td) / "audio16k.wav"
                print("音声を16kHz/monoに変換中...", flush=True)
                to_wav16k(src, wav)
                dur = wav_duration(wav)
                print(f"音声長: {dur:.1f}秒 / エンジン={args.engine} で処理開始...", flush=True)
                segs = (transcribe_one_kotoba(engine_obj, wav, args) if args.engine == "kotoba"
                        else transcribe_one_faster(engine_obj, wav, args))
            write_outputs(segs, out_base)
            el = time.time() - t0
            print(f"完了: {el:.1f}秒（実時間比 {el / max(dur, 0.1):.2f}x）")
            print(f"出力: {out_base}.txt / .speakers.txt / .srt")
            ok.append(src.name)
        except Exception as e:  # noqa: BLE001 — 1ファイル失敗してもキューは継続する
            print(f"[失敗] {src.name}: {e}", flush=True)
            failed.append(src.name)

    print(f"[サマリ] 成功 {len(ok)}件 / 失敗 {len(failed)}件", flush=True)
    if failed:
        print(f"[失敗ファイル] {'、'.join(failed)}", flush=True)
    sys.exit(0 if not failed else 2)


if __name__ == "__main__":
    main()
