#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""文字起こしツール GUI — transcribe.py のフロントエンド（tkinter製）。

既存の transcribe.py を subprocess で呼び出すだけなので、CLI と完全に独立して動く。
重いモデルロードは別プロセスで走るため、GUI が固まらない。

起動:
  .venv\\Scripts\\pythonw.exe transcribe_gui.py   (コンソール窓なし)
  .venv\\Scripts\\python.exe  transcribe_gui.py   (ログ用コンソールあり)
"""
import os
import queue
import re
import subprocess
import sys
import threading
from pathlib import Path

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext

HERE = Path(__file__).resolve().parent
TRANSCRIBE_PY = HERE / "transcribe.py"
PYTHON = sys.executable  # GUI を起動した venv の python をそのまま使う
OV_PYTHON = HERE / ".venv-ov" / "Scripts" / "python.exe"  # iGPU実行用の別venv


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.proc = None
        self.worker = None
        self.log_queue: "queue.Queue" = queue.Queue()
        self.out_dir = None
        # transcribe.py が出す進捗行（[進捗] 文字起こし 44% ... 残り約 3:10）を拾う
        self._prog_re = re.compile(r"文字起こし (\d+)%.*残り約 ([\d:]+)")
        # キュー処理用の行（[ファイル] i/N name / [サマリ] 成功X件/失敗Y件 / [失敗ファイル] ...）
        self._file_re = re.compile(r"^\[ファイル\] (\d+)/(\d+) (.+)$")
        self._summary_re = re.compile(r"^\[サマリ\] 成功 (\d+)件 / 失敗 (\d+)件")
        self._failfiles_re = re.compile(r"^\[失敗ファイル\] (.+)$")
        self._summary = None
        self._failed_names = ""
        self.total_files = 0
        self.cancelling = False

        root.title("文字起こしツール")
        root.minsize(720, 620)
        pad = dict(padx=8, pady=4)

        # --- 入力ファイル（複数可・キュー） ---
        f1 = ttk.LabelFrame(root, text="入力ファイル（複数可）", padding=8)
        f1.pack(fill="x", **pad)
        self.files = []  # 内部はフルパスのリスト（表示はファイル名）
        list_wrap = ttk.Frame(f1)
        list_wrap.pack(side="left", fill="both", expand=True)
        self.file_list = tk.Listbox(list_wrap, height=5, selectmode="extended", activestyle="none")
        self.file_list.pack(side="left", fill="both", expand=True)
        sb = ttk.Scrollbar(list_wrap, orient="vertical", command=self.file_list.yview)
        sb.pack(side="right", fill="y")
        self.file_list.configure(yscrollcommand=sb.set)
        f1btns = ttk.Frame(f1)
        f1btns.pack(side="left", fill="y", padx=6)
        ttk.Button(f1btns, text="追加...", command=self.add_files).pack(fill="x", pady=2)
        ttk.Button(f1btns, text="選択削除", command=self.remove_selected).pack(fill="x", pady=2)
        ttk.Button(f1btns, text="クリア", command=self.clear_files).pack(fill="x", pady=2)

        # --- 設定 ---
        f2 = ttk.LabelFrame(root, text="設定", padding=8)
        f2.pack(fill="x", **pad)
        ttk.Label(f2, text="エンジン:").grid(row=0, column=0, sticky="nw", pady=2)
        self.engine_var = tk.StringVar(value="kotoba")
        ttk.Radiobutton(f2, text="kotoba（高精度・話者分離あり・低速）", variable=self.engine_var,
                        value="kotoba", command=self._sync_engine).grid(row=0, column=1, sticky="w")
        ttk.Radiobutton(f2, text="faster（高速・話者分離なし）", variable=self.engine_var,
                        value="faster", command=self._sync_engine).grid(row=1, column=1, sticky="w")

        ttk.Label(f2, text="話者数（任意）:").grid(row=2, column=0, sticky="w", pady=2)
        self.speakers_var = tk.StringVar()
        self.speakers_entry = ttk.Entry(f2, textvariable=self.speakers_var, width=8)
        self.speakers_entry.grid(row=2, column=1, sticky="w")
        ttk.Label(f2, text="（不明なら空欄 → 自動推定）").grid(row=2, column=2, sticky="w")

        self.punct_var = tk.BooleanVar(value=True)
        self.punct_chk = ttk.Checkbutton(f2, text="句読点を付与する", variable=self.punct_var)
        self.punct_chk.grid(row=3, column=1, sticky="w", pady=2)

        ttk.Label(f2, text="実行:").grid(row=4, column=0, sticky="nw", pady=2)
        self.device_var = tk.StringVar(value="cpu")
        ttk.Radiobutton(f2, text="CPU（従来）", variable=self.device_var,
                        value="cpu").grid(row=4, column=1, sticky="w")
        self.igpu_radio = ttk.Radiobutton(
            f2, text="iGPU（Intel Arc・文字起こし約5倍速・kotobaのみ）",
            variable=self.device_var, value="igpu")
        self.igpu_radio.grid(row=5, column=1, sticky="w")

        # --- 出力先 ---
        f3 = ttk.LabelFrame(root, text="出力先（空欄 → 入力と同じ場所）", padding=8)
        f3.pack(fill="x", **pad)
        self.outdir_var = tk.StringVar()
        ttk.Entry(f3, textvariable=self.outdir_var).pack(side="left", fill="x", expand=True)
        ttk.Button(f3, text="参照...", command=self.browse_outdir).pack(side="left", padx=6)

        # --- 実行 ---
        f4 = ttk.Frame(root)
        f4.pack(fill="x", **pad)
        self.run_btn = ttk.Button(f4, text="文字起こし開始", command=self.start)
        self.run_btn.pack(side="left")
        self.open_btn = ttk.Button(f4, text="出力フォルダを開く", command=self.open_outdir, state="disabled")
        self.open_btn.pack(side="left", padx=6)
        self.status_var = tk.StringVar(value="待機中")
        ttk.Label(f4, textvariable=self.status_var).pack(side="left", padx=10)

        # --- 進捗（残り時間） ---
        f_prog = ttk.Frame(root)
        f_prog.pack(fill="x", **pad)
        self.progress = ttk.Progressbar(f_prog, mode="determinate", maximum=100)
        self.progress.pack(side="left", fill="x", expand=True)
        self.eta_var = tk.StringVar(value="")
        ttk.Label(f_prog, textvariable=self.eta_var, width=24).pack(side="left", padx=8)

        # --- ログ ---
        f5 = ttk.LabelFrame(root, text="ログ", padding=8)
        f5.pack(fill="both", expand=True, **pad)
        self.log = scrolledtext.ScrolledText(f5, height=12, state="disabled", wrap="word")
        self.log.pack(fill="both", expand=True)

        self._sync_engine()
        self.root.after(100, self._drain_log)

    # --- UI ヘルパ ---
    def _sync_engine(self):
        # faster は話者分離なし＆iGPU非対応なので、話者数・句読点・iGPUを無効化する
        is_kotoba = self.engine_var.get() == "kotoba"
        enabled = "normal" if is_kotoba else "disabled"
        self.speakers_entry.configure(state=enabled)
        self.punct_chk.configure(state=enabled)
        self.igpu_radio.configure(state=enabled)
        if not is_kotoba:
            self.device_var.set("cpu")

    def add_files(self):
        paths = filedialog.askopenfilenames(
            title="音声・動画ファイルを選択（複数可）",
            filetypes=[("音声・動画", "*.wav *.mp3 *.m4a *.flac *.ogg *.aac *.mp4 *.mov *.mkv *.avi"),
                       ("すべてのファイル", "*.*")])
        for p in paths:
            p = str(Path(p))
            if p not in self.files:  # 重複は無視
                self.files.append(p)
                self.file_list.insert("end", Path(p).name)

    def remove_selected(self):
        for i in reversed(self.file_list.curselection()):
            self.file_list.delete(i)
            del self.files[i]

    def clear_files(self):
        self.file_list.delete(0, "end")
        self.files.clear()

    def browse_outdir(self):
        d = filedialog.askdirectory(title="出力先フォルダを選択")
        if d:
            self.outdir_var.set(d)

    def _append_log(self, text: str):
        self.log.configure(state="normal")
        self.log.insert("end", text)
        self.log.see("end")
        self.log.configure(state="disabled")

    def _drain_log(self):
        try:
            while True:
                item = self.log_queue.get_nowait()
                if isinstance(item, tuple) and item and item[0] == "__DONE__":
                    self._on_done(item[1])
                else:
                    self._append_log(item)
                    self._update_progress(item)
        except queue.Empty:
            pass
        self.root.after(100, self._drain_log)

    def _update_progress(self, text: str):
        # キュー: ファイル切替（[ファイル] i/N name）
        mf = self._file_re.match(text)
        if mf:
            idx, total, name = mf.group(1), mf.group(2), mf.group(3)
            self.status_var.set(f"{idx}/{total}: {name}")
            # 次のファイルの割合が出るまではアニメ表示に戻す
            self.progress.stop()
            self.progress.configure(mode="indeterminate")
            self.progress.start(12)
            self.eta_var.set("準備中...")
            return
        ms = self._summary_re.match(text)
        if ms:
            self._summary = (int(ms.group(1)), int(ms.group(2)))
            return
        mff = self._failfiles_re.match(text)
        if mff:
            self._failed_names = mff.group(1)
            return
        # 文字起こしの割合が出るまでは、フェーズ名だけアニメ表示で示す
        if "モデルを読み込み中" in text:
            self.eta_var.set("モデル読み込み中...")
            return
        if "話者分離中" in text:
            self.eta_var.set("話者分離中...")
            return
        if "話者分離完了" in text or "文字起こし対象" in text:
            self.eta_var.set("文字起こし中...")
            return
        m = self._prog_re.search(text)
        if not m:
            return
        pct, remain = int(m.group(1)), m.group(2)
        # 初回の割合を受け取った時点でアニメ → 確定バーへ切替える
        if str(self.progress.cget("mode")) != "determinate":
            self.progress.stop()
            self.progress.configure(mode="determinate")
        self.progress["value"] = pct
        self.eta_var.set(f"残り約 {remain}（{pct}%）")

    # --- 実行 ---
    def _to_cancel_button(self):
        self.run_btn.configure(text="キャンセル", command=self.cancel, state="normal")

    def _to_run_button(self):
        self.run_btn.configure(text="文字起こし開始", command=self.start, state="normal")

    def cancel(self):
        if self.proc is None or self.cancelling:
            return
        self.cancelling = True
        self.status_var.set("キャンセル中...")
        self.run_btn.configure(state="disabled")  # 二重押下防止（_on_doneで復帰）
        try:
            # 子プロセス（ffmpeg等）ごとツリーを強制終了。標準のtaskkillで完結。
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.proc.pid)],
                           creationflags=subprocess.CREATE_NO_WINDOW,
                           capture_output=True, text=True)
        except Exception as e:  # noqa: BLE001
            self.log_queue.put(f"\n[GUI] taskkill 失敗: {e}\n")
        # kill後は _run の stdout が EOF → ("__DONE__", rc) → _on_done に流れる

    def start(self):
        if self.proc is not None:
            return
        if not self.files:
            messagebox.showwarning("入力エラー", "入力ファイルを追加してください。")
            return
        missing = [p for p in self.files if not Path(p).exists()]
        if missing:
            messagebox.showwarning("入力エラー", "見つからないファイル:\n" + "\n".join(missing))
            return
        if not TRANSCRIBE_PY.exists():
            messagebox.showerror("エラー", f"transcribe.py が見つかりません:\n{TRANSCRIBE_PY}")
            return

        engine = self.engine_var.get()
        device = self.device_var.get()
        # iGPUはkotobaのみ・別venv(.venv-ov)が要る。条件を満たさなければCPUにフォールバック
        use_igpu = device == "igpu" and engine == "kotoba" and OV_PYTHON.exists()
        py = str(OV_PYTHON) if use_igpu else PYTHON
        cmd = [py, str(TRANSCRIBE_PY), *self.files, "--engine", engine,
               "--device", "igpu" if use_igpu else "cpu"]
        if engine == "kotoba":
            sp = self.speakers_var.get().strip()
            if sp:
                if not sp.isdigit():
                    messagebox.showwarning("入力エラー", "話者数は半角整数で入力してください。")
                    return
                cmd += ["--num-speakers", sp]
            if not self.punct_var.get():
                cmd += ["--no-punctuation"]
        outdir = self.outdir_var.get().strip().strip('"')
        if outdir:
            cmd += ["--output-dir", outdir]

        self.out_dir = outdir if outdir else str(Path(self.files[0]).parent)
        self.total_files = len(self.files)
        self.cancelling = False
        self._summary = None
        self._failed_names = ""

        self._to_cancel_button()
        self.open_btn.configure(state="disabled")
        self.status_var.set(f"処理中... 0/{self.total_files}")
        # 進捗バーを初期化。話者分離が終わるまで割合不明なのでアニメ表示にする
        self.progress.configure(mode="indeterminate")
        self.progress.start(12)
        self.eta_var.set("準備中...")
        self._append_log("\n$ " + " ".join(cmd) + "\n")

        self.worker = threading.Thread(target=self._run, args=(cmd,), daemon=True)
        self.worker.start()

    def _run(self, cmd):
        env = os.environ.copy()
        env["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        creationflags = 0
        if sys.platform == "win32":
            creationflags = subprocess.CREATE_NO_WINDOW
        rc = -1
        try:
            self.proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace",
                env=env, creationflags=creationflags)
            for line in self.proc.stdout:
                self.log_queue.put(line)
            self.proc.wait()
            rc = self.proc.returncode
        except Exception as e:  # noqa: BLE001
            self.log_queue.put(f"\n[GUI エラー] {e}\n")
        finally:
            self.proc = None
        self.log_queue.put(("__DONE__", rc))

    def _on_done(self, rc):
        self.progress.stop()
        self.progress.configure(mode="determinate")
        self._to_run_button()
        # (1) キャンセル — 終了コードに依らずフラグ優先
        if self.cancelling:
            self.progress["value"] = 0
            self.eta_var.set("")
            self.status_var.set("キャンセルしました")
            self.cancelling = False
            self._summary = None
            self._failed_names = ""
            messagebox.showinfo("キャンセル", "処理を中断しました。残りのファイルは処理されていません。")
            return
        ok, ng = self._summary if self._summary else (None, None)
        if ng:  # (2) 完走したが一部/全部失敗
            self.progress["value"] = 0
            self.eta_var.set("")
            self.status_var.set(f"完了: 成功 {ok}件 / 失敗 {ng}件")
            self.open_btn.configure(state="normal")
            messagebox.showwarning(
                "一部失敗",
                f"成功 {ok}件 / 失敗 {ng}件。\n失敗: {self._failed_names}\nログを確認してください。")
        elif rc == 0:  # (3) 全成功
            self.progress["value"] = 100
            self.eta_var.set("完了")
            n = ok if ok is not None else self.total_files
            self.status_var.set(f"完了（成功 {n}件）")
            self.open_btn.configure(state="normal")
            messagebox.showinfo("完了", f"全ファイルの文字起こしが完了しました。\n\n出力先:\n{self.out_dir}")
        else:  # (4) サマリ無し＋非ゼロ＝異常終了
            self.progress["value"] = 0
            self.eta_var.set("")
            self.status_var.set(f"失敗 (終了コード {rc})")
            messagebox.showerror("失敗", "処理が失敗しました。ログを確認してください。")
        self._summary = None
        self._failed_names = ""

    def open_outdir(self):
        if not (self.out_dir and Path(self.out_dir).exists()):
            return
        if sys.platform == "win32":
            os.startfile(self.out_dir)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.run(["open", self.out_dir])
        else:
            subprocess.run(["xdg-open", self.out_dir])


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
