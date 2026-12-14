"""Local desktop preview of the deployed scorer and the optional research adapters."""

import os
from queue import Empty, Queue
from threading import Thread
import tkinter as tk
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from korean_slop_killer.device import resolve_device
from scripts.score_pretrained import ROOT, NAMES, StyleClassifier, load_baseline, score, torch, checked_revision
from korean_slop_killer.editor import LocalEditor


UI_FONT = "Apple SD Gothic Neo" if sys.platform == "darwin" else "Malgun Gothic"
OPTIONS = {
    "일반 글  /  기존 감지기": None,
    "네이버 블로그  /  EXAONE 4.0 1.2B + 기존 감지기": "exaone-blog",
    "위키독스  /  EXAONE 4.0 1.2B + 기존 감지기": "exaone",
    "위키독스  /  Kanana 2 O 1.3B + 기존 감지기": "kanana",
}


def worker(requests, responses):
    device = resolve_device()
    if device == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
    baseline = model = loaded = None
    editor = LocalEditor(ROOT / ".venv/pretrained", device)
    while True:
        version, selected, text, target = requests.get()
        if not requests.empty():
            continue
        try:
            if baseline is None:
                baseline = load_baseline()
            if selected != loaded:
                loaded = model = None
                if selected:
                    model = StyleClassifier(selected, ROOT / ".venv/pretrained", device)
                    model.restore(ROOT / "artifacts" / NAMES[selected] / "adapter.safetensors")
                    loaded = selected
            results = []
            status = "경고가 표시된 원문 행을 선택하십시오." if target else ""
            fenced = False
            for number, raw in enumerate(text.splitlines(), 1):
                if not requests.empty():
                    break
                line = raw.strip()
                if line.startswith(("```", "~~~")):
                    fenced = not fenced
                    continue
                if fenced:
                    continue
                if not line:
                    continue
                compact = "".join(line.split())
                if len(line) < 50 or sum("가" <= c <= "힣" for c in compact) < 0.4 * len(compact):
                    results.append(f"{number}행   보류   50자 미만 또는 한글 비율 40% 미만")
                    continue
                if selected:
                    values = score(model, baseline, line)
                    value = values["blend"]
                    tokenized = model.tokenizer.encode(model.prepare(line), add_special_tokens=False)
                    note = "  앞 126토큰만 모델에 입력" if tokenized.overflowing else ""
                else:
                    value = baseline.score_paragraph(line)["score"]
                    note = ""
                label = "차단 기준" if value >= .8 else "경고" if value >= .65 else "통과"
                summary = f"{number}행   {label}   {value:.3f}{note}"
                if value >= .65:
                    summary += f"\n원문    {line}"
                    generated = editor.suggest(line) if target == number else None
                    edit = checked_revision(line, model, baseline, generated)
                    if edit:
                        note = "재검사 통과" if edit.passed else "검토용, 경고 유지"
                        summary += f"\n{note}   {value:.3f} → {edit.score:.3f}    {edit.text}"
                    else:
                        summary += "\n점수가 낮아진 수정안이 없어 원문을 유지했습니다."
                    if target == number:
                        status = f"{number}행 재검사 완료"
                    summary += "\n"
                else:
                    summary += "    " + line[:34]
                results.append(summary)
            mode = device.upper() if selected else "CPU"
            responses.put((version, f"{mode}   {len(results)}문단   {status}", results))
        except Exception as error:
            responses.put((version, "실행 오류", [str(error)]))


def main():
    root = tk.Tk()
    root.title("Korean Slop Killer  |  로컬 문단 검사")
    root.geometry("850x670")
    root.minsize(620, 430)
    frame = ttk.Frame(root, padding=16)
    frame.pack(fill="both", expand=True)
    ttk.Label(frame, text="한국어 문단 검사", font=(UI_FONT, 15, "bold")).pack(anchor="w")
    choice = ttk.Combobox(frame, values=list(OPTIONS), state="readonly", width=55)
    choice.current(0)
    choice.pack(fill="x", pady=8)
    ttk.Label(frame, text="한 줄에 한 문단씩 입력하십시오. 모델은 처음 선택할 때 불러옵니다.").pack(anchor="w")
    editor = ScrolledText(frame, height=7, wrap="word", font=(UI_FONT, 11), undo=True)
    editor.pack(fill="both", expand=True, pady=6)
    status = tk.StringVar(value="입력 대기")
    bar = ttk.Frame(frame)
    bar.pack(fill="x")
    ttk.Label(bar, textvariable=status).pack(side="left")
    output = ScrolledText(frame, height=6, wrap="word", font=(UI_FONT, 10), state="disabled")
    output.pack(fill="both", expand=True, pady=6)
    ttk.Label(frame, text="점수만으로 AI 사용 여부를 확정할 수 없습니다. 수정안은 원문과 대조한 뒤 사용하십시오.").pack(anchor="w")
    ttk.Label(frame, text="비상업 연구용  |  LG AI Research EXAONE 4.0  |  Powered by Kanana").pack(anchor="w")
    requests, responses = Queue(), Queue()
    Thread(target=worker, args=(requests, responses), daemon=True).start()
    version = 0
    pending = None

    def send(target=None):
        nonlocal pending
        pending = None
        requests.put((version, OPTIONS[choice.get()], editor.get("1.0", "end-1c"), target))

    def generate():
        nonlocal version
        if pending is not None:
            root.after_cancel(pending)
        version += 1
        target = int(editor.index("insert").split(".")[0])
        status.set(f"{target}행 검사 및 EXAONE 초안 작성 중")
        send(target)

    ttk.Button(bar, text="커서가 있는 행을 EXAONE으로 다시 쓰기", command=generate).pack(side="right")

    def changed(event):
        nonlocal version, pending
        if event.widget is editor:
            if not editor.edit_modified():
                return
            editor.edit_modified(False)
        version += 1
        if pending is not None:
            root.after_cancel(pending)
        status.set("검사 준비 중")
        output.configure(state="normal")
        output.delete("1.0", "end")
        output.configure(state="disabled")
        pending = root.after(200, send)

    def poll():
        try:
            while True:
                seq, message, lines = responses.get_nowait()
                if seq == version:
                    status.set(message)
                    output.configure(state="normal")
                    output.delete("1.0", "end")
                    output.insert("1.0", "\n".join(lines))
                    output.configure(state="disabled")
        except Empty:
            root.after(50, poll)

    editor.bind("<<Modified>>", changed)
    choice.bind("<<ComboboxSelected>>", changed)
    editor.focus_set()
    poll()
    root.mainloop()


if __name__ == "__main__":
    main()
