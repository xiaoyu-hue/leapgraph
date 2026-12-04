"""生成三角闭包实验的盲评页面（单文件，离线可用）。

页面只呈现三个词，不显示组别、配对关系、边权。
三个词的顺序已在采样阶段各自随机，避免位置暗示。
进度存 localStorage，导出格式直接喂 cycle_exp_score.py。
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
items = json.loads((ROOT / "cycle_exp_items.json").read_text(encoding="utf-8"))["items"]
data_js = json.dumps(items, ensure_ascii=False, separators=(",", ":"))

HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>三角闭包盲评</title>
<style>
  :root {
    --bg: #0f1115; --card: #171a21; --line: #262b36;
    --fg: #e8eaee; --dim: #8b93a3; --ok: #3fb950; --mid: #d29922; --no: #6e7681;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; min-height: 100vh; background: var(--bg); color: var(--fg);
    font: 16px/1.6 -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif;
    display: flex; align-items: center; justify-content: center; padding: 24px 16px 88px;
  }
  .wrap { width: 100%; max-width: 720px; }
  .bar { height: 4px; background: var(--line); border-radius: 2px; overflow: hidden; }
  .bar i { display: block; height: 100%; width: 0; background: var(--ok); transition: width .2s; }
  .head { display: flex; justify-content: space-between; color: var(--dim); font-size: 13px; margin: 10px 2px 28px; }
  .head b { color: var(--fg); font-weight: 600; }
  .words { display: flex; flex-wrap: wrap; gap: 12px; justify-content: center; margin-bottom: 34px; }
  .words span {
    background: var(--card); border: 1px solid var(--line); border-radius: 10px;
    padding: 18px 24px; font-size: 30px; font-weight: 600; letter-spacing: .04em;
  }
  .q { text-align: center; color: var(--dim); font-size: 15px; margin-bottom: 22px; }
  .btns { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
  .btns button {
    background: var(--card); color: var(--fg); border: 1px solid var(--line);
    border-radius: 10px; padding: 18px 8px; font-size: 15px; cursor: pointer;
    font-family: inherit; transition: border-color .15s, background .15s;
  }
  .btns button:hover { border-color: #3d4553; }
  .btns button kbd {
    display: block; margin-top: 6px; font-size: 11px; color: var(--dim);
    font-family: ui-monospace, monospace;
  }
  .btns button.yes.on { border-color: var(--ok); background: #14251a; }
  .btns button.later.on { border-color: var(--mid); background: #2a2110; }
  .btns button.no.on { border-color: var(--no); background: #1c1f26; }
  .foot {
    position: fixed; left: 0; right: 0; bottom: 0; background: #12141a;
    border-top: 1px solid var(--line); padding: 12px 16px;
    display: flex; align-items: center; justify-content: space-between;
    font-size: 13px; color: var(--dim); gap: 12px;
  }
  .foot .acts { display: flex; gap: 8px; flex-shrink: 0; }
  .foot button {
    background: var(--card); color: var(--fg); border: 1px solid var(--line);
    border-radius: 8px; padding: 7px 14px; font-size: 13px; cursor: pointer; font-family: inherit;
  }
  .foot button.primary { border-color: #2f6f3e; background: #1a3d24; }
  .foot button:disabled { opacity: .4; cursor: default; }
  .modal {
    position: fixed; inset: 0; background: rgba(0,0,0,.6); display: none;
    align-items: center; justify-content: center; padding: 20px;
  }
  .modal.on { display: flex; }
  .modal .box {
    background: var(--card); border: 1px solid var(--line); border-radius: 12px;
    padding: 22px; max-width: 460px; font-size: 14px; line-height: 1.7;
  }
  .modal .box p { margin: 0 0 16px; }
  .modal .box .acts { display: flex; gap: 8px; justify-content: flex-end; }
  @media (max-width: 480px) {
    .words span { font-size: 22px; padding: 14px 16px; }
    .btns { grid-template-columns: 1fr; }
    .foot { flex-direction: column; align-items: stretch; }
  }
</style>
</head>
<body>
<div class="wrap">
  <div class="bar"><i id="fill"></i></div>
  <div class="head">
    <div>第 <b id="cur">1</b> / <span id="total">60</span> 题</div>
    <div>已答 <b id="done">0</b></div>
  </div>
  <div class="words" id="words"></div>
  <div class="q">这三个词是在讲同一件事吗？<br>能放进同一个场景、画面或说法里就算「能」。</div>
  <div class="btns" id="btns">
    <button class="yes" data-v="1">能，同一件事<kbd>1</kbd></button>
    <button class="later" data-v="0">说不准<kbd>2</kbd></button>
    <button class="no" data-v="-1">不能，两码事<kbd>3</kbd></button>
  </div>
</div>

<div class="foot">
  <div id="stat">—</div>
  <div class="acts">
    <button id="btnPrev">上一题 ←</button>
    <button id="btnExport" class="primary">导出结果</button>
  </div>
</div>

<div class="modal" id="modal">
  <div class="box">
    <p id="mBody"></p>
    <div class="acts">
      <button id="mCancel">返回</button>
      <button id="mOk" class="primary">仍然导出</button>
    </div>
  </div>
</div>

<script>
const ITEMS = __DATA__;
const KEY = "cycle-exp-v1";
let ans = {};
try { ans = JSON.parse(localStorage.getItem(KEY) || "{}") || {}; } catch (e) { ans = {}; }
let idx = 0;

const $ = (s) => document.querySelector(s);
const save = () => localStorage.setItem(KEY, JSON.stringify(ans));
const answered = () => ITEMS.filter((it) => ans[it.id] !== undefined).length;

function render() {
  const it = ITEMS[idx];
  $("#words").innerHTML = it.words.map((w) => `<span>${w.replace(/[<>&]/g, "")}</span>`).join("");
  $("#cur").textContent = idx + 1;
  $("#total").textContent = ITEMS.length;
  const n = answered();
  $("#done").textContent = n;
  $("#fill").style.width = (100 * n / ITEMS.length) + "%";
  $("#btnPrev").disabled = idx === 0;
  document.querySelectorAll("#btns button").forEach((b) => {
    b.classList.toggle("on", ans[it.id] !== undefined && Number(b.dataset.v) === ans[it.id]);
  });
  const yes = Object.values(ans).filter((v) => v === 1).length;
  const mid = Object.values(ans).filter((v) => v === 0).length;
  const no = Object.values(ans).filter((v) => v === -1).length;
  $("#stat").textContent = `能 ${yes} · 说不准 ${mid} · 不能 ${no}`;
  window.scrollTo(0, 0);
}

function pick(v) {
  ans[ITEMS[idx].id] = v;
  save();
  if (idx < ITEMS.length - 1) { idx += 1; }
  render();
}

document.querySelectorAll("#btns button").forEach((b) => {
  b.addEventListener("click", () => pick(Number(b.dataset.v)));
});
$("#btnPrev").addEventListener("click", () => { if (idx > 0) { idx -= 1; render(); } });

document.addEventListener("keydown", (e) => {
  if (e.key === "1") pick(1);
  else if (e.key === "2") pick(0);
  else if (e.key === "3") pick(-1);
  else if (e.key === "ArrowLeft") { if (idx > 0) { idx -= 1; render(); } }
  else if (e.key === "ArrowRight") { if (idx < ITEMS.length - 1) { idx += 1; render(); } }
});

function closeModal() { $("#modal").classList.remove("on"); }
function showModal(text, allowForce) {
  $("#mBody").textContent = text;
  $("#mOk").style.display = allowForce ? "" : "none";
  $("#modal").classList.add("on");
}
$("#mCancel").addEventListener("click", closeModal);

function doExport() {
  const out = {
    answers: {},
    meta: {
      total: ITEMS.length,
      answered: answered(),
      source: "benchmark/cycle_exp.html",
      exported: new Date().toISOString(),
    },
  };
  ITEMS.forEach((it) => { if (ans[it.id] !== undefined) out.answers[it.id] = ans[it.id]; });
  const blob = new Blob([JSON.stringify(out, null, 1)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "cycle-exp-answers.json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 4000);
}

$("#btnExport").addEventListener("click", () => {
  const n = answered();
  if (n < ITEMS.length) {
    showModal(
      `还有 ${ITEMS.length - n} 题没答。不足 60 题也能算，但配对不完整的组会被剔除，` +
      `样本变少、结论更不稳。建议先答完。`, true);
    $("#mOk").onclick = () => { closeModal(); doExport(); };
  } else {
    doExport();
  }
});

render();
</script>
</body>
</html>
"""

(ROOT / "cycle_exp.html").write_text(
    HTML.replace("__DATA__", data_js), encoding="utf-8"
)
print(f"已生成 cycle_exp.html，{len(items)} 题，{len(HTML.encode()) // 1024} KB")
