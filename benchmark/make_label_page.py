"""生成离线标注复核页 benchmark/label.html。

把 annotation_source.json 与 ai_prelabel.json 内联进单文件 HTML，
不依赖网络、不依赖服务端，双击即可用。

设计约束：
- 不显示候选词来自哪种方法、排第几名，避免标注被算法排名带偏。
- AI 预判默认填好，人只需确认或翻转；改动会被计数，导出时写进 meta，
  这样"到底有没有人复核过"是可查的，不会假装。
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
src = json.loads((ROOT / "annotation_source.json").read_text(encoding="utf-8"))
pre = json.loads((ROOT / "ai_prelabel.json").read_text(encoding="utf-8"))

payload = []
for item in src:
    seed = item["seed"]
    pre_labels = pre["labels"].get(seed, {})
    evidence = pre["evidence"].get(seed, {})
    conf = pre["confidence"].get(seed, {})
    payload.append({
        "seed": seed,
        "layer": item["layer"],
        "degree": item["degree"],
        "context": item["context"],
        "cands": [
            {
                "w": w,
                "ai": pre_labels.get(w, 0),
                "ev": evidence.get(w, ""),
                "conf": conf.get(w, "mid"),
            }
            for w in item["candidates"]
        ],
    })

DATA = json.dumps(payload, ensure_ascii=False)
POS = sum(1 for s in payload for c in s["cands"] if c["ai"] == 1)
TOTAL = sum(len(s["cands"]) for s in payload)

TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LeapGraph 标注复核</title>
<style>
  :root {
    --bg: #fbfbfa; --panel: #fff; --line: #e6e4df; --ink: #23211e;
    --muted: #7c7873; --yes: #1f7a4d; --yes-bg: #e8f5ee; --no: #8a8885;
    --accent: #2f5d8a; --warn: #a8641f;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--ink); font: 15px/1.65
    -apple-system, "PingFang SC", "Microsoft YaHei", "Segoe UI", sans-serif;
  }
  header {
    position: sticky; top: 0; z-index: 10; background: var(--panel);
    border-bottom: 1px solid var(--line); padding: 14px 24px;
  }
  .row { display: flex; align-items: center; gap: 16px; flex-wrap: wrap; }
  h1 { font-size: 17px; margin: 0; font-weight: 650; letter-spacing: .2px; }
  .stat { color: var(--muted); font-size: 13px; }
  .stat b { color: var(--ink); font-variant-numeric: tabular-nums; }
  .bar { flex: 1; min-width: 140px; height: 5px; background: #eeece7; border-radius: 3px; overflow: hidden; }
  .bar > i { display: block; height: 100%; width: 0; background: var(--accent); transition: width .25s; }
  button {
    font: inherit; font-size: 13px; padding: 7px 14px; border-radius: 7px;
    border: 1px solid var(--line); background: #fff; cursor: pointer; color: var(--ink);
  }
  button:hover { border-color: #cfcbc4; }
  button.primary { background: var(--ink); color: #fff; border-color: var(--ink); }
  button.primary:hover { background: #3a3733; }
  button:disabled { opacity: .45; cursor: not-allowed; }
  .layout { display: grid; grid-template-columns: 210px 1fr; gap: 0; align-items: start; }
  nav {
    position: sticky; top: 62px; max-height: calc(100vh - 62px); overflow: auto;
    padding: 14px 10px 40px; border-right: 1px solid var(--line);
  }
  nav a {
    display: flex; justify-content: space-between; gap: 8px; padding: 6px 10px;
    border-radius: 6px; color: var(--ink); text-decoration: none; font-size: 14px;
  }
  nav a:hover { background: #f1efea; }
  nav a.on { background: #e9eef4; color: var(--accent); font-weight: 600; }
  nav a .n { color: var(--muted); font-size: 12px; font-variant-numeric: tabular-nums; }
  main { padding: 22px 28px 90px; max-width: 940px; }
  .seed-head { display: flex; align-items: baseline; gap: 12px; margin-bottom: 4px; }
  .seed-head h2 { font-size: 24px; margin: 0; font-weight: 650; }
  .tag { font-size: 12px; color: var(--muted); border: 1px solid var(--line); padding: 1px 7px; border-radius: 20px; }
  .hint { color: var(--muted); font-size: 13px; margin: 2px 0 16px; }
  .ctx { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px; margin-bottom: 20px; }
  .ctx h3 { font-size: 12px; margin: 0 0 8px; color: var(--muted); font-weight: 600; letter-spacing: .5px; }
  .ctx p { margin: 0 0 8px; font-size: 14px; line-height: 1.8; color: #3a3733; }
  .ctx p:last-child { margin-bottom: 0; }
  .ctx p::before { content: "· "; color: #c9c5be; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(158px, 1fr)); gap: 9px; }
  .card {
    border: 1px solid var(--line); border-radius: 9px; padding: 9px 11px;
    background: var(--panel); cursor: pointer; user-select: none; transition: .12s;
  }
  .card:hover { border-color: #c8c3bb; }
  .card .w { font-size: 15px; display: flex; justify-content: space-between; gap: 6px; align-items: center; }
  .card .mark { font-size: 13px; color: var(--no); }
  .card .ev { font-size: 11.5px; color: var(--muted); margin-top: 4px; line-height: 1.5; display: none; }
  .card.yes { background: var(--yes-bg); border-color: #bfe0ce; }
  .card.yes .mark { color: var(--yes); font-weight: 700; }
  .card.yes .ev { display: block; color: #3f7a5c; }
  .card.touched { box-shadow: inset 3px 0 0 var(--warn); }
  .foot { position: fixed; bottom: 0; left: 210px; right: 0; background: var(--panel);
    border-top: 1px solid var(--line); padding: 11px 28px; display: flex; gap: 14px;
    align-items: center; justify-content: space-between; }
  .foot .stat { font-size: 13px; }
  .modal { position: fixed; inset: 0; background: rgba(30,28,26,.42); display: none;
    align-items: center; justify-content: center; padding: 20px; z-index: 50; }
  .modal.on { display: flex; }
  .modal .box { background: #fff; border-radius: 12px; padding: 22px 24px; max-width: 460px; width: 100%; }
  .modal h3 { margin: 0 0 10px; font-size: 16px; }
  .modal p { margin: 0 0 14px; font-size: 14px; color: #4a4641; line-height: 1.7; }
  .modal .acts { display: flex; gap: 10px; justify-content: flex-end; }
  kbd { background: #f1efea; border: 1px solid var(--line); border-bottom-width: 2px;
    border-radius: 4px; padding: 0 5px; font-size: 12px; font-family: inherit; }
  @media (max-width: 720px) {
    .layout { grid-template-columns: 1fr; }
    nav { position: static; max-height: none; border-right: 0; border-bottom: 1px solid var(--line); display: flex; gap: 6px; overflow-x: auto; }
    nav a { white-space: nowrap; }
    main { padding: 18px 15px 100px; }
    .foot { left: 0; padding: 11px 15px; }
  }
</style>
</head>
<body>
<header>
  <div class="row">
    <h1>LeapGraph 标注复核</h1>
    <span class="stat" id="stat"></span>
    <div class="bar"><i id="bar"></i></div>
    <button id="btnReset">重置</button>
    <button class="primary" id="btnExport">导出 labels.json</button>
  </div>
</header>

<div class="layout">
  <nav id="nav"></nav>
  <main id="main"></main>
</div>

<div class="foot">
  <span class="stat" id="footStat"></span>
  <span class="stat">点击卡片在「相关 / 无关」之间切换 · <kbd>←</kbd> <kbd>→</kbd> 换种子</span>
</div>

<div class="modal" id="modal">
  <div class="box">
    <h3 id="mTitle">导出</h3>
    <p id="mBody"></p>
    <div class="acts">
      <button id="mCancel">取消</button>
      <button class="primary" id="mOk">仍然导出</button>
    </div>
  </div>
</div>

<script id="payload" type="application/json">__DATA__</script>
<script>
const DATA = JSON.parse(document.getElementById('payload').textContent);
const KEY = 'leapgraph-labels-v1';
const TOTAL = __TOTAL__, PRESET_POS = __POS__;

let state = load();
let cur = 0;

function load() {
  try {
    const raw = localStorage.getItem(KEY);
    if (raw) {
      const s = JSON.parse(raw);
      if (s && s.labels && Object.keys(s.labels).length === DATA.length) return s;
    }
  } catch (e) {}
  const labels = {}, touched = {};
  DATA.forEach(s => {
    labels[s.seed] = {}; touched[s.seed] = {};
    s.cands.forEach(c => { labels[s.seed][c.w] = c.ai; touched[s.seed][c.w] = false; });
  });
  return { labels, touched };
}

function save() {
  try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) {}
}

function countTouched() {
  let n = 0;
  DATA.forEach(s => s.cands.forEach(c => { if (state.touched[s.seed][c.w]) n++; }));
  return n;
}

function renderNav() {
  const nav = document.getElementById('nav');
  nav.innerHTML = DATA.map((s, i) => {
    const done = s.cands.filter(c => state.labels[s.seed][c.w] === 1).length;
    return `<a href="#s${i}" class="${i === cur ? 'on' : ''}" data-i="${i}"
      title="AI 预判相关 ${done} 个 / 共 ${s.cands.length} 个">
      <span>${s.seed}</span><span class="n">${done}/${s.cands.length}</span></a>`;
  }).join('');
  nav.querySelectorAll('a').forEach(a => {
    a.onclick = e => { e.preventDefault(); cur = +a.dataset.i; renderAll(); };
  });
}

function renderMain() {
  const s = DATA[cur];
  const main = document.getElementById('main');
  const ctx = s.context.map(p => `<p>${esc(p)}</p>`).join('');
  const cards = s.cands.map((c, i) => {
    const v = state.labels[s.seed][c.w];
    const t = state.touched[s.seed][c.w] ? ' touched' : '';
    const ev = c.ev ? `<div class="ev">${esc(c.ev)}</div>` : '';
    return `<div class="card ${v ? 'yes' : ''}${t}" data-w="${esc(c.w)}" data-i="${i}">
      <div class="w"><span>${esc(c.w)}</span><span class="mark">${v ? '✓' : '—'}</span></div>${ev}
    </div>`;
  }).join('');

  main.innerHTML = `
    <div class="seed-head"><h2>${esc(s.seed)}</h2>
      <span class="tag">度 ${s.degree}</span><span class="tag">${s.layer}</span></div>
    <div class="hint">判断每个词与「${esc(s.seed)}」在原文语境里是否真有实质关联。绿框是 AI 的判断，<b>不是答案</b>——全部照收就等于没复核。左侧黄条表示你改过这一条。</div>
    <div class="ctx"><h3>原文段落</h3>${ctx}</div>
    <div class="grid">${cards}</div>`;

  main.querySelectorAll('.card').forEach(el => {
    el.onclick = () => {
      const w = el.dataset.w;
      state.labels[s.seed][w] = state.labels[s.seed][w] ? 0 : 1;
      state.touched[s.seed][w] = true;
      save(); renderAll();
    };
  });
}

function renderStats() {
  let yes = 0;
  DATA.forEach(s => s.cands.forEach(c => { if (state.labels[s.seed][c.w] === 1) yes++; }));
  const t = countTouched();
  document.getElementById('stat').innerHTML =
    `${DATA.length} 个种子 · <b>${TOTAL}</b> 个词对 · 判相关 <b>${yes}</b> · 改动 <b>${t}</b>`;
  document.getElementById('bar').style.width = (t / TOTAL * 100) + '%';
  const s = DATA[cur];
  const y = s.cands.filter(c => state.labels[s.seed][c.w] === 1).length;
  document.getElementById('footStat').innerHTML =
    `当前「${esc(s.seed)}」：${y}/${s.cands.length} 判相关 · 全文已改 <b>${t}</b>/${TOTAL}`;
}

function renderAll() { renderNav(); renderMain(); renderStats(); }

function esc(x) {
  return String(x).replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
}

document.getElementById('btnReset').onclick = () => {
  if (!confirm('清空所有改动，回到 AI 预标状态？')) return;
  localStorage.removeItem(KEY); state = load(); renderAll();
};

const modal = document.getElementById('modal');
function ask(title, body, onOk) {
  document.getElementById('mTitle').textContent = title;
  document.getElementById('mBody').innerHTML = body;
  modal.classList.add('on');
  document.getElementById('mOk').onclick = () => { modal.classList.remove('on'); onOk(); };
  document.getElementById('mCancel').onclick = () => modal.classList.remove('on');
}

document.getElementById('btnExport').onclick = () => {
  const t = countTouched();
  const pct = (t / TOTAL * 100).toFixed(0);
  const body = t === 0
    ? `你还没有改动任何一条。这样导出的文件<b>等于 AI 预标的原样</b>，不能当作人工标注使用——直接拿它跑分，等于让 AI 给自己打分。<br><br>确定要导出吗？`
    : `共 ${TOTAL} 个词对，你改动了 <b>${t}</b> 个（${pct}%）。<br><br>导出后可直接运行：<br><code>python3 benchmark/score.py heldout-labels.json</code>`;
  ask(t === 0 ? '没有人工改动' : '导出标注', body, doExport);
};

function doExport() {
  const out = {
    meta: {
      source: 'benchmark/label.html',
      total: TOTAL,
      touched: countTouched(),
      preset_positives: PRESET_POS,
      exported_at: new Date().toISOString(),
      note: '由人工复核页导出；touched 为 0 表示未做任何人工改动',
    },
    labels: state.labels,
  };
  const blob = new Blob([JSON.stringify(out, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'heldout-labels.json';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}

document.addEventListener('keydown', e => {
  if (modal.classList.contains('on')) return;
  if (e.key === 'ArrowRight' && cur < DATA.length - 1) { cur++; renderAll(); }
  if (e.key === 'ArrowLeft' && cur > 0) { cur--; renderAll(); }
});

renderAll();
</script>
</body>
</html>
"""

html = TEMPLATE.replace("__DATA__", DATA).replace("__TOTAL__", str(TOTAL)).replace("__POS__", str(POS))
(ROOT / "label.html").write_text(html, encoding="utf-8")
print(f"已生成 label.html：{len(html)//1024} KB，{len(payload)} 个种子，{TOTAL} 个词对，AI 预标判相关 {POS} 个")
