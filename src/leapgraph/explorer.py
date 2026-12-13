"""单文件离线思维探索器。

生成一个不依赖服务器、不加载外部资源的 HTML 文件。数据只嵌入用户
主动生成的本地文件；浏览器中的反馈先保存在页面状态，可导出 JSON，
不会自动上传，也不会静默改写个人图。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from leapgraph.service import LeapGraph


def explorer_data(
    graph: LeapGraph,
    *,
    max_nodes: int | None = None,
    max_neighbors: int = 50,
    max_evidence_per_node: int = 12,
) -> dict[str, object]:
    """导出探索器需要的确定性数据。

    max_nodes 用于手机端轻量版：优先保留作者标注概念，再按度数保留
    核心概念，避免单文件过大导致移动端打不开。
    """
    if max_nodes is not None and max_nodes < 1:
        raise ValueError("max_nodes 必须为正整数")
    all_concepts = sorted(
        graph.graph.nodes,
        key=lambda concept: (
            concept not in graph.thinking.concepts,
            -len(graph.graph.neighbors(concept)),
            concept,
        ),
    )
    selected = set(all_concepts[:max_nodes] if max_nodes else all_concepts)
    nodes = []
    for concept in sorted(selected):
        annotation = graph.thinking.concepts.get(concept)
        neighbors = sorted(
            (
                item
                for item in graph.graph.neighbors(concept).items()
                if item[0] in selected
            ),
            key=lambda item: (-item[1], item[0]),
        )
        evidence_ids = [
            record.id for record in graph.records if concept in record.concepts
        ][:max_evidence_per_node]
        nodes.append({
            "concept": concept,
            "degree": len(neighbors),
            "roles": [role.value for role in graph.thinking.role_of(concept)],
            "status": annotation.status.value if annotation else "candidate",
            "note": annotation.note if annotation else None,
            "neighbors": [
                {
                    "concept": name,
                    "weight": weight,
                    "cooccurrence": graph.graph.cooccurrence(concept, name),
                    "roles": [role.value for role in graph.thinking.role_of(name)],
                }
                for name, weight in neighbors[:max_neighbors]
            ],
            "evidence_ids": evidence_ids,
        })

    referenced_record_ids: set[int] = set()
    for node in nodes:
        raw_evidence_ids = node["evidence_ids"]
        if isinstance(raw_evidence_ids, list):
            referenced_record_ids.update(
                item for item in raw_evidence_ids if isinstance(item, int)
            )
    return {
        "nodes": nodes,
        "records": [
            {
                "id": record.id,
                "text": record.text or "、".join(record.concepts),
                "source": record.source,
                "source_kind": record.source_kind,
                "concepts": list(record.concepts),
            }
            for record in graph.records
            if record.id in referenced_record_ids
        ],
        "relations": [
            {
                "source": item.source,
                "target": item.target,
                "kind": item.kind.value,
                "status": item.status.value,
                "note": item.note,
                "evidence_ids": list(item.evidence_ids),
            }
            for item in sorted(
                graph.thinking.relations.values(),
                key=lambda item: (item.source, item.target, item.kind),
            )
            if item.source in selected and item.target in selected
        ],
        "feedback": [
            {
                "target": item.target,
                "decision": item.decision.value,
                "note": item.note,
                "created_at": item.created_at,
            }
            for item in graph.thinking.feedback
        ],
        "open_loops": [
            {
                "kind": item.kind,
                "concept": item.concept,
                "reason": item.reason,
                "next_action": item.next_action,
            }
            for item in graph.open_loops()
            if any(concept in item.concept for concept in selected)
        ],
        "stats": {
            "nodes": len(nodes),
            "edges": sum(
                len(node["neighbors"]) if isinstance(node["neighbors"], list) else 0
                for node in nodes
            ) // 2,
            "records": len(referenced_record_ids),
            "total_nodes": len(graph.graph.nodes),
        },
    }


def render_explorer(
    graph: LeapGraph,
    *,
    title: str = "LeapGraph 思维探索器",
    max_nodes: int | None = None,
    max_neighbors: int = 50,
    max_evidence_per_node: int = 12,
) -> str:
    """渲染单文件离线 HTML。"""
    payload = json.dumps(
        explorer_data(
            graph,
            max_nodes=max_nodes,
            max_neighbors=max_neighbors,
            max_evidence_per_node=max_evidence_per_node,
        ),
        ensure_ascii=False,
        separators=(",", ":"),
    ).replace(
        "</", "<\\/"
    )
    safe_title = (
        title.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    )
    return _HTML_TEMPLATE.replace("__TITLE__", safe_title).replace(
        "__DATA__", payload
    )


def write_explorer(
    graph: LeapGraph,
    path: str | Path,
    *,
    title: str = "LeapGraph 思维探索器",
    max_nodes: int | None = None,
    max_neighbors: int = 50,
    max_evidence_per_node: int = 12,
) -> Path:
    """写出探索器 HTML，并返回路径。"""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        render_explorer(
            graph,
            title=title,
            max_nodes=max_nodes,
            max_neighbors=max_neighbors,
            max_evidence_per_node=max_evidence_per_node,
        ),
        encoding="utf-8",
    )
    return output


_HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root{color-scheme:light dark;--bg:#f6f7f9;--panel:#fff;--text:#17202a;--muted:#667085;--line:#d9dee7;--accent:#2563eb;--accent-soft:#e8efff;--warn:#b45309}
@media(prefers-color-scheme:dark){:root{--bg:#10141b;--panel:#171d27;--text:#eef2f7;--muted:#9aa7ba;--line:#2b3545;--accent:#7aa7ff;--accent-soft:#1d2c4d;--warn:#fbbf24}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.55 system-ui,-apple-system,"PingFang SC","Microsoft YaHei",sans-serif}
header{padding:22px 24px 14px;display:flex;gap:16px;align-items:end;justify-content:space-between;flex-wrap:wrap}
h1{font-size:24px;margin:0}.sub{color:var(--muted);margin-top:4px}
main{display:grid;grid-template-columns:320px 1fr;gap:16px;padding:0 24px 24px}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:16px;min-width:0}
input,button,select{font:inherit;color:var(--text);background:var(--panel);border:1px solid var(--line);border-radius:9px;padding:8px 10px}
button{cursor:pointer}button:hover{border-color:var(--accent)}input{width:100%}
.concept-list{margin-top:12px;max-height:68vh;overflow:auto;display:grid;gap:6px}
.concept{text-align:left;display:flex;justify-content:space-between;gap:10px}.concept.active{background:var(--accent-soft);border-color:var(--accent)}
.muted{color:var(--muted)}.chips{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0}.chip{border:1px solid var(--line);border-radius:999px;padding:2px 9px;font-size:13px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px}.card{border:1px solid var(--line);border-radius:12px;padding:12px}
.neighbor{width:100%;text-align:left;margin:5px 0}.evidence{border-left:3px solid var(--accent);padding:6px 10px;margin:9px 0;background:var(--accent-soft)}
.warn{color:var(--warn)}.actions{display:flex;flex-wrap:wrap;gap:8px;margin-top:12px}
@media(max-width:820px){main{grid-template-columns:1fr}.concept-list{max-height:36vh}}
</style>
</head>
<body>
<header>
  <div><h1>__TITLE__</h1><div class="sub" id="stats"></div></div>
  <div class="actions">
    <button id="walk">随机跳跃 12 步</button>
    <button id="export">导出反馈 JSON</button>
  </div>
</header>
<main>
  <section class="panel">
    <input id="search" placeholder="搜索概念、角色或证据">
    <div class="concept-list" id="list"></div>
  </section>
  <section class="panel" id="detail"></section>
</main>
<script>
const DATA = __DATA__;
const byConcept = new Map(DATA.nodes.map(n => [n.concept, n]));
const byRecord = new Map(DATA.records.map(r => [r.id, r]));
for(const n of DATA.nodes){ n.evidence = n.evidence_ids.map(id => byRecord.get(id)).filter(Boolean); }
let selected = DATA.nodes.slice().sort((a,b)=>b.degree-a.degree || a.concept.localeCompare(b.concept))[0]?.concept;
const pendingFeedback = [];
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
document.querySelector("#stats").textContent = `${DATA.stats.nodes} 个概念 · ${DATA.stats.edges} 条关系 · ${DATA.stats.records} 个证据片段 · ${DATA.open_loops.length} 个未闭合结构`;

function renderList(){
  const q = document.querySelector("#search").value.trim().toLowerCase();
  const nodes = DATA.nodes.filter(n => !q || n.concept.toLowerCase().includes(q) || n.roles.join(" ").includes(q) || n.evidence.some(e => e.text.toLowerCase().includes(q)))
    .sort((a,b)=>b.degree-a.degree || a.concept.localeCompare(b.concept));
  document.querySelector("#list").innerHTML = nodes.map(n =>
    `<button class="concept ${n.concept===selected?'active':''}" data-concept="${esc(n.concept)}"><span>${esc(n.concept)}</span><span class="muted">${n.degree}</span></button>`
  ).join("") || '<p class="muted">没有匹配概念。</p>';
  document.querySelectorAll("[data-concept]").forEach(el => el.onclick = () => select(el.dataset.concept));
}
function relationHtml(concept){
  const rels = DATA.relations.filter(r => r.source===concept || r.target===concept);
  if(!rels.length) return '<p class="muted">尚无作者标注关系。</p>';
  return rels.map(r => `<div class="card"><b>${esc(r.source)}</b> —${esc(r.kind)}→ <b>${esc(r.target)}</b><div class="muted">${esc(r.status)}${r.note ? " · " + esc(r.note) : ""}</div>
    <div class="actions"><button data-feedback="accept" data-target="${esc(r.source)} -> ${esc(r.target)}">接受</button><button data-feedback="reject" data-target="${esc(r.source)} -> ${esc(r.target)}">拒绝</button><button data-feedback="pending" data-target="${esc(r.source)} -> ${esc(r.target)}">待验证</button></div></div>`).join("");
}
function renderDetail(){
  const n = byConcept.get(selected);
  const detail = document.querySelector("#detail");
  if(!n){ detail.innerHTML = '<p class="muted">图为空。</p>'; return; }
  const loops = DATA.open_loops.filter(x => x.concept.includes(n.concept));
  detail.innerHTML = `
    <h2>${esc(n.concept)}</h2>
    <div class="chips">${n.roles.map(r=>`<span class="chip">${esc(r)}</span>`).join("")}<span class="chip">${esc(n.status)}</span><span class="chip">度 ${n.degree}</span></div>
    ${n.note ? `<p>${esc(n.note)}</p>` : ""}
    <div class="actions"><button data-feedback="save" data-target="${esc(n.concept)}">保存为核心判断</button><button data-feedback="pending" data-target="${esc(n.concept)}">标记待验证</button></div>
    <h3>相关概念</h3>
    ${n.neighbors.slice(0,20).map(x=>`<button class="neighbor" data-concept="${esc(x.concept)}">${esc(x.concept)} <span class="muted">权重 ${x.weight.toFixed(3)} · 共现 ${x.cooccurrence} · ${esc(x.roles.join("/"))}</span></button>`).join("") || '<p class="muted">没有邻居。</p>'}
    <h3>原始证据</h3>
    ${n.evidence.slice(0,12).map(e=>`<div class="evidence"><div>${esc(e.text)}</div><div class="muted">证据 ${e.id}${e.source ? " · " + esc(e.source) : ""}</div></div>`).join("") || '<p class="muted">没有证据片段。</p>'}
    <h3>作者关系与候选</h3><div class="grid">${relationHtml(n.concept)}</div>
    <h3>未闭合结构</h3>
    ${loops.map(x=>`<div class="card"><b class="warn">${esc(x.reason)}</b><div>${esc(x.next_action)}</div></div>`).join("") || '<p class="muted">当前概念没有检测到未闭合结构。</p>'}
    <h3>全部未闭合结构</h3>
    ${DATA.open_loops.slice(0,30).map(x=>`<div class="card"><b>${esc(x.concept)}</b><div>${esc(x.reason)}；${esc(x.next_action)}</div></div>`).join("") || '<p class="muted">没有未闭合结构。</p>'}
  `;
  detail.querySelectorAll("[data-concept]").forEach(el => el.onclick = () => select(el.dataset.concept));
  detail.querySelectorAll("[data-feedback]").forEach(el => el.onclick = () => {
    pendingFeedback.push({target:el.dataset.target,decision:el.dataset.feedback,created_at:new Date().toISOString()});
    el.textContent = "已记录";
    el.disabled = true;
  });
}
function select(concept){ selected = concept; renderList(); renderDetail(); }
document.querySelector("#search").addEventListener("input", renderList);
document.querySelector("#walk").onclick = () => {
  if(!selected) return;
  let current = selected, previous = null; const path=[current];
  for(let i=0;i<12;i++){
    const node=byConcept.get(current); if(!node || !node.neighbors.length) break;
    const options=node.neighbors.filter(x=>x.concept!==previous);
    const pool=options.length?options:node.neighbors;
    const total=pool.reduce((s,x)=>s+Math.exp(x.weight),0); let r=Math.random()*total;
    let next=pool[0].concept;
    for(const x of pool){ r-=Math.exp(x.weight); if(r<=0){next=x.concept;break;} }
    previous=current; current=next; path.push(current);
  }
  alert(path.join(" → ")); select(current);
};
document.querySelector("#export").onclick = () => {
  const blob=new Blob([JSON.stringify({feedback:pendingFeedback},null,2)],{type:"application/json"});
  const a=document.createElement("a"); a.href=URL.createObjectURL(blob); a.download="leapgraph-feedback.json"; a.click(); URL.revokeObjectURL(a.href);
};
renderList(); renderDetail();
</script>
</body>
</html>
"""
