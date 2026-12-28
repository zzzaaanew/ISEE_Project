"""Phase 5: Standalone 1,992-GPU Interactive Side-by-Side HTML Replay Player Builder.

Upgrades the 2026-10-17 100-GPU player to full 249-node (1,992-GPU) cluster scale:
- Top bar: Play / Step / Speed controls + Top-4 real XID Surge Wave instant jump buttons.
- Side-by-side comparison of Reactive-FIFO vs Tiresias-Default vs Temp Top-K vs Joint Policy (Proposed).
- 249-node compact cluster heatmap + Top-16 hotspot 8-GPU node zoom-in view.
- Click any GPU cell to inspect live `fused_risk`, `b1_risk`, `b2_risk`, `risk_rank`,
  3-Zone classification (Zone 1 PM / Zone 2 Warning / Zone 3 Clean), and running Job ID.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Blox + RiskLab · 1,992-GPU Full-Scale Replay Player</title>
<style>
  * { box-sizing: border-box; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, 'Malgun Gothic', 'Segoe UI', sans-serif;
    margin: 0; padding: 16px; background: #0f172a; color: #f8fafc;
  }
  .card { background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 14px 18px; margin-bottom: 12px; }
  .btn {
    border: 1px solid #475569; background: #0f172a; color: #f8fafc;
    padding: 6px 12px; border-radius: 7px; font-size: 12px; font-weight: 700; cursor: pointer;
  }
  .btn.active { background: #059669; border-color: #10b981; }
  .btn.wave { background: rgba(245,158,11,0.16); border-color: rgba(245,158,11,0.55); color: #fbbf24; }
  select { background: #0f172a; color: #f8fafc; border: 1px solid #475569; padding: 6px 9px; border-radius: 7px; font-size: 12px; font-weight: 700; }
  .compare { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  @media (max-width: 1150px) { .compare { grid-template-columns: 1fr; } }
  .kpi-row { display: grid; grid-template-columns: repeat(5, 1fr); gap: 6px; margin-bottom: 10px; }
  .kpi { background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 6px 8px; text-align: center; }
  .kpi .lbl { font-size: 10.5px; color: #94a3b8; }
  .kpi .val { font-size: 14px; font-weight: 800; margin-top: 2px; }
  .heatmap { display: grid; grid-template-columns: repeat(30, minmax(0, 1fr)); gap: 2px; margin-bottom: 10px; }
  .hcell { height: 12px; border-radius: 2px; background: #334155; cursor: pointer; }
  .hot-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(210px, 1fr)); gap: 7px; }
  .nbox { background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 6px 7px; }
  .ntitle { font-size: 11px; font-weight: 700; color: #cbd5e1; display: flex; justify-content: space-between; }
  .grow { display: grid; grid-template-columns: repeat(8, minmax(0, 1fr)); gap: 2px; margin-top: 4px; }
  .gcell {
    height: 30px; border-radius: 3px; font-size: 9px; font-weight: 700;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    cursor: pointer; border: 1.5px solid transparent; overflow: hidden;
  }
  .st-0 { background: rgba(148,163,184,0.22); color: #94a3b8; }
  .st-1 { background: #0d9488; color: #fff; }
  .st-2 { background: #d97706; color: #fff; }
  .st-3 { background: #2563eb; color: #fff; }
  .st-4 { background: #dc2626; color: #fff; }
  .st-5 { background: #7c3aed; color: #fff; }
  .z1 { border-color: #ef4444; }
  .z2 { border-color: #f59e0b; border-style: dashed; }
  .evlog {
    height: 115px; overflow-y: auto; font-family: Consolas, monospace; font-size: 11.5px;
    background: #090d16; color: #cbd5e1; border-radius: 7px; padding: 7px 9px; margin-top: 8px; border: 1px solid #334155;
  }
  .ev-hit { color: #f87171; font-weight: 800; }
  .ev-pm { color: #34d399; font-weight: 700; }
  .ev-idle { color: #38bdf8; }
</style>
</head>
<body>
<div style="max-width:1580px;margin:0 auto;">
  <div class="card">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
      <div>
        <h1 style="font-size:19px;margin:0;">Blox + RiskLab · 1,992-GPU (249 Nodes) 5-Step Integrated Replay Player</h1>
        <div style="font-size:12px;color:#94a3b8;margin-top:3px;">
          상단 249-노드 클러스터 히트맵 + 하단 Top-16 핫스팟 8-GPU 노드 줌인 (Passive Avoidance, Top-100 3-Zone 운영)
        </div>
      </div>
      <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
        <button id="btn-play" class="btn active">Play</button>
        <button id="btn-prev" class="btn">-1 Step</button>
        <button id="btn-next" class="btn">+1 Step</button>
        <select id="sel-speed">
          <option value="900">1x</option>
          <option value="450" selected>2x</option>
          <option value="180">5x</option>
        </select>
      </div>
    </div>
    <div id="wave-bar" style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin-top:10px;padding-top:10px;border-top:1px solid #334155;"></div>
    <div style="display:flex;align-items:center;gap:10px;margin-top:10px;">
      <div id="ep-badge" style="font-family:monospace;font-size:12.5px;font-weight:800;padding:4px 10px;background:#0f172a;border:1px solid #475569;border-radius:6px;min-width:250px;text-align:center;"></div>
      <input id="scrubber" type="range" min="0" max="0" value="0" style="flex:1;accent-color:#10b981;cursor:pointer;">
    </div>
    <div id="inspector" style="margin-top:9px;padding:7px 11px;border-radius:7px;background:rgba(37,99,235,0.13);border:1px solid rgba(59,130,246,0.35);font-size:12px;">
      GPU 셀을 클릭하면 실시간 <b>fused_risk / b1_risk / b2_risk / risk_rank / Zone(1·2·3) / Job ID</b>가 표시됩니다.
    </div>
  </div>

  <div class="compare">
    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
        <b>Left Policy (Baseline)</b>
        <select id="sel-left"></select>
      </div>
      <div id="kpi-left" class="kpi-row"></div>
      <div style="font-size:11px;color:#94a3b8;margin-bottom:3px;">249-Node Cluster Overview (Red=Fault, Blue=PM, Teal=Busy, Gray=Idle)</div>
      <div id="hm-left" class="heatmap"></div>
      <div id="hot-left" class="hot-grid"></div>
      <div id="log-left" class="evlog"></div>
    </div>

    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
        <b>Right Policy (Proposed / Comparison)</b>
        <select id="sel-right"></select>
      </div>
      <div id="kpi-right" class="kpi-row"></div>
      <div style="font-size:11px;color:#94a3b8;margin-bottom:3px;">249-Node Cluster Overview (Red=Fault, Blue=PM, Teal=Busy, Gray=Idle)</div>
      <div id="hm-right" class="heatmap"></div>
      <div id="hot-right" class="hot-grid"></div>
      <div id="log-right" class="evlog"></div>
    </div>
  </div>

  <div class="card" style="font-size:11.5px;display:flex;gap:14px;flex-wrap:wrap;">
    <span><b style="color:#94a3b8;">■</b> Idle</span>
    <span><b style="color:#0d9488;">■</b> Running</span>
    <span><b style="color:#d97706;">■</b> Draining</span>
    <span><b style="color:#2563eb;">■</b> PM / Cordoned (Zone 1)</span>
    <span><b style="color:#dc2626;">■</b> Hard XID Fault</span>
    <span><b style="color:#7c3aed;">■</b> Soft XID 43 Reset</span>
    <span>| <b>Red Solid Border:</b> Zone 1 (Rank &le; K_eff)</span>
    <span>| <b>Amber Dashed Border:</b> Zone 2 (K_eff &lt; Rank &le; 100)</span>
  </div>
</div>

<script>
const BUNDLE = __BUNDLE_JSON__;
const STATE_NAMES = ["AVAILABLE", "RUNNING", "DRAINING", "MAINTENANCE", "FAILED_HARD", "SOFT_RESET"];
const PLAYER_POLICY_ORDER = ["Reactive-FIFO", "Tiresias-Default", "Temp Top-K", "Joint Policy"];
const runIds = Object.keys(BUNDLE.runs)
  .filter(rid => !rid.includes("Oracle") && PLAYER_POLICY_ORDER.includes(BUNDLE.runs[rid].policy_name))
  .sort((a, b) => PLAYER_POLICY_ORDER.indexOf(BUNDLE.runs[a].policy_name) - PLAYER_POLICY_ORDER.indexOf(BUNDLE.runs[b].policy_name));
const selL = document.getElementById("sel-left");
const selR = document.getElementById("sel-right");
runIds.forEach((rid, i) => {
  const pName = BUNDLE.runs[rid].policy_name;
  const tag = pName === "Joint Policy" ? " (Proposed)" : "";
  const lbl = `${i + 1}. ${pName}${tag}`;
  const isDefaultLeft = pName === "Tiresias-Default" || (i === 0 && !runIds.some(r => BUNDLE.runs[r].policy_name === "Tiresias-Default"));
  const isDefaultRight = pName === "Joint Policy" || i === runIds.length - 1;
  selL.add(new Option(lbl, rid, isDefaultLeft, isDefaultLeft));
  selR.add(new Option(lbl, rid, isDefaultRight, isDefaultRight));
});
if (runIds.length > 1 && selL.value === selR.value) selR.selectedIndex = runIds.length - 1;

const baseFrames = BUNDLE.runs[runIds[0]].frames || [];
const scrubber = document.getElementById("scrubber");
scrubber.max = Math.max(0, baseFrames.length - 1);
let idx = 0;
let timer = null;

// Wave jump buttons
const waveBar = document.getElementById("wave-bar");
waveBar.innerHTML = '<span style="font-size:12px;font-weight:800;color:#fbbf24;">XID Surge Waves:</span>';
(BUNDLE.surge_windows || []).forEach(w => {
  const b = document.createElement("button");
  b.className = "btn wave";
  b.textContent = `Wave ${w.wave_id}: Ep ${w.start_ep}-${w.end_ep} (${w.xid_count} XIDs)`;
  b.onclick = () => {
    const pos = baseFrames.findIndex(f => f.ep >= w.start_ep);
    if (pos >= 0) { idx = pos; render(); }
  };
  waveBar.appendChild(b);
});

function nodeColor(n) {
  // n = [run, drain, pm, fail, reset, risk_x1000]
  if (n[3] > 0) return "#dc2626";
  if (n[4] > 0) return "#7c3aed";
  if (n[2] > 0) return "#2563eb";
  if (n[1] > 0) return "#d97706";
  if (n[0] >= 6) return "#0d9488";
  if (n[0] > 0) return "#115e59";
  if (n[5] > 50) return "#78350f";
  return "#334155";
}

function renderSide(rid, kpiId, hmId, hotId, logId) {
  const run = BUNDLE.runs[rid];
  const f = run.frames[Math.min(idx, run.frames.length - 1)];
  const s = run.summary;
  document.getElementById(kpiId).innerHTML = `
    <div class="kpi"><div class="lbl">Lost GPU-h (Cum)</div><div class="val" style="color:#f87171;">${f.lost_h.toFixed(2)}h</div></div>
    <div class="kpi"><div class="lbl">Active XID Hits</div><div class="val">${f.hits}</div></div>
    <div class="kpi"><div class="lbl">Total Avoided</div><div class="val" style="color:#34d399;">${s.avoided_xid_on_idle_total}</div></div>
    <div class="kpi"><div class="lbl">K_eff / Queue</div><div class="val">${f.k_eff} / ${f.q}</div></div>
    <div class="kpi"><div class="lbl">Mean JCT</div><div class="val">${(s.mean_jct_s/60).toFixed(1)}m</div></div>
  `;

  const hm = document.getElementById(hmId);
  hm.innerHTML = f.nodes.map((n, ni) =>
    `<div class="hcell" style="background:${nodeColor(n)}" title="Node ${ni}: run=${n[0]} pm=${n[2]} fail=${n[3]} reset=${n[4]} risk=${(n[5]/1000).toFixed(3)}"></div>`
  ).join("");

  const hot = document.getElementById(hotId);
  hot.innerHTML = f.hotspots.map(hn => {
    const cells = hn.slots.map(g => {
      const zCls = g[7] === 1 ? "z1" : (g[7] === 2 ? "z2" : "");
      return `<div class="gcell st-${g[1]} ${zCls}" data-info='${JSON.stringify({pol: run.policy_name, node: hn.node, g})}' onclick="inspectGpu(this)">${g[2] || (g[6] ? "R"+g[6] : "-")}</div>`;
    }).join("");
    return `<div class="nbox"><div class="ntitle"><span>Node ${hn.node}</span><span>Hotspot</span></div><div class="grow">${cells}</div></div>`;
  }).join("");

  const log = document.getElementById(logId);
  log.innerHTML = (f.evs || []).length
    ? f.evs.map(e => {
        const cls = e[1] === "xid_hit_job" ? "ev-hit" : (e[1] === "xid_avoided_pm" ? "ev-pm" : "ev-idle");
        return `<div class="${cls}">[t=${e[0]}s] ${e[1]}: ${e[2]}</div>`;
      }).join("")
    : '<div style="color:#64748b;">(No XID fault events in this 5-min epoch)</div>';
}

window.inspectGpu = function(el) {
  const info = JSON.parse(el.getAttribute("data-info"));
  const g = info.g; // [gi, st, jid, fused, b1, b2, rank, zone]
  document.getElementById("inspector").innerHTML =
    `<b>[${info.pol}]</b> Node ${info.node} / GPU #${g[0]} | State: <b>${STATE_NAMES[g[1]]}</b> | Job: <b>${g[2] || "Idle"}</b> | ` +
    `Zone: <b>Zone ${g[7]}</b> (Rank: <b>${g[6] || "Clean(>100)"}</b>) | ` +
    `fused=<b>${g[3]}</b>, b1=<b>${g[4]}</b>, b2=<b>${g[5]}</b>`;
};

function render() {
  if (!baseFrames.length) return;
  scrubber.value = idx;
  const f = baseFrames[idx];
  document.getElementById("ep-badge").textContent = `Epoch ${f.ep} | t=${(f.t_s/3600).toFixed(1)}h (${idx+1}/${baseFrames.length})`;
  renderSide(selL.value, "kpi-left", "hm-left", "hot-left", "log-left");
  renderSide(selR.value, "kpi-right", "hm-right", "hot-right", "log-right");
}

function togglePlay() {
  const btn = document.getElementById("btn-play");
  if (timer) {
    clearInterval(timer); timer = null; btn.textContent = "Play"; btn.classList.remove("active");
  } else {
    const ms = Number(document.getElementById("sel-speed").value);
    btn.textContent = "Pause"; btn.classList.add("active");
    timer = setInterval(() => {
      idx = (idx + 1) % baseFrames.length;
      render();
    }, ms);
  }
}

document.getElementById("btn-play").onclick = togglePlay;
document.getElementById("btn-prev").onclick = () => { idx = Math.max(0, idx - 1); render(); };
document.getElementById("btn-next").onclick = () => { idx = Math.min(baseFrames.length - 1, idx + 1); render(); };
scrubber.oninput = () => { idx = Number(scrubber.value); render(); };
selL.onchange = render;
selR.onchange = render;
document.getElementById("sel-speed").onchange = () => { if (timer) { togglePlay(); togglePlay(); } };

render();
</script>
</body>
</html>
"""


def build_html_player(bundle_path: Path, out_html: Path) -> None:
    if not bundle_path.exists():
        print(f"[Player] Bundle not found: {bundle_path}", flush=True)
        return
    raw_json = bundle_path.read_text(encoding="utf-8")
    # Ensure valid JSON before embedding
    json.loads(raw_json)
    html = HTML_TEMPLATE.replace("__BUNDLE_JSON__", raw_json)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")
    print(f"[Player] Built interactive HTML replay player -> {out_html}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 1,992-GPU Blox Interactive HTML Replay Player")
    parser.add_argument("--bundle", type=Path, default=_PROJECT_ROOT / "outputs" / "simulator" / "replay_bundle.json")
    parser.add_argument("--out", type=Path, default=_PROJECT_ROOT / "outputs" / "simulator" / "blox_replay_player.html")
    args = parser.parse_args()
    build_html_player(args.bundle, args.out)


if __name__ == "__main__":
    main()
