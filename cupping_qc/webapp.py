"""杯测检查窗口：标准库 HTTP 服务，按袋号回放异味记录并同步算批次 95% 区间。

另含「封罐复检」入口：可疑杯按杯号追回原罐，登记新取样/独立复杯，放行台拍板
封存或放行，并持续报出低频异味率的区间估值。
"""
from __future__ import annotations

import json
import random
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .records import CuppingLog, generate_test_set
from .sealed import (
    SealedCanLedger,
    generate_sampling_records,
)
from .stats import batch_stat

DEFAULT_BATCH_SIZE = 1000
WEB_CANS = 2000  # 检查窗口内封罐复检演示台账规模（2000 罐 × 10 杯）


def _serializable_cup(rec) -> dict:
    return rec.as_dict()


# 进程级台账：检查窗口打开期间允许检验员逐杯登记复检并看放行台实时拍板。
LEDGER = SealedCanLedger(generate_sampling_records(n_cans=WEB_CANS))


def build_sealed_state() -> dict:
    """封罐复检面板快照：区间估值、实封库存、可疑杯列表。"""
    estimate = LEDGER.rate_estimate().as_dict()
    inventory = LEDGER.inventory()
    suspects = LEDGER.positive_records(limit=40)
    return {
        "rate": estimate,
        "inventory": inventory,
        "suspects": suspects,
        "cans": WEB_CANS,
        "required_negatives": LEDGER.required_negatives,
    }


def build_state(batch_size: int = DEFAULT_BATCH_SIZE, shuffle_seed: int | None = None) -> dict:
    log = CuppingLog(generate_test_set())
    if shuffle_seed is not None:
        log.shuffle_order(random.Random(shuffle_seed))
    batches = []
    for i, cups in enumerate(log.batches(batch_size)):
        defects = sum(1 for c in cups if c.is_defect)
        stat = batch_stat(f"B{i+1:03d}", len(cups), defects)
        d = stat.as_dict()
        d["bag_ids"] = [c.bag_id for c in cups]
        d["defect_bag_ids"] = [c.bag_id for c in cups if c.is_defect]
        batches.append(d)
    return {
        "cups": [_serializable_cup(c) for c in (log.get(b) for b in log.order())],
        "defects": [_serializable_cup(r) for r in log.defect_records()],
        "batches": batches,
        "batch_size": batch_size,
        "total": log.size,
    }


class CuppingHandler(BaseHTTPRequestHandler):
    server_version = "CuppingQC/1.0"

    def log_message(self, fmt, *args):  # 安静点
        pass

    def _send_json(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        if parsed.path == "/api/state":
            batch_size = int(qs.get("batch_size", [DEFAULT_BATCH_SIZE])[0])
            seed_raw = qs.get("shuffle_seed", [None])[0]
            seed = int(seed_raw) if seed_raw not in (None, "") else None
            return self._send_json(build_state(batch_size, seed))
        if parsed.path == "/api/sealed/state":
            return self._send_json(build_sealed_state())
        if parsed.path == "/api/sealed/trace":
            cup_raw = qs.get("cup_id", [""])[0]
            try:
                cup_id = int(cup_raw)
                return self._send_json(LEDGER.trace(cup_id))
            except (ValueError, KeyError):
                return self._send_json({"error": "杯号不存在"}, 404)
        if parsed.path == "/":
            return self._serve_index()
        self._send_json({"error": "not found"}, 404)

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/sealed/recup":
            length = int(self.headers.get("Content-Length", 0) or 0)
            raw = self.rfile.read(length) if length else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8") or "{}")
                cup_id = int(payload["cup_id"])
            except (ValueError, KeyError, TypeError):
                return self._send_json({"error": "需要 cup_id"}, 400)
            outcome = payload.get("outcome")
            done = bool(payload.get("done", outcome is not None))
            try:
                result = LEDGER.register_recup(cup_id, outcome, done=done)
            except KeyError:
                return self._send_json({"error": "杯号不存在"}, 404)
            except ValueError as exc:
                return self._send_json({"error": str(exc)}, 400)
            return self._send_json(result)
        self._send_json({"error": "not found"}, 404)

    def _serve_index(self):
        body = INDEX_HTML.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


INDEX_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>杯测检查窗口 · 按袋号回放异味记录</title>
<style>
  :root { --bd:#d8dee9; --bg:#f7f9fc; --accent:#2b6cb0; --bad:#c53030; --ok:#2f855a; }
  * { box-sizing:border-box; }
  body { margin:0; font:14px/1.5 -apple-system,"PingFang SC","Microsoft YaHei",sans-serif; background:var(--bg); color:#1a202c; }
  header { background:var(--accent); color:#fff; padding:14px 22px; }
  header h1 { margin:0; font-size:18px; }
  header p { margin:4px 0 0; opacity:.85; font-size:12px; }
  .wrap { display:grid; grid-template-columns:340px 1fr; gap:16px; padding:16px 22px; }
  .card { background:#fff; border:1px solid var(--bd); border-radius:10px; padding:14px 16px; }
  .card h2 { margin:0 0 10px; font-size:15px; }
  label { display:block; font-size:12px; color:#4a5568; margin:8px 0 3px; }
  input,button,select { width:100%; padding:7px 9px; border:1px solid var(--bd); border-radius:6px; font-size:13px; }
  button { background:var(--accent); color:#fff; border:none; cursor:pointer; margin-top:10px; }
  button.secondary { background:#718096; }
  table { width:100%; border-collapse:collapse; font-size:12.5px; }
  th,td { border-bottom:1px solid var(--bd); padding:6px 8px; text-align:left; }
  th { background:#edf2f7; position:sticky; top:0; }
  td.num,th.num { text-align:right; font-variant-numeric:tabular-nums; }
  .tag { display:inline-block; padding:1px 7px; border-radius:999px; font-size:11.5px; }
  .tag.bad { background:#fed7d7; color:var(--bad); }
  .tag.ok { background:#c6f6d5; color:var(--ok); }
  .replay { border:1px dashed var(--accent); border-radius:8px; padding:10px; margin-top:10px; font-size:13px; }
  .replay .bag { font-size:22px; font-weight:700; color:var(--accent); }
  .ci-bar { position:relative; height:14px; background:#edf2f7; border-radius:7px; min-width:120px; }
  .ci-seg { position:absolute; top:0; height:14px; background:#90cdf4; border-radius:7px; }
  .ci-dot { position:absolute; top:-2px; width:4px; height:18px; background:var(--bad); border-radius:2px; }
  .scroll { max-height:520px; overflow:auto; }
  .muted { color:#718096; font-size:12px; }
  .summary { display:flex; gap:18px; flex-wrap:wrap; margin-bottom:10px; }
  .summary div { background:#edf2f7; border-radius:8px; padding:8px 12px; font-size:12px; }
  .summary b { font-size:16px; display:block; }
</style>
</head>
<body>
<header>
  <h1>杯测检查窗口 · 异味记录按袋号回放</h1>
  <p>10000 杯盲样 · 7 个确认异味 · 原袋号不可变 · 批次异味比例 Wilson 95% 置信区间</p>
</header>
<div class="wrap">
  <div>
    <div class="card">
      <h2>按袋号回放</h2>
      <label>袋号（0–9999）</label>
      <input id="bagInput" type="number" min="0" max="9999" placeholder="输入原袋号，如 137">
      <button onclick="replayBag()">回放该杯记录</button>
      <div id="replayBox" class="replay muted">输入袋号后显示该杯的异味档案。</div>
      <label style="margin-top:14px">到场顺序打乱种子（留空=原始顺序）</label>
      <input id="seedInput" type="number" placeholder="例如 20261211">
      <label>每批杯数</label>
      <input id="batchInput" type="number" value="1000" min="10" max="10000" step="100">
      <button onclick="load()">重新加载 / 打乱重放</button>
      <button class="secondary" onclick="document.getElementById('seedInput').value='';load()">恢复原始顺序</button>
    </div>
    <div class="card" style="margin-top:14px">
      <h2>7 处确认异味（按袋号）</h2>
      <div class="scroll"><table id="defectTable"><thead>
        <tr><th class="num">袋号</th><th class="num">当前顺序位</th><th>异味</th></tr>
      </thead><tbody></tbody></table></div>
    </div>
  </div>
  <div class="card">
    <h2>批次异味比例与 95% 区间</h2>
    <div class="summary" id="summary"></div>
    <div class="scroll"><table id="batchTable"><thead>
      <tr><th>批次</th><th class="num">杯数</th><th class="num">异味数</th><th class="num">比例</th>
        <th>95% 区间（蓝条=区间，红线=点估计）</th><th class="num">下界</th><th class="num">上界</th><th>含异味袋号</th></tr>
    </thead><tbody></tbody></table></div>
  </div>
</div>
<div class="wrap" style="grid-template-columns:340px 1fr">
  <div class="card">
    <h2>封罐复检 · 追回原罐</h2>
    <label>可疑杯号（或直接上传杯号追回）</label>
    <input id="cupInput" type="number" min="0" placeholder="输入杯号，如 137">
    <button onclick="traceCup()">追回原罐</button>
    <div id="traceBox" class="replay muted">输入杯号后显示其原罐、全部复杯记录与拍板。</div>
    <label style="margin-top:14px">登记独立复杯结果（挂到该杯原罐）</label>
    <select id="outcomeSel">
      <option value="negative">阴性 neg</option>
      <option value="positive">阳性 pos</option>
      <option value="empty">空记录（未做成）</option>
    </select>
    <button onclick="registerRecup()">登记复杯</button>
    <p class="muted" style="margin:8px 0 0">安全红线：罐上只要夹着一条未做成的复检，哪怕连续 10 次阴性也不自动放行。</p>
  </div>
  <div class="card">
    <h2>放行台 · 低频异味率区间与实封库存</h2>
    <div class="summary" id="sealedSummary"></div>
    <div class="replay" id="rateBox" style="margin-bottom:10px"></div>
    <div class="scroll"><table id="suspectTable"><thead>
      <tr><th class="num">杯号</th><th class="num">原罐号</th><th class="num">顺序位</th><th>结果</th><th></th></tr>
    </thead><tbody></tbody></table></div>
  </div>
</div>
<script>
let STATE = null;
const pct = x => (x*100).toFixed(3) + '%';
async function load() {
  const bs = document.getElementById('batchInput').value || 1000;
  const seed = document.getElementById('seedInput').value;
  const url = '/api/state?batch_size=' + bs + (seed ? '&shuffle_seed=' + seed : '');
  STATE = await (await fetch(url)).json();
  renderDefects(); renderBatches();
}
function renderDefects() {
  const tb = document.querySelector('#defectTable tbody');
  tb.innerHTML = '';
  STATE.defects.forEach(d => {
    const tr = document.createElement('tr');
    tr.innerHTML = `<td class="num">${d.bag_id}</td><td class="num">${d.sequence}</td>
      <td><span class="tag bad">${d.taint}</span></td>`;
    tr.style.cursor = 'pointer';
    tr.onclick = () => { document.getElementById('bagInput').value = d.bag_id; replayBag(); };
    tb.appendChild(tr);
  });
}
function replayBag() {
  const id = parseInt(document.getElementById('bagInput').value, 10);
  const box = document.getElementById('replayBox');
  if (!Number.isInteger(id) || id < 0 || id >= STATE.total) {
    box.className = 'replay'; box.textContent = '袋号超出范围（0–' + (STATE.total-1) + '）。'; return;
  }
  const cup = STATE.cups.find(c => c.bag_id === id);
  if (cup.confirmed) {
    box.className = 'replay';
    box.innerHTML = `<div class="bag">袋号 ${cup.bag_id}</div>
      <div>当前到场顺序位：${cup.sequence}</div>
      <div>判定：<span class="tag bad">确认异味 · ${cup.taint}</span></div>
      <div class="muted">无论到场顺序如何打乱，该档案始终绑定原袋号。</div>`;
  } else {
    box.className = 'replay';
    box.innerHTML = `<div class="bag">袋号 ${cup.bag_id}</div>
      <div>当前到场顺序位：${cup.sequence}</div>
      <div>判定：<span class="tag ok">正常</span></div>`;
  }
}
function renderBatches() {
  const totalDef = STATE.defects.length;
  document.getElementById('summary').innerHTML =
    `<div>总杯数<b>${STATE.total}</b></div>
     <div>确认异味<b>${totalDef}</b></div>
     <div>整体发生率<b>${pct(totalDef/STATE.total)}</b></div>
     <div>批次数<b>${STATE.batches.length}</b></div>`;
  const tb = document.querySelector('#batchTable tbody');
  tb.innerHTML = '';
  STATE.batches.forEach(b => {
    const tr = document.createElement('tr');
    const left = b.ci_low*100, width = Math.max(0.4,(b.ci_high-b.ci_low)*100);
    tr.innerHTML = `<td>${b.batch_id}</td><td class="num">${b.n}</td>
      <td class="num">${b.defects}</td><td class="num">${pct(b.rate)}</td>
      <td><div class="ci-bar">
        <div class="ci-seg" style="left:${left*4}px;width:${Math.max(6,width*4)}px"></div>
        <div class="ci-dot" style="left:${b.rate*400}px"></div></div></td>
      <td class="num">${pct(b.ci_low)}</td><td class="num">${pct(b.ci_high)}</td>
      <td>${b.defect_bag_ids.join(', ') || '<span class="muted">—</span>'}</td>`;
    tb.appendChild(tr);
  });
}
async function loadSealed() {
  const s = await (await fetch('/api/sealed/state')).json();
  const r = s.rate, inv = s.inventory;
  document.getElementById('sealedSummary').innerHTML =
    `<div>有效取样<b>${r.n}</b></div>
     <div>阳性杯<b>${r.positives}</b></div>
     <div>空记录(已排除)<b>${r.excluded_empty}</b></div>
     <div>封存<b>${inv.sealed}</b></div>
     <div>放行<b>${inv.released}</b></div>
     <div>待定<b>${inv.held}</b></div>`;
  const left = r.ci_low*100, width = Math.max(0.4,(r.ci_high-r.ci_low)*100);
  document.getElementById('rateBox').innerHTML =
    `<b>低频异味率区间估值</b>
     <div style="font-size:20px;font-weight:700;color:var(--accent)">${pct(r.rate)}</div>
     <div class="muted">Wilson 95%：${pct(r.ci_low)} – ${pct(r.ci_high)}（宽 ${pct(r.width)}）</div>
     <div class="ci-bar" style="margin-top:6px">
       <div class="ci-seg" style="left:${left*4}px;width:${Math.max(6,width*4)}px"></div>
       <div class="ci-dot" style="left:${r.rate*400}px"></div></div>`;
  const tb = document.querySelector('#suspectTable tbody');
  tb.innerHTML = '';
  s.suspects.forEach(x => {
    const tr = document.createElement('tr');
    tr.innerHTML = `<td class="num">${x.cup_id}</td><td class="num">${x.can_id}</td>
      <td class="num">${x.sequence}</td><td><span class="tag bad">阳性</span></td>
      <td><button class="secondary" style="padding:2px 8px;margin:0" onclick="document.getElementById('cupInput').value=${x.cup_id};traceCup()">追踪</button></td>`;
    tb.appendChild(tr);
  });
}
async function traceCup() {
  const id = parseInt(document.getElementById('cupInput').value, 10);
  const box = document.getElementById('traceBox');
  if (!Number.isInteger(id) || id < 0) { box.className='replay'; box.textContent='请输入有效杯号。'; return; }
  const res = await fetch('/api/sealed/trace?cup_id=' + id);
  if (!res.ok) { box.className='replay'; box.textContent='杯号不存在。'; return; }
  const t = await res.json();
  const tag = t.decision === 'seal' ? 'bad' : (t.decision === 'release' ? 'ok' : '');
  const label = {seal:'封存', release:'放行', hold:'待定'}[t.decision] || t.decision;
  const rows = t.records.map(x => {
    const out = x.done ? (x.outcome === 'positive' ? '阳性' : '阴性') : '空记录(未做)';
    return `<tr><td class="num">${x.cup_id}</td><td class="num">${x.sequence}</td><td>${out}</td></tr>`;
  }).join('');
  box.className='replay';
  box.innerHTML = `<div class="bag">杯号 ${t.cup_id} → 原罐 ${t.can_id}</div>
    <div>拍板：<span class="tag ${tag}">${label}</span></div>
    <table style="margin-top:6px"><thead><tr><th class="num">杯号</th><th class="num">顺序位</th><th>结果</th></tr></thead><tbody>${rows}</tbody></table>`;
}
async function registerRecup() {
  let id = parseInt(document.getElementById('cupInput').value, 10);
  if (!Number.isInteger(id) || id < 0) { alert('请先输入可疑杯号'); return; }
  const sel = document.getElementById('outcomeSel').value;
  const body = {cup_id:id};
  if (sel === 'empty') { body.done = false; body.outcome = null; }
  else { body.done = true; body.outcome = sel; }
  const res = await fetch('/api/sealed/recup', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
  if (!res.ok) { alert('登记失败：杯号不存在或结果非法'); return; }
  await loadSealed();
  await traceCup();
}
</script>
</body>
</html>
"""


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    httpd = ThreadingHTTPServer((host, port), CuppingHandler)
    print(f"杯测检查窗口运行在 http://{host}:{port}")
    httpd.serve_forever()


if __name__ == "__main__":
    serve()
