"""杯测检查窗口：标准库 HTTP 服务，按袋号回放异味记录并同步算批次 95% 区间。"""
from __future__ import annotations

import json
import random
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .records import CuppingLog, generate_test_set
from .stats import batch_stat

DEFAULT_BATCH_SIZE = 1000


def _serializable_cup(rec) -> dict:
    return rec.as_dict()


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
        if parsed.path == "/":
            return self._serve_index()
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
load();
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
