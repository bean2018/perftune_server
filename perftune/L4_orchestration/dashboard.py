"""驾驶舱：性能调优的实时可视化界面。

复刻 PerfPilot-Hub 的 FlightDeck 概念——驾驶舱式的控制台，
让人能看清流程进度、审批决策、测量数据与收益。

纯标准库实现，无前端依赖。
"""

from __future__ import annotations

import html
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from .pilot import OrchestrationResult, Pilot

_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>PerfPilot 驾驶舱</title>
<style>
  :root {
    --bg: #fafaf9;
    --surface: #ffffff;
    --border: rgba(0,0,0,0.1);
    --text: #1c1917;
    --muted: #78716c;
    --accent: #185fa5;
    --success: #0f6e56;
    --warning: #854f0b;
    --danger: #a32d2d;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #1c1917;
      --surface: #292524;
      --border: rgba(255,255,255,0.12);
      --text: #fafaf9;
      --muted: #a8a29e;
      --accent: #85b7eb;
      --success: #9fe1cb;
      --warning: #fac775;
      --danger: #f09595;
    }
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 24px;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC",
                 "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
    font-size: 14px; line-height: 1.6;
  }
  h1 { font-size: 20px; font-weight: 500; margin: 0 0 4px; }
  h2 { font-size: 15px; font-weight: 500; margin: 24px 0 12px; }
  .sub { color: var(--muted); margin-bottom: 20px; font-size: 13px; }
  .grid { display: grid; gap: 16px; }
  .card {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 12px; padding: 16px;
  }
  .stage {
    display: flex; align-items: flex-start; gap: 12px;
    padding: 12px 0; border-bottom: 1px solid var(--border);
  }
  .stage:last-child { border-bottom: none; }
  .badge {
    display: inline-flex; align-items: center; justify-content: center;
    width: 22px; height: 22px; border-radius: 50%;
    font-size: 12px; flex-shrink: 0; margin-top: 1px;
  }
  .ok { background: rgba(15,110,86,0.15); color: var(--success); }
  .fail { background: rgba(163,45,45,0.15); color: var(--danger); }
  .wait { background: rgba(133,79,11,0.15); color: var(--warning); }
  .stage-name { font-weight: 500; }
  .stage-sum { color: var(--muted); font-size: 13px; }
  .stage-time { color: var(--muted); font-size: 12px; margin-left: auto; white-space: nowrap; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 500; }
  pre {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 12px; padding: 16px; overflow-x: auto;
    font-size: 12px; line-height: 1.6; white-space: pre-wrap;
  }
  .stat { display: flex; gap: 24px; flex-wrap: wrap; }
  .stat-item .k { color: var(--muted); font-size: 12px; }
  .stat-item .v { font-size: 18px; font-weight: 500; }
  .auto { margin-left: auto; }
</style>
</head>
<body>
<h1>PerfPilot 驾驶舱</h1>
<p class="sub">服务器业务性能调优 Agent · 五层架构 · L0 隔离 → L1 执行 → L2 归因 → L3 寻优 → L4 编排</p>
<div id="app"><p class="sub">加载中…</p></div>
<script>
async function load() {
  try {
    const res = await fetch('/api/state');
    const data = await res.json();
    render(data);
  } catch (e) {
    document.getElementById('app').innerHTML = '<p class="sub">无法连接后端: ' + e + '</p>';
  }
}
function esc(s) {
  return String(s == null ? '' : s).replace(/[&<>"']/g, c =>
    ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}
function render(d) {
  const stages = (d.steps || []).map(s => `
    <div class="stage">
      <span class="badge ${s.ok ? 'ok' : 'fail'}">${s.ok ? '✓' : '✕'}</span>
      <div>
        <div class="stage-name">${esc(s.stage)} <span style="color:var(--muted);font-weight:400">· ${esc(s.copilot)}</span></div>
        <div class="stage-sum">${esc(s.summary)}</div>
        ${(s.errors||[]).map(e => '<div style="color:var(--danger);font-size:12px">'+esc(e)+'</div>').join('')}
        ${(s.warnings||[]).map(w => '<div style="color:var(--warning);font-size:12px">'+esc(w)+'</div>').join('')}
      </div>
      <span class="stage-time">${(s.elapsed_sec||0).toFixed(2)}s</span>
    </div>`).join('');

  const pending = (d.pending_approvals||[]).map(a => `
    <div class="stage">
      <span class="badge wait">!</span>
      <div>
        <div class="stage-name">${esc(a.action_type)} <span style="color:var(--warning)">${esc(a.risk_level)}</span></div>
        <div class="stage-sum">${esc(a.description)}</div>
      </div>
    </div>`).join('');

  document.getElementById('app').innerHTML = `
    <div class="card">
      <div class="stat">
        <div class="stat-item"><div class="k">会话</div><div class="v">${esc(d.session_id||'-')}</div></div>
        <div class="stat-item"><div class="k">状态</div><div class="v">${esc(d.status||'-')}</div></div>
        <div class="stat-item"><div class="k">阶段完成</div><div class="v">${(d.steps||[]).filter(s=>s.ok).length}/${(d.steps||[]).length}</div></div>
        <div class="stat-item"><div class="k">待审批</div><div class="v">${(d.pending_approvals||[]).length}</div></div>
      </div>
    </div>
    <h2>流程进度</h2>
    <div class="card">${stages || '<p class="sub">尚未执行任何阶段</p>'}</div>
    ${pending ? '<h2>待人工审批</h2><div class="card">'+pending+'</div>' : ''}
    ${d.report ? '<h2>调优报告</h2><pre>'+esc(d.report)+'</pre>' : ''}
    ${d.final_config && Object.keys(d.final_config).length ?
      '<h2>推荐配置</h2><div class="card"><table><thead><tr><th>参数</th><th>值</th></tr></thead><tbody>' +
      Object.entries(d.final_config).map(([k,v]) => '<tr><td>'+esc(k)+'</td><td>'+esc(v)+'</td></tr>').join('') +
      '</tbody></table></div>' : ''}
  `;
}
load();
setInterval(load, 3000);
</script>
</body>
</html>
"""


class DashboardState:
    """驾驶舱状态（内存 + 可选落盘）。"""

    def __init__(self):
        self.session_id: str = ""
        self.status: str = "idle"
        self.steps: list[dict[str, Any]] = []
        self.report: str = ""
        self.final_config: dict[str, Any] = {}
        self.pending_approvals: list[dict[str, Any]] = []
        self.updated_at: float = time.time()

    def update(self, result: OrchestrationResult) -> None:
        self.session_id = result.session_id
        self.status = "completed" if result.ok else "failed"
        self.steps = [s.to_dict() for s in result.steps]
        self.report = result.report
        self.final_config = result.final_config
        self.pending_approvals = [a.to_dict() for a in result.pending_approvals]
        self.updated_at = time.time()

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "status": self.status,
            "steps": self.steps,
            "report": self.report,
            "final_config": self.final_config,
            "pending_approvals": self.pending_approvals,
            "updated_at": self.updated_at,
        }


class _DashboardHandler(BaseHTTPRequestHandler):
    state: DashboardState = None  # type: ignore

    def log_message(self, format: str, *args) -> None:
        pass

    def _send(self, body: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            self._send(_DASHBOARD_HTML.encode("utf-8"), "text/html; charset=utf-8")
        elif self.path == "/api/state":
            body = json.dumps(self.state.to_dict(), ensure_ascii=False, default=str).encode("utf-8")
            self._send(body, "application/json; charset=utf-8")
        elif self.path == "/api/report":
            body = json.dumps({"report": self.state.report}, ensure_ascii=False).encode("utf-8")
            self._send(body, "application/json; charset=utf-8")
        else:
            self._send(b'{"error":"not found"}', "application/json", 404)


def run_dashboard(
    state: DashboardState | None = None,
    host: str = "127.0.0.1",
    port: int = 8849,
) -> HTTPServer:
    """启动驾驶舱服务。"""
    dashboard_state = state or DashboardState()
    handler = type("BoundDashboardHandler", (_DashboardHandler,), {"state": dashboard_state})
    server = HTTPServer((host, port), handler)
    print(f"驾驶舱已启动: http://{host}:{port}", flush=True)
    return server
