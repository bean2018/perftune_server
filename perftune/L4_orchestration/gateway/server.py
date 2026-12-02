"""MCP 服务器：把网关暴露为标准 MCP 服务。

支持两种传输：
- stdio：给 Claude Code / Cursor / 其它 MCP 客户端用
- HTTP（SSE）：给 Web 客户端和远程调用用

用法：
    python -m perftune.L4_orchestration.gateway.server --stdio
    python -m perftune.L4_orchestration.gateway.server --http --port 8848
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from ...common.types import TargetType
from ...L3_optimizer.space.knob_space import KnobSpace
from .mcp_gateway import PerfPilotGateway


def build_gateway(knob_space_path: str | None = None) -> PerfPilotGateway:
    """构建网关，可选加载旋钮空间。"""
    knob_space = None
    if knob_space_path and Path(knob_space_path).exists():
        knob_space = KnobSpace.load(knob_space_path)
    return PerfPilotGateway(knob_space=knob_space)


def run_stdio(gateway: PerfPilotGateway) -> None:
    """以 stdio 方式运行 MCP 服务器。"""
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError as exc:
            response = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"JSON 解析失败: {exc}"},
            }
            sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            sys.stdout.flush()
            continue

        response = gateway.handle_mcp_request(request)
        sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
        sys.stdout.flush()


class _Handler(BaseHTTPRequestHandler):
    gateway: PerfPilotGateway = None  # type: ignore

    def log_message(self, format: str, *args) -> None:
        # 避免污染 stderr（MCP stdio 模式用 stderr 传日志）
        pass

    def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        if self.path in ("/", "/health"):
            self._send_json({"status": "ok", "service": "perftune-mcp"})
        elif self.path == "/tools":
            self._send_json({"tools": self.gateway.registry.mcp_tool_definitions()})
        elif self.path.startswith("/sessions"):
            self._send_json({"sessions": self.gateway._tool_list_sessions().get("sessions", [])})
        else:
            self._send_json({"error": f"未知路径: {self.path}"}, status=404)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            request = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            self._send_json({"error": f"JSON 解析失败: {exc}"}, status=400)
            return

        # 支持直接调用工具：{"tool": "name", "arguments": {...}}
        if "tool" in request and "method" not in request:
            result = self.gateway.call_tool(request["tool"], request.get("arguments", {}))
            self._send_json(result)
            return

        response = self.gateway.handle_mcp_request(request)
        self._send_json(response)


def run_http(gateway: PerfPilotGateway, host: str = "127.0.0.1", port: int = 8848) -> None:
    """以 HTTP 方式运行 MCP 服务器。"""
    handler = type("BoundHandler", (_Handler,), {"gateway": gateway})
    server = HTTPServer((host, port), handler)
    print(f"PerfPilot MCP 网关已启动: http://{host}:{port}", file=sys.stderr)
    print(f"  工具列表: http://{host}:{port}/tools", file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="PerfPilot MCP 网关")
    parser.add_argument("--stdio", action="store_true", help="以 stdio 模式运行（给 MCP 客户端）")
    parser.add_argument("--http", action="store_true", help="以 HTTP 模式运行")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8848)
    parser.add_argument("--knob-space", help="旋钮空间 JSON 文件路径")
    args = parser.parse_args()

    gateway = build_gateway(args.knob_space)

    if args.http:
        run_http(gateway, args.host, args.port)
    else:
        run_stdio(gateway)


if __name__ == "__main__":
    main()
