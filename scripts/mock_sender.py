"""本地模拟总控(server) 与 模拟外部品质电脑(send)，用于无硬件联调接口协议。

用法（开两个终端）:
    # 终端 1：启动模拟总控，监听 49401，收报文并校验
    python scripts/mock_sender.py server --port 49401 --once

    # 终端 2：把导出的 NDJSON 逐行发给模拟总控，发完再发 4 秒心跳
    python scripts/mock_sender.py send --file outputs/protocol_xxx.ndjson --port 49401 --idle-seconds 4

协议要点: UTF-8 NDJSON，一行一杯，\n 结尾；心跳 {"type":"heartbeat"}；空杯填 0/无/无。
"""
from __future__ import annotations

import argparse
import json
import socket
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

REQUIRED = ("ch", "cup", "diameter", "color", "defect")


def validate_line(obj: dict) -> str | None:
    """返回 None 表示合法，否则返回错误原因（模拟总控的非法报文隔离逻辑）。"""
    if not isinstance(obj, dict):
        return "not a JSON object"
    if obj.get("type") == "heartbeat":
        return None
    for k in REQUIRED:
        if k not in obj:
            return f"missing field {k}"
    ch, cup, diameter, color, defect = obj["ch"], obj["cup"], obj["diameter"], obj["color"], obj["defect"]
    if not isinstance(ch, int) or isinstance(ch, bool) or not 1 <= ch <= 4:
        return f"invalid ch={ch!r}"
    if not isinstance(cup, int) or isinstance(cup, bool) or not 1 <= cup <= 638:
        return f"invalid cup={cup!r}"
    if not isinstance(diameter, (int, float)) or isinstance(diameter, bool) or not 0.0 <= float(diameter) <= 200.0:
        return f"invalid diameter={diameter!r}"
    if not isinstance(color, str) or color not in ("橙", "非橙", "红", "黄", "绿", "无", "", "0"):
        return f"invalid color={color!r}"
    if not isinstance(defect, str) or defect.upper() not in ("A", "B", "C", "E", "无", "", "0"):
        return f"invalid defect={defect!r}"
    return None


def run_server(args) -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(4)
    print(f"[mock-master] listening on {args.host}:{args.port}  (Ctrl+C to stop)")
    log_f = open(args.log, "a", encoding="utf-8") if args.log else None
    try:
        while True:
            conn, addr = srv.accept()
            print(f"[mock-master] client connected: {addr[0]}:{addr[1]}")
            buf = b""
            n_ok = n_bad = n_hb = 0
            with conn:
                while True:
                    data = conn.recv(65536)
                    if not data:
                        break
                    buf += data
                    while b"\n" in buf:
                        raw, buf = buf.split(b"\n", 1)
                        line = raw.decode("utf-8", errors="replace").strip()
                        if not line:
                            continue
                        ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
                        try:
                            obj = json.loads(line)
                            err = validate_line(obj)
                        except Exception as exc:  # noqa: BLE001
                            obj, err = None, f"JSON error: {exc}"
                        if err:
                            n_bad += 1
                            msg = f"[{ts}] INVALID ({err}) <- {line}"
                        elif isinstance(obj, dict) and obj.get("type") == "heartbeat":
                            n_hb += 1
                            msg = f"[{ts}] heartbeat OK"
                        else:
                            n_ok += 1
                            msg = f"[{ts}] OK  <- {line}"
                        print(msg)
                        if log_f:
                            log_f.write(msg + "\n")
                            log_f.flush()
            print(f"[mock-master] client closed: ok={n_ok} heartbeat={n_hb} invalid={n_bad}")
            if args.once:
                break
    except KeyboardInterrupt:
        print("\n[mock-master] stopped")
    finally:
        srv.close()
        if log_f:
            log_f.close()


def _connect(host: str, port: int, retries: int = 3) -> socket.socket:
    last = None
    for i in range(retries):
        try:
            s = socket.create_connection((host, port), timeout=5)
            return s
        except OSError as exc:
            last = exc
            print(f"[mock-sender] connect failed ({i + 1}/{retries}): {exc}")
            time.sleep(1.0)
    raise SystemExit(f"[mock-sender] cannot connect to {host}:{port}: {last}")


def run_send(args) -> None:
    file = Path(args.file)
    lines = [ln.strip() for ln in file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        raise SystemExit(f"[mock-sender] 文件为空: {file}")
    sock = _connect(args.host, args.port)
    with sock:
        sent = 0
        if args.send_heartbeat:
            sock.sendall((json.dumps({"type": "heartbeat"}, separators=(",", ":")) + "\n").encode("utf-8"))
            print("[mock-sender] heartbeat -> sent")
        for ln in lines:
            # 确保是合法 JSON 且用紧凑格式 + \n 结尾
            obj = json.loads(ln)
            payload = json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n"
            sock.sendall(payload.encode("utf-8"))
            sent += 1
            print(f"[mock-sender] -> {payload.strip()}")
            if args.interval > 0:
                time.sleep(args.interval)
        # 空闲心跳
        if args.idle_seconds > 0:
            end = time.time() + args.idle_seconds
            while time.time() < end:
                time.sleep(min(args.heartbeat_interval, max(0.0, end - time.time())))
                sock.sendall(b'{"type":"heartbeat"}\n')
                print("[mock-sender] -> heartbeat")
    print(f"[mock-sender] done: sent {sent} result lines, idle_seconds={args.idle_seconds}")


def run_demo(args) -> None:
    """一键演示：本进程内同时启动模拟总控(线程) + 模拟发送端(主线程)。"""
    file = Path(args.file)
    lines = [ln.strip() for ln in file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        raise SystemExit(f"[demo] 文件为空: {file}")

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(1)
    print(f"[demo] 模拟总控 listening on {args.host}:{args.port}")
    stats = {"ok": 0, "heartbeat": 0, "invalid": 0}
    lock = threading.Lock()

    def say(msg: str) -> None:
        with lock:
            print(msg, flush=True)

    def serve() -> None:
        try:
            conn, addr = srv.accept()
        except OSError:
            return
        say(f"[demo] 模拟总控: client connected {addr[0]}:{addr[1]}")
        buf = b""
        with conn:
            while True:
                data = conn.recv(65536)
                if not data:
                    break
                buf += data
                while b"\n" in buf:
                    raw, buf = buf.split(b"\n", 1)
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
                    try:
                        obj = json.loads(line)
                        err = validate_line(obj)
                    except Exception as exc:  # noqa: BLE001
                        obj, err = None, f"JSON error: {exc}"
                    if err:
                        stats["invalid"] += 1
                        say(f"[{ts}] INVALID ({err}) <- {line}")
                    elif isinstance(obj, dict) and obj.get("type") == "heartbeat":
                        stats["heartbeat"] += 1
                        say(f"[{ts}] heartbeat OK")
                    else:
                        stats["ok"] += 1
                        say(f"[{ts}] OK  <- {line}")

    th = threading.Thread(target=serve, daemon=True)
    th.start()
    time.sleep(0.2)

    sock = _connect(args.host, args.port)
    with sock:
        sock.sendall(b'{"type":"heartbeat"}\n')
        say('[demo] sender -> {"type":"heartbeat"}')
        for ln in lines:
            obj = json.loads(ln)
            payload = json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n"
            sock.sendall(payload.encode("utf-8"))
            say(f"[demo] sender -> {payload.strip()}")
            if args.interval > 0:
                time.sleep(args.interval)
        end = time.time() + max(0.0, args.idle_seconds)
        while time.time() < end:
            time.sleep(min(args.heartbeat_interval, max(0.05, end - time.time())))
            sock.sendall(b'{"type":"heartbeat"}\n')
            say("[demo] sender -> heartbeat")
    th.join(timeout=3)
    srv.close()
    print(f"\n[demo] 完成: 合法结果 {stats['ok']} 条, 心跳 {stats['heartbeat']} 条, 非法 {stats['invalid']} 条")


def main() -> None:
    ap = argparse.ArgumentParser(description="CitrusGrade 协议本地模拟联调工具")
    sub = ap.add_subparsers(dest="mode", required=True)

    s = sub.add_parser("server", help="模拟分选总控 TCP 服务端")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=49401)
    s.add_argument("--log", default="", help="可选：把收到的报文写入日志文件")
    s.add_argument("--once", action="store_true", help="一个客户端断开后退出")
    s.set_defaults(func=run_server)

    c = sub.add_parser("send", help="模拟外部品质电脑 TCP 客户端发送 NDJSON")
    c.add_argument("--file", required=True, help="export_protocol.py 生成的 .ndjson")
    c.add_argument("--host", default="127.0.0.1")
    c.add_argument("--port", type=int, default=49401)
    c.add_argument("--interval", type=float, default=0.05, help="每行间隔秒数（模拟产线节拍）")
    c.add_argument("--send-heartbeat", action="store_true", help="发送前先发一个心跳")
    c.add_argument("--idle-seconds", type=float, default=0.0, help="发完后继续发心跳的秒数")
    c.add_argument("--heartbeat-interval", type=float, default=3.0)
    c.set_defaults(func=run_send)

    d = sub.add_parser("demo", help="一键演示：进程内同时起模拟总控与发送端")
    d.add_argument("--file", required=True, help="export_protocol.py 生成的 .ndjson")
    d.add_argument("--host", default="127.0.0.1")
    d.add_argument("--port", type=int, default=49401)
    d.add_argument("--interval", type=float, default=0.05, help="每行间隔秒数")
    d.add_argument("--idle-seconds", type=float, default=4.0, help="发完后继续发心跳的秒数")
    d.add_argument("--heartbeat-interval", type=float, default=2.0)
    d.set_defaults(func=run_demo)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
