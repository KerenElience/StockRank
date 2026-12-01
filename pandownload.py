"""
定时任务：检查本地日线数据库，连接百度网盘，下载缺失的日线 CSV。

流程：
1. 从 .env 读取 BDUSS / STOKEN / SHARED_LINK（可选 PTOKEN / BAIDUID / PANPSC）
2. 确保本地 BaiduPCS-Rust 服务运行（tools/BaiduPCS-Rust/baidu-netdisk-rust.exe）
3. 用 Cookie 登录
4. 解析分享链接，定位「股票日K_按日期_备用」目录
5. 对比 data/ohlcv_origin.duckdb 中 stock_daily 的最后交易日
6. 通过分享直下把缺失日期的 CSV 下载到 data/new

用法：
    e:/code/venv/Scripts/python.exe -X utf8 pandownload.py
    e:/code/venv/Scripts/python.exe -X utf8 pandownload.py --dry-run
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import duckdb
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
TOOLS_DIR = ROOT / "tools" / "BaiduPCS-Rust"
SERVER_EXE = TOOLS_DIR / "baidu-netdisk-rust.exe"
SERVER_LOG = TOOLS_DIR / "server.log"
DEFAULT_SERVER_URL = "http://127.0.0.1:18888"
DEFAULT_OUT_DIR = ROOT / "data" / "new"

# 网盘分享根目录下的备用数据目录名；留空则按关键词自动探测
DEFAULT_DIR_NAME = "股票日K_按日期_备用"
COOKIE_KEYS = ("BDUSS", "STOKEN", "PTOKEN", "BAIDUID", "PANPSC")
TERMINAL_STATUS = {"completed", "transfer_failed", "download_failed", "cancelled"}

logger = logging.getLogger("pandownload")


def load_config() -> dict[str, Any]:
    conf_path = ROOT / "conf.json"
    conf = json.loads(conf_path.read_text(encoding="utf-8"))
    return conf[0]["database"]


def origin_db_path() -> Path:
    return ROOT / load_config()["olhcv_origin"]


def load_env() -> dict[str, str]:
    load_dotenv(ROOT / ".env", override=True)
    return {key: os.getenv(key, "").strip().strip('"').strip("'") for key in COOKIE_KEYS + ("SHARED_LINK",)}


class ApiError(RuntimeError):
    pass


class ApiClient:
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        timeout: float = 60,
    ) -> dict[str, Any]:
        url = f"{self.base_url}/api/v1{path}"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            if exc.code >= 500:
                raise ApiError(f"{method} {path} -> HTTP {exc.code}: {body[:300]}") from exc
            return {"code": exc.code, "message": body, "data": None}
        except urllib.error.URLError as exc:
            raise ApiError(f"无法连接 BaiduPCS-Rust 服务 {self.base_url}: {exc}") from exc
        try:
            return json.loads(body)
        except json.JSONDecodeError as exc:
            raise ApiError(f"{method} {path} 返回非 JSON: {body[:200]}") from exc

    def get(self, path: str, timeout: float = 60) -> dict[str, Any]:
        return self.request("GET", path, timeout=timeout)

    def post(self, path: str, payload: dict[str, Any] | None = None, timeout: float = 60) -> dict[str, Any]:
        return self.request("POST", path, payload, timeout=timeout)

    def delete(self, path: str, timeout: float = 60) -> dict[str, Any]:
        return self.request("DELETE", path, timeout=timeout)


def service_alive(base_url: str, timeout: float = 3) -> bool:
    """服务只要在监听就算存活；未登录时返回 401。"""
    try:
        with urllib.request.urlopen(f"{base_url}/api/v1/auth/user", timeout=timeout):
            return True
    except urllib.error.HTTPError:
        return True
    except Exception:
        return False


def ensure_service(base_url: str, allow_start: bool, wait_seconds: float = 60) -> None:
    if service_alive(base_url):
        logger.info("BaiduPCS-Rust 服务已在运行: %s", base_url)
        return
    if not allow_start:
        raise RuntimeError(f"BaiduPCS-Rust 服务未运行且禁止自动启动: {base_url}")
    if not SERVER_EXE.exists():
        raise RuntimeError(f"找不到 BaiduPCS-Rust 可执行文件: {SERVER_EXE}")

    logger.info("启动 BaiduPCS-Rust 服务: %s", SERVER_EXE)
    log_handle = open(SERVER_LOG, "ab")
    flags = 0
    if os.name == "nt":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
    subprocess.Popen(
        [str(SERVER_EXE)],
        cwd=str(TOOLS_DIR),
        stdin=subprocess.DEVNULL,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        creationflags=flags,
    )

    deadline = time.time() + wait_seconds
    while time.time() < deadline:
        if service_alive(base_url):
            logger.info("BaiduPCS-Rust 服务已就绪")
            return
        time.sleep(0.5)
    raise RuntimeError(f"等待 BaiduPCS-Rust 服务启动超时（日志: {SERVER_LOG}）")


def build_cookie_string(env: dict[str, str]) -> str:
    cookies = [f"{key}={env[key]}" for key in COOKIE_KEYS if env.get(key)]
    if not any(c.startswith("BDUSS=") for c in cookies):
        raise RuntimeError(".env 缺少 BDUSS")
    return "; ".join(cookies)


def login(api: ApiClient, env: dict[str, str]) -> dict[str, Any]:
    cookie = build_cookie_string(env)
    resp = api.post("/auth/cookie/login", {"cookies": cookie}, timeout=90)
    if resp.get("code") != 0 or not resp.get("data"):
        raise RuntimeError(f"Cookie 登录失败: {resp.get('message')}")
    user = resp["data"]
    logger.info("登录成功: uid=%s nickname=%s", user.get("uid"), user.get("nickname"))
    return user


def parse_share_link(link: str) -> tuple[str, str | None]:
    link = link.strip()
    if not link:
        raise RuntimeError(".env 缺少 SHARED_LINK")
    short = re.search(r"/s/([0-9A-Za-z_-]+)", link)
    if not short:
        raise RuntimeError(f"无法解析分享链接: {link}")
    pwd = re.search(r"[?&]pwd=([0-9A-Za-z]{4})", link)
    share_url = f"https://pan.baidu.com/s/{short.group(1)}"
    return share_url, pwd.group(1) if pwd else None


def preview_share(api: ApiClient, share_url: str, password: str | None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload: dict[str, Any] = {"share_url": share_url}
    if password:
        payload["password"] = password
    resp = api.post("/transfers/preview", payload, timeout=60)
    if resp.get("code") != 0:
        raise RuntimeError(f"解析分享链接失败: {resp.get('message')}")
    data = resp.get("data") or {}
    return data.get("share_info") or {}, data.get("files") or []


def list_share_dir(
    api: ApiClient,
    share_info: dict[str, Any],
    dir_path: str,
    page_size: int = 1000,
) -> list[dict[str, Any]]:
    files: list[dict[str, Any]] = []
    page = 1
    while True:
        payload = dict(share_info)
        payload.update({"dir": dir_path, "page": page, "num": page_size})
        resp = api.post("/transfers/preview/dir", payload, timeout=60)
        if resp.get("code") != 0:
            raise RuntimeError(f"列出分享目录失败 {dir_path}: {resp.get('message')}")
        batch = (resp.get("data") or {}).get("files") or []
        files.extend(batch)
        if len(batch) < page_size:
            break
        page += 1
    return files


def resolve_stock_dir(root_files: list[dict[str, Any]], dir_name: str | None) -> dict[str, Any]:
    dirs = [item for item in root_files if item.get("is_dir")]
    if dir_name:
        matched = [item for item in dirs if item.get("name") == dir_name]
        if len(matched) == 1:
            return matched[0]
        raise RuntimeError(f"分享根目录中找不到或存在重名目录: {dir_name}（现有: {[d.get('name') for d in dirs]}）")

    candidates = [
        item
        for item in dirs
        if "股票" in (item.get("name") or "")
        and ("日期" in (item.get("name") or "") or "日K" in (item.get("name") or ""))
    ]
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise RuntimeError(f"分享根目录中找不到股票日K目录（现有: {[d.get('name') for d in dirs]}）")
    raise RuntimeError(f"分享根目录中有多个候选目录，请用 --dir-name 指定: {[d.get('name') for d in candidates]}")


def db_last_date(db_path: Path) -> str | None:
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        value = con.execute("SELECT MAX(date) FROM stock_daily").fetchone()[0]
    finally:
        con.close()
    if value is None:
        return None
    digits = re.sub(r"\D", "", str(value))
    return digits[:8] if len(digits) >= 8 else None


def date_of(name: str) -> str | None:
    match = re.fullmatch(r"(\d{8})\.csv", name)
    return match.group(1) if match else None


def existing_file(out_dir: Path, name: str) -> Path | None:
    """优先查 out_dir 根目录，再查一级子目录（工具会在 out_dir 下按分享目录名建子目录）。"""
    target = out_dir / name
    if target.exists():
        return target
    for sub in out_dir.iterdir():
        if sub.is_dir():
            candidate = sub / name
            if candidate.exists():
                return candidate
    return None


def flatten_existing(out_dir: Path, files: list[dict[str, Any]]) -> list[str]:
    """把子目录中的 CSV 移到 out_dir 根目录，并清理空目录。"""
    expected = {
        item["name"]: item.get("size")
        for item in files
        if not item.get("is_dir") and date_of(item.get("name") or "")
    }
    moved: list[str] = []
    for sub in sorted(p for p in out_dir.iterdir() if p.is_dir()):
        for name, size in expected.items():
            src = sub / name
            if not src.exists():
                continue
            dst = out_dir / name
            if dst.exists():
                continue
            if size and src.stat().st_size != size:
                logger.warning("子目录文件大小不符，删除后重下: %s (%d != %d)", src, src.stat().st_size, size)
                src.unlink()
                continue
            shutil.move(str(src), str(dst))
            moved.append(name)
        try:
            sub.rmdir()
        except OSError:
            pass
    if moved:
        logger.info("已将 %d 个文件从子目录移动到 %s", len(moved), out_dir)
    return moved


def select_missing(
    files: list[dict[str, Any]],
    last_date: str | None,
    out_dir: Path,
) -> tuple[list[dict[str, Any]], list[str]]:
    missing: list[dict[str, Any]] = []
    skipped: list[str] = []
    for item in files:
        if item.get("is_dir"):
            continue
        day = date_of(item.get("name") or "")
        if not day:
            continue
        if last_date and day <= last_date:
            continue
        target = existing_file(out_dir, item["name"])
        if target is not None:
            if target.stat().st_size == item.get("size"):
                skipped.append(item["name"])
                continue
            target.unlink()
        missing.append(item)
    missing.sort(key=lambda f: f["name"])
    return missing, sorted(skipped)


def create_direct_download(
    api: ApiClient,
    share_url: str,
    password: str | None,
    files: list[dict[str, Any]],
    out_dir: Path,
) -> str:
    payload: dict[str, Any] = {
        "share_url": share_url,
        "save_fs_id": 0,
        "auto_download": True,
        "local_download_path": str(out_dir.resolve()),
        "is_share_direct_download": True,
        "selected_fs_ids": [item["fs_id"] for item in files],
        "selected_files": files,
    }
    if password:
        payload["password"] = password
    resp = api.post("/transfers", payload, timeout=90)
    if resp.get("code") != 0:
        raise RuntimeError(f"创建分享直下任务失败: {resp.get('message')}")
    task_id = (resp.get("data") or {}).get("task_id")
    if not task_id:
        raise RuntimeError(f"创建分享直下任务失败，未返回 task_id: {resp}")
    return task_id


def find_task(api: ApiClient, task_id: str) -> dict[str, Any] | None:
    resp = api.get("/transfers")
    if resp.get("code") != 0:
        return None
    tasks = (resp.get("data") or {}).get("tasks") or []
    return next((task for task in tasks if task.get("id") == task_id), None)


def wait_transfer(api: ApiClient, task_id: str, timeout: float = 1800, interval: float = 5) -> dict[str, Any]:
    deadline = time.time() + timeout
    last_status = None
    while time.time() < deadline:
        task = find_task(api, task_id)
        if task is None:
            time.sleep(interval)
            continue
        status = task.get("status")
        if status != last_status:
            logger.info("任务 %s 状态: %s", task_id[:8], status)
            last_status = status
        if status in TERMINAL_STATUS:
            return task
        time.sleep(interval)
    raise TimeoutError(f"等待下载任务超时: {task_id}")


def verify_download(files: list[dict[str, Any]], out_dir: Path) -> list[str]:
    problems: list[str] = []
    for item in files:
        target = out_dir / item["name"]
        if not target.exists():
            problems.append(f"{item['name']}: 文件未生成")
        elif item.get("size") and target.stat().st_size != item["size"]:
            problems.append(f"{item['name']}: 大小不符 {target.stat().st_size} != {item['size']}")
    return problems


def clean_failed_tasks(api: ApiClient, share_url: str) -> None:
    resp = api.get("/transfers")
    tasks = (resp.get("data") or {}).get("tasks") or []
    for task in tasks:
        if task.get("share_url") == share_url and task.get("status") in {"transfer_failed", "download_failed", "cancelled"}:
            logger.info("清理失败任务: %s (%s)", task.get("id", "")[:8], task.get("status"))
            api.delete(f"/transfers/{task['id']}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="从百度网盘分享目录同步缺失的日线 CSV 到 data/new")
    parser.add_argument("--server-url", default=DEFAULT_SERVER_URL, help="BaiduPCS-Rust 服务地址")
    parser.add_argument("--no-start-server", action="store_true", help="服务未运行时不自动启动")
    parser.add_argument("--db-path", type=Path, default=None, help="日线数据库路径（默认 conf.json 中的 olhcv_origin）")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="CSV 下载目录（默认 data/new）")
    parser.add_argument("--dir-name", default=DEFAULT_DIR_NAME, help="分享根目录下的目标目录名")
    parser.add_argument("--share-link", default=None, help="分享链接（默认 .env 中的 SHARED_LINK）")
    parser.add_argument("--dry-run", action="store_true", help="只列出缺失文件，不下载")
    parser.add_argument("--clean-failed", action="store_true", help="下载前清理同一分享的失败任务")
    parser.add_argument("--timeout", type=float, default=1800, help="等待下载任务完成的最长秒数")
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")

    args = build_parser().parse_args(argv)
    env = load_env()
    share_link = args.share_link or env.get("SHARED_LINK", "")
    share_url, password = parse_share_link(share_link)
    out_dir = args.out_dir.resolve()
    db_path = (args.db_path or origin_db_path()).resolve()
    if not db_path.exists():
        raise RuntimeError(f"数据库不存在: {db_path}")
    out_dir.mkdir(parents=True, exist_ok=True)

    ensure_service(args.server_url, allow_start=not args.no_start_server)
    api = ApiClient(args.server_url)
    login(api, env)

    logger.info("解析分享链接: %s", share_url)
    share_info, root_files = preview_share(api, share_url, password)
    stock_dir = resolve_stock_dir(root_files, args.dir_name)
    logger.info("目标目录: %s", stock_dir["path"])
    files = list_share_dir(api, share_info, stock_dir["path"])

    last_date = db_last_date(db_path)
    logger.info("数据库最后交易日: %s", last_date or "(空)")

    if not args.dry_run:
        flatten_existing(out_dir, files)
    missing, skipped = select_missing(files, last_date, out_dir)
    if skipped:
        logger.info("已存在且大小一致，跳过 %d 个: %s", len(skipped), ", ".join(skipped))
    if not missing:
        logger.info("数据已是最新，无需下载")
        return 0

    logger.info("缺失 %d 个文件: %s", len(missing), ", ".join(item["name"] for item in missing))
    if args.dry_run:
        return 0

    if args.clean_failed:
        clean_failed_tasks(api, share_url)

    task_id = create_direct_download(api, share_url, password, missing, out_dir)
    logger.info("已创建分享直下任务: %s", task_id)
    task = wait_transfer(api, task_id, timeout=args.timeout)
    if task.get("status") != "completed":
        raise RuntimeError(f"下载任务未完成: status={task.get('status')}, error={task.get('error')}")

    flatten_existing(out_dir, missing)
    problems = verify_download(missing, out_dir)
    if problems:
        raise RuntimeError("下载完成但校验失败:\n  " + "\n  ".join(problems))
    logger.info("下载完成，已写入 %s:", out_dir)
    for item in missing:
        logger.info("  %s (%d bytes)", item["name"], (out_dir / item["name"]).stat().st_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
