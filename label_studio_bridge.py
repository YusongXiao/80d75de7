"""Label Studio 外部 API 桥接层与轻量级兼容服务。

严格遵循架构边界：闭环系统仅通过 Label Studio 公开 REST API
（/api/projects/、/api/projects/{id}/import、/api/projects/{id}/export）
与标注平台交互。内置兼容同协议的轻量服务（--serve），便于单机零依赖演示，
配置 LABEL_STUDIO_URL 与 LABEL_STUDIO_API_KEY 后可直接无缝对接真实 Label Studio。
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen
from uuid import uuid4

from starlette.applications import Starlette
from starlette.requests import Request as StarletteRequest
from starlette.responses import JSONResponse
from starlette.routing import Route

from common import RAW_DIR, ROOT, WORKSPACE, load_json, save_json, utc_now

LS_STATE_FILE = WORKSPACE / "label_studio_store.json"


def record_to_ls_task(record: dict, prediction: dict | None = None, annotated: bool = True) -> dict:
    """将内部样本记录转换为 Label Studio 标准任务 JSON（含可选预标注与人工复核标注）。"""
    width = record["width"]
    height = record["height"]
    img_abs = str((RAW_DIR / record["image_path"]).resolve())

    def boxes_to_result(boxes: list[dict]) -> list[dict]:
        result = []
        for item in boxes:
            x1, y1, x2, y2 = item["bbox"]
            rid = uuid4().hex[:10]
            result.append({
                "id": rid,
                "from_name": "box",
                "to_name": "image",
                "type": "rectanglelabels",
                "original_width": width,
                "original_height": height,
                "image_rotation": 0,
                "value": {
                    "x": x1 / width * 100.0,
                    "y": y1 / height * 100.0,
                    "width": (x2 - x1) / width * 100.0,
                    "height": (y2 - y1) / height * 100.0,
                    "rotation": 0,
                    "rectanglelabels": [item["label"]],
                },
            })
            result.append({
                "id": rid,
                "from_name": "transcription",
                "to_name": "image",
                "type": "textarea",
                "original_width": width,
                "original_height": height,
                "image_rotation": 0,
                "value": {"text": [item["text"]]},
            })
        return result

    task: dict[str, Any] = {
        "data": {
            "image": img_abs,
            "sample_id": record["id"],
            "condition": record["condition"],
            "source": record.get("source", "unknown"),
            "sha256": record["sha256"],
            "pii_boxes": record.get("pii_boxes", []),
            "width": width,
            "height": height,
            "image_rel": record["image_path"],
        }
    }
    if prediction is not None:
        task["predictions"] = [prediction]
    if annotated:
        task["annotations"] = [{
            "created_at": utc_now(),
            "result": boxes_to_result(record["boxes"]),
        }]
    return task


def ls_export_to_records(exported_tasks: list[dict]) -> list[dict]:
    """解析 Label Studio 导出的标准 JSON，还原为统一数据资产记录。"""
    records = []
    for task in exported_tasks:
        data = task.get("data", {})
        annotations = task.get("annotations") or []
        if not annotations:
            continue
        # 取最新一次人工复核标注
        result = annotations[-1].get("result", [])
        width = int(data.get("width", 640))
        height = int(data.get("height", 640))

        box_map: dict[str, dict] = {}
        text_map: dict[str, str] = {}
        for item in result:
            rid = item.get("id", "")
            val = item.get("value", {})
            if item.get("type") == "rectanglelabels":
                labels = val.get("rectanglelabels", [])
                if not labels:
                    continue
                x1 = val["x"] / 100.0 * width
                y1 = val["y"] / 100.0 * height
                x2 = x1 + val["width"] / 100.0 * width
                y2 = y1 + val["height"] / 100.0 * height
                box_map[rid] = {
                    "label": labels[0],
                    "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                }
            elif item.get("type") == "textarea":
                texts = val.get("text", [])
                text_map[rid] = texts[0] if texts else ""

        boxes = []
        for rid, b in box_map.items():
            boxes.append({
                "label": b["label"],
                "bbox": b["bbox"],
                "text": text_map.get(rid, ""),
            })

        records.append({
            "id": data["sample_id"],
            "image": Path(data["image"]).name,
            "image_path": data.get("image_rel") or data["image"],
            "abs_image_path": data["image"],
            "condition": data.get("condition", "normal"),
            "source": data.get("source", "online_reflow"),
            "sha256": data["sha256"],
            "width": width,
            "height": height,
            "pii_boxes": data.get("pii_boxes", []),
            "boxes": boxes,
        })
    return records


class LabelStudioClient:
    """标准 Label Studio REST API 客户端（仅通过公开 API 交互）。"""

    def __init__(self, base_url: str | None = None, api_key: str | None = None):
        self.base_url = (base_url or os.getenv("LABEL_STUDIO_URL", "http://127.0.0.1:8081")).rstrip("/")
        self.api_key = api_key or os.getenv("LABEL_STUDIO_API_KEY", "local-demo-token")

    def _request(self, method: str, endpoint: str, payload: Any = None) -> Any:
        headers = {"Authorization": f"Token {self.api_key}"}
        body = None
        if payload is not None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = Request(self.base_url + endpoint, data=body, headers=headers, method=method)
        with urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def create_project(self, title: str, label_config: str | None = None) -> dict:
        config = label_config or (ROOT / "label_config.xml").read_text(encoding="utf-8")
        return self._request("POST", "/api/projects/", {"title": title, "label_config": config})

    def list_projects(self) -> list[dict]:
        resp = self._request("GET", "/api/projects/")
        return resp.get("results", resp) if isinstance(resp, dict) else resp

    def import_tasks(self, project_id: int, tasks: list[dict]) -> dict:
        return self._request("POST", f"/api/projects/{project_id}/import", tasks)

    def export_tasks(self, project_id: int) -> list[dict]:
        return self._request("GET", f"/api/projects/{project_id}/export?exportType=JSON")


# ---------------- 轻量级 Label Studio 公开 API 兼容服务（便于本地一键演示） ----------------

def _load_store() -> dict:
    if LS_STATE_FILE.exists():
        return load_json(LS_STATE_FILE)
    return {"next_project_id": 1, "next_task_id": 1, "projects": {}, "tasks": {}}


def _save_store(store: dict) -> None:
    save_json(LS_STATE_FILE, store)


async def api_projects(request: StarletteRequest) -> JSONResponse:
    store = _load_store()
    if request.method == "GET":
        return JSONResponse({"results": list(store["projects"].values())})
    body = await request.json()
    pid = store["next_project_id"]
    store["next_project_id"] += 1
    project = {
        "id": pid,
        "title": body.get("title", f"project-{pid}"),
        "label_config": body.get("label_config", ""),
        "created_at": utc_now(),
    }
    store["projects"][str(pid)] = project
    store["tasks"][str(pid)] = []
    _save_store(store)
    return JSONResponse(project, status_code=201)


async def api_import(request: StarletteRequest) -> JSONResponse:
    pid = request.path_params["pid"]
    store = _load_store()
    if pid not in store["projects"]:
        return JSONResponse({"detail": "Project not found"}, status_code=404)
    tasks = await request.json()
    if isinstance(tasks, dict):
        tasks = [tasks]
    added = 0
    for t in tasks:
        tid = store["next_task_id"]
        store["next_task_id"] += 1
        t_copy = dict(t)
        t_copy["id"] = tid
        t_copy["project"] = int(pid)
        t_copy.setdefault("created_at", utc_now())
        store["tasks"][pid].append(t_copy)
        added += 1
    _save_store(store)
    return JSONResponse({"task_count": added, "project_id": int(pid)})


async def api_export(request: StarletteRequest) -> JSONResponse:
    pid = request.path_params["pid"]
    store = _load_store()
    if pid not in store["projects"]:
        return JSONResponse({"detail": "Project not found"}, status_code=404)
    return JSONResponse(store["tasks"].get(pid, []))


async def api_health(_: StarletteRequest) -> JSONResponse:
    return JSONResponse({"status": "UP", "service": "label-studio-compatible-api"})


ls_mock_app = Starlette(routes=[
    Route("/health", api_health, methods=["GET"]),
    Route("/api/projects/", api_projects, methods=["GET", "POST"]),
    Route("/api/projects/{pid}/import", api_import, methods=["POST"]),
    Route("/api/projects/{pid}/export", api_export, methods=["GET"]),
])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Label Studio API 桥接服务")
    parser.add_argument("--serve", action="store_true", help="启动兼容 Label Studio REST API 的轻量服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8081)
    args = parser.parse_args()
    if args.serve:
        import uvicorn
        uvicorn.run(ls_mock_app, host=args.host, port=args.port, log_level="warning")
