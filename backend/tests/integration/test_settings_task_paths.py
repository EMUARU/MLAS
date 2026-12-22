"""
整合測試：設定頁的任務清單，對「一般任務」與「合成資料任務」都能操作

一般任務放在   model/<user>/<task_id>/
合成資料任務放在 model/<user>/synthetic/<task_id>/，且 task_id 是「時間_亂數」，不等於 start_time

- listStatus.py 為每個任務回傳 task_path（相對於 model/<user>/，一律用 /）
- 用 task_path 可以查看、下載、刪除該任務，且不影響其他任務
- 設定頁（SettingsView.vue）的四個動作送出正確的路徑與 task_id
"""

import io
import json
import os
import shutil
import subprocess
import sys
import zipfile

import pytest

from conftest import BACKEND_DIR, requires_flask

NORMAL = "20261201_100000"
# 資料夾名稱與 start_time 差一秒：兩者是分別取時間的，不能互相推算
SYNTHETIC = "20261201_110000_ab12cd34"
SYNTHETIC_START = "20261201_110001"


def _make_task(path, start_time, api):
    os.makedirs(path)
    with open(os.path.join(path, "status.json"), "w", encoding="utf-8") as f:
        json.dump({"task_id": os.path.basename(path), "username": "u", "status": "success",
                   "start_time": start_time, "api": api}, f)


@pytest.fixture
def tasks(tmp_path):
    _make_task(str(tmp_path / "model" / "u" / NORMAL), NORMAL, "xgb")
    _make_task(str(tmp_path / "model" / "u" / "synthetic" / SYNTHETIC), SYNTHETIC_START, "synthetic")
    out = subprocess.run([sys.executable, os.path.join(BACKEND_DIR, "listStatus.py"), "model/u"],
                         cwd=tmp_path, capture_output=True, text=True, check=True)
    body = json.loads(out.stdout)
    assert body["status"] == "success"
    return {t["api"]: t for t in body["data"]}


def test_list_status_gives_id_and_path(tasks):
    assert (tasks["xgb"]["task_id"], tasks["xgb"]["task_path"]) == (NORMAL, NORMAL)
    assert tasks["synthetic"]["task_id"] == SYNTHETIC
    assert tasks["synthetic"]["task_path"] == "synthetic/" + SYNTHETIC


@requires_flask
@pytest.mark.parametrize("api, other", [("xgb", "synthetic"), ("synthetic", "xgb")])
def test_task_path_works_for_view_download_delete(tasks, tmp_path, monkeypatch, api, other):
    import app as app_module
    monkeypatch.chdir(tmp_path)
    client = app_module.app.test_client()
    path, other_path = tasks[api]["task_path"], tasks[other]["task_path"]

    info = client.post("/get-status", json={"folder_path": f"model/u/{path}"}).get_json()
    assert info["status"] == "success"
    assert info["data"]["api"] == api

    res = client.post("/download-report", json={"task_dir": f"model/u/{path}"})
    assert res.mimetype == "application/zip"
    assert zipfile.ZipFile(io.BytesIO(res.data)).namelist() == ["status.json"]

    body = client.post("/delete-folders", json={"folder_path": "model/u", "folders": [path]}).get_json()
    assert body["status"] == "success"
    assert not (tmp_path / "model" / "u" / path).exists()
    assert (tmp_path / "model" / "u" / other_path / "status.json").exists()


@pytest.mark.skipif(shutil.which("node") is None, reason="需要 node")
def test_settings_page_sends_the_right_paths():
    script = os.path.join(BACKEND_DIR, "tests", "integration", "settings_view_requests.cjs")
    view = os.path.join(BACKEND_DIR, "..", "frontend", "src", "views", "SettingsView.vue")
    out = subprocess.run(["node", script, view], capture_output=True, text=True, encoding="utf-8")
    assert out.returncode == 0, out.stderr
