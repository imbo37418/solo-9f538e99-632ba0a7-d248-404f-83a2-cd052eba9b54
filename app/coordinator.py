"""协调端 FastAPI 进程。

职责
----
- 暴露 /docs：可填写全局 ``K``（两端全部 2*64 个坐标中选绝对值最大的 K 项）
  与“梯度交换通信净荷字节上限” ``max_payload_bytes``。
- 每轮向两个 worker 发送梯度查询（正文含当前权重与上一轮入选维表），
  收回本地 Top-K 回报；在两端候选并集上做全局 Top-K（同值按进程号、维号）。
- 未选项按零参与两端平均梯度：``g_bar[j] = (v_{0j}? : 0 + v_{1j}? : 0) / 2``，
  然后更新全局权重 ``w <- w - lr * g_bar``。
- 配额：每轮开始前用与编解码严格一致的尺寸函数做整轮预算预检
  （4 个正文：2 查询 + 2 回报）；执行期每条消息后按实际正文累加进台账
  （失联 503 的 JSON 回包同样按实际长度入账），预检超限额则一轮都不发送；
  实际总额与 cap 的判定记录在 ``cap_check``，边界为 ``> cap``（等额可提交）。
- 原子性：只有两端回报均合法且选择/更新计算完成后才原子提交
  ``step / w / selected / ack``；配额不足或任一端失联/报文异常时，
  本轮记录为 failed，协调端步号、权重、入选项不动，并在返回前调用各卡
  ``/v1/control/rollback`` 把卡片侧残量/ack/候选缓存恢复到开跑前快照，
  使失败轮对两端可观测状态零残留；恢复后同额度重试与未断链路径等价。
- 故障演练：``/v1/control/disconnect`` 让指定 worker 进入失联态。

协调端只能通过 worker 的进程消息获得梯度，不直接访问任何样本数据。
"""

from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime, timezone
from typing import Any

import httpx
import numpy as np
from fastapi import FastAPI, Query
from pydantic import BaseModel, Field

from .core import (
    ACK_NONE,
    DIMS,
    K_MAX,
    LR_DEFAULT,
    WORKER_COUNT,
    decode_report,
    encode_query,
    local_item_count,
    merge_global_topk,
    report_size,
    round_byte_estimate,
)

WORKER_URLS: list[str] = [
    os.environ.get("SCT_WORKER0_URL", "http://worker0:8000").rstrip("/"),
    os.environ.get("SCT_WORKER1_URL", "http://worker1:8000").rstrip("/"),
]
DEFAULT_CAP = int(os.environ.get("SCT_DEFAULT_CAP", "1250"))


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


class ConfigIn(BaseModel):
    k: int = Field(
        default=4, ge=1, le=K_MAX,
        description="全局选择项数 K：在两端共 2×64=128 个坐标中选 |候选值| 最大的 K 项；同值按进程号、维号排序。",
    )
    max_payload_bytes: int = Field(
        default=DEFAULT_CAP, ge=1, le=10_000_000,
        description="每轮梯度交换的通信净荷字节上限：两个梯度查询正文 + 两个梯度回报正文的实际字节总和不得超过它。",
    )
    learning_rate: float | None = Field(
        default=None, gt=0.0, le=1.0,
        description="可选：覆盖学习率（默认取环境变量 SCT_LR 或 0.02）。",
    )


class WorkerTarget(BaseModel):
    worker: int = Field(..., ge=0, le=WORKER_COUNT - 1, description="进程号：0=卡0，1=卡1")


class CoordinatorState:
    """协调端全部可变状态；``lock`` 串行化轮次与重置/改配置。"""

    def __init__(self) -> None:
        self.lock = asyncio.Lock()
        self.k: int = 4
        self.cap: int = DEFAULT_CAP
        self.lr: float = float(os.environ.get("SCT_LR", str(LR_DEFAULT)))
        self.w: np.ndarray = np.zeros(DIMS, dtype=np.float64)
        self.step: int = 0
        self.seq: int = 0
        self.history: list[dict[str, Any]] = []
        self.last_selection: list[dict[str, Any]] = []
        # 上一已提交轮次中，每端被全局选中的维号（搭在下一轮查询里作为 ack）
        self.last_ack: dict[int, list[int]] = {0: [], 1: []}
        self.last_loss: dict[str, float] | None = None
        self.total_comm_bytes: int = 0
        # 失败轮收尾/回滚等控制面正文累计字节（不属于梯度净荷 cap 口径，
        # 但逐消息记入轮次台账的 control_messages / bytes_control）。
        self.total_control_bytes: int = 0
        self.busy: bool = False

    def ack_counts(self) -> list[int]:
        return [len(self.last_ack[0]), len(self.last_ack[1])]

    def config_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "max_payload_bytes": self.cap,
            "learning_rate": self.lr,
            "dims": DIMS,
            "worker_count": WORKER_COUNT,
            "k_max": K_MAX,
            "worker_urls": WORKER_URLS,
        }


state = CoordinatorState()

app = FastAPI(
    title="传感器标定 · 双端 Top-K 稀疏训练协调端",
    description=(
        "两张卡（两个独立 worker 进程）合训 64 维线性回归传感器标定模型。"
        "在 /docs 中先调用 **POST /v1/config** 填写全局 K 与通信净荷字节上限，"
        "再调用 **POST /v1/round** 执行一轮；用 **GET /v1/state** 查步号/权重/入选项，"
        "用 **POST /v1/control/disconnect** 模拟一端失联。"
    ),
    version="1.0.0",
)
http_client: httpx.AsyncClient | None = None


@app.on_event("startup")
async def _startup() -> None:
    global http_client
    http_client = httpx.AsyncClient(timeout=httpx.Timeout(10.0, connect=5.0))


@app.on_event("shutdown")
async def _shutdown() -> None:
    if http_client is not None:
        await http_client.aclose()


def _client() -> httpx.AsyncClient:
    assert http_client is not None, "HTTP 客户端尚未初始化"
    return http_client


# ---------------------------------------------------------------------------
# 基础查询
# ---------------------------------------------------------------------------

@app.get("/", tags=["信息"])
def root() -> dict[str, Any]:
    return {
        "service": "sensor-cal-coordinator",
        "docs": "/docs",
        "api": {
            "configure": "POST /v1/config",
            "get_config": "GET /v1/config",
            "estimate_bytes": "GET /v1/estimate?k=4",
            "run_round": "POST /v1/round",
            "state": "GET /v1/state",
            "rounds": "GET /v1/rounds",
            "workers": "GET /v1/workers",
            "disconnect": "POST /v1/control/disconnect",
            "reconnect": "POST /v1/control/reconnect",
            "reset": "POST /v1/control/reset",
        },
        "workers": WORKER_URLS,
    }


@app.get("/health", tags=["信息"])
def health() -> dict[str, Any]:
    return {"status": "ok", "service": "sensor-coordinator", "step": state.step,
            "k": state.k, "max_payload_bytes": state.cap, "busy": state.busy}


@app.get("/v1/config", tags=["配置"])
def get_config() -> dict[str, Any]:
    return {"config": state.config_dict(),
            "estimate_next_round": round_byte_estimate(state.k, DIMS, state.ack_counts())}


@app.post("/v1/config", tags=["配置"])
async def set_config(body: ConfigIn) -> dict[str, Any]:
    """从 /docs 填写全局 K 与梯度交换通信净荷字节上限。

    配置在轮次之间生效；若已有一轮在执行则等待其结束（锁串行）。
    """
    async with state.lock:
        state.k = int(body.k)
        state.cap = int(body.max_payload_bytes)
        if body.learning_rate is not None:
            state.lr = float(body.learning_rate)
        est = round_byte_estimate(state.k, DIMS, state.ack_counts())
        return {"ok": True, "config": state.config_dict(), "estimate": est,
                "message": (
                    f"已设置 K={state.k}，每轮净荷上限 {state.cap} 字节；"
                    f"下一轮预检需要 {est['sparse_round_bytes_planned']} 字节"
                    f"（稳态 {est['sparse_round_bytes_steady']}），"
                    f"两端完整梯度回报为 {est['full_gradient_report_bytes_both']} 字节。"
                )}


@app.get("/v1/estimate", tags=["配置"])
def estimate(k: int = Query(default=4, ge=1, le=K_MAX, description="全局 K")) -> dict[str, Any]:
    """估算 K 对应的精确通信字节数，并与“传输两端完整梯度”的基线对照。"""
    return round_byte_estimate(int(k), DIMS, state.ack_counts())


@app.get("/v1/state", tags=["状态查询"])
def get_state() -> dict[str, Any]:
    """查询步号、全局权重、最近一轮入选项与累计通信量。"""
    committed = [r for r in state.history if r.get("status") == "committed"]
    failed = [r for r in state.history if r.get("status") == "failed"]
    return {
        "step": state.step,
        "k": state.k,
        "max_payload_bytes": state.cap,
        "learning_rate": state.lr,
        "dims": DIMS,
        "weights": state.w.tolist(),
        "selected_last": state.last_selection,
        "loss_last": state.last_loss,
        "ack_dims_next_query": state.last_ack,
        "total_comm_bytes": state.total_comm_bytes,
        "total_control_bytes": state.total_control_bytes,
        "round_attempts": len(state.history),
        "committed_rounds": len(committed),
        "failed_rounds": len(failed),
        "busy": state.busy,
        "worker_urls": WORKER_URLS,
    }


@app.get("/v1/rounds", tags=["状态查询"])
def list_rounds(limit: int = Query(default=50, ge=1, le=1000)) -> dict[str, Any]:
    """逐轮记录：状态、原因、计划/实际字节、每条正文记账、入选项、损失。"""
    return {"rounds": state.history[-limit:], "total": len(state.history)}


@app.get("/v1/workers", tags=["状态查询"])
async def workers_view() -> dict[str, Any]:
    """探测两个 worker 进程的存活与链路标志（只读 /health）。"""
    out: list[dict[str, Any]] = []
    client = _client()
    for i in (0, 1):
        info: dict[str, Any] = {"worker": i, "url": WORKER_URLS[i], "reachable": False,
                                "offline": None}
        try:
            resp = await client.get(f"{WORKER_URLS[i]}/health", timeout=3.0)
            info["http_status"] = resp.status_code
            info["reachable"] = resp.status_code == 200
            if resp.is_success:
                h = resp.json()
                info["offline"] = h.get("offline")
                info["health"] = h
        except httpx.HTTPError as exc:
            info["error"] = type(exc).__name__
            info["detail"] = str(exc)[:200]
        out.append(info)
    return {"workers": out}


# ---------------------------------------------------------------------------
# 故障注入 / 重置
# ---------------------------------------------------------------------------

async def _set_link(worker: int, down: bool) -> dict[str, Any]:
    client = _client()
    try:
        resp = await client.post(
            f"{WORKER_URLS[worker]}/v1/control/link", json={"down": down}, timeout=5.0
        )
    except httpx.HTTPError as exc:
        return {"ok": False, "worker": worker, "link": "down" if down else "up",
                "error": "worker_control_unreachable", "detail": f"{type(exc).__name__}: {exc}"[:300]}
    if resp.status_code != 200:
        return {"ok": False, "worker": worker, "http_status": resp.status_code,
                "body": resp.text[:300]}
    return {"ok": True, "worker": worker, "link": "down" if down else "up",
            "worker_response": resp.json()}


@app.post("/v1/control/disconnect", tags=["故障演练"])
async def disconnect(body: WorkerTarget) -> dict[str, Any]:
    """模拟指定一端失联：该 worker 的梯度端点随后返回 503。"""
    return await _set_link(body.worker, True)


@app.post("/v1/control/reconnect", tags=["故障演练"])
async def reconnect(body: WorkerTarget) -> dict[str, Any]:
    """恢复指定一端的链路。"""
    return await _set_link(body.worker, False)


@app.post("/v1/control/reset", tags=["控制"])
async def reset_all() -> dict[str, Any]:
    """把协调端与两个 worker 全部恢复到初始状态（步号 0、零权重、残量清零、计数清零）。

    保留当前 K 与字节上限配置；同时解除所有失联标志。便于自测重复执行。
    """
    async with state.lock:
        client = _client()
        worker_results: dict[str, Any] = {}
        for i in (0, 1):
            try:
                resp = await client.post(f"{WORKER_URLS[i]}/v1/control/reset", json={}, timeout=5.0)
                worker_results[str(i)] = {"ok": resp.status_code == 200,
                                           "http_status": resp.status_code}
            except httpx.HTTPError as exc:
                worker_results[str(i)] = {"ok": False, "error": type(exc).__name__}
        state.w = np.zeros(DIMS, dtype=np.float64)
        state.step = 0
        state.seq = 0
        state.history.clear()
        state.last_selection = []
        state.last_ack = {0: [], 1: []}
        state.last_loss = None
        state.total_comm_bytes = 0
        state.total_control_bytes = 0
        state.busy = False
        return {"ok": True, "coordinator_reset": True, "workers": worker_results,
                "config": state.config_dict()}


# ---------------------------------------------------------------------------
# 一轮训练（核心编排）
# ---------------------------------------------------------------------------

async def _exchange_one(
    client: httpx.AsyncClient, worker_id: int, query_bytes: bytes, round_id: int
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, list[dict[str, Any]], int, bool]:
    """与单个 worker 完成一次梯度查询/回报。

    返回 ``(report_or_None, error_or_None, ledger_messages, bytes_actual, served)``。
    ``served=True`` 表示该端梯度端点返回了 200（即查询确实进入了
    ``serve_query`` 并可能产生了残量/ack 副作用），失败收尾时需要对其回滚。
    """
    url = f"{WORKER_URLS[worker_id]}/v1/gradient"
    q_len = len(query_bytes)
    ledger: list[dict[str, Any]] = [
        {"worker": worker_id, "kind": "query", "body_bytes": q_len, "direction": "coord->worker"}
    ]
    try:
        resp = await client.post(
            url,
            content=query_bytes,
            headers={"Content-Type": "application/octet-stream", "X-SCT-Round": str(round_id)},
        )
    except httpx.HTTPError as exc:
        # 连接失败/超时：查询正文已按固定尺寸构造；线上无响应正文。
        ledger[0]["http_status"] = None
        return None, {
            "worker": worker_id, "url": url, "type": type(exc).__name__,
            "detail": str(exc)[:300],
        }, ledger, q_len, False

    ledger[0]["http_status"] = resp.status_code
    r_len = len(resp.content)
    ledger.append({
        "worker": worker_id, "kind": "report", "body_bytes": r_len,
        "direction": "worker->coord", "http_status": resp.status_code,
    })
    total = q_len + r_len
    served = resp.status_code == 200

    if resp.status_code != 200:
        return None, {
            "worker": worker_id, "http_status": resp.status_code,
            "type": "worker_refused", "body": resp.text[:300],
        }, ledger, total, served

    try:
        report = decode_report(resp.content)
    except Exception as exc:
        return None, {"worker": worker_id, "type": "bad_report", "detail": str(exc)}, ledger, total, served

    if report.round_id != round_id or report.worker_id != worker_id:
        return None, {
            "worker": worker_id, "type": "protocol_mismatch",
            "declared_round": report.round_id, "expected_round": round_id,
            "declared_worker": report.worker_id,
        }, ledger, total, served
    return report, None, ledger, total, served


async def _rollback_attempts(
    client: httpx.AsyncClient, worker_ids: list[int], round_id: int
) -> list[dict[str, Any]]:
    """失败轮的“收尾”补偿：通知本轮触及的卡片把训练态回滚到开跑前快照。

    每条控制交换按实际请求/响应正文长度记账（``body_bytes`` 为两者之和），
    写入轮次记录的 ``control_messages``；控制面正文不计入梯度净荷 cap
    （cap 口径始终是两个 GCQ1 查询 + 两个 GCR1/错误回报正文），但逐字节
    透明留痕。worker 端对轮号不匹配的旧快照会安全返回 ``restored=false``。
    """
    entries: list[dict[str, Any]] = []
    compact_req = json.dumps({"round": round_id}, separators=(",", ":")).encode("utf-8")
    for worker_id in worker_ids:
        entry: dict[str, Any] = {
            "worker": worker_id,
            "kind": "rollback",
            "direction": "coord->worker",
            "round": round_id,
            "http_status": None,
            "request_body_bytes": len(compact_req),
            "response_body_bytes": 0,
            "body_bytes": len(compact_req),
            "restored": None,
        }
        url = f"{WORKER_URLS[worker_id]}/v1/control/rollback"
        try:
            resp = await client.post(url, json={"round": round_id}, timeout=5.0)
            req_len = len(resp.request.content) if resp.request is not None and resp.request.content else len(compact_req)
            resp_len = len(resp.content)
            entry["http_status"] = resp.status_code
            entry["request_body_bytes"] = req_len
            entry["response_body_bytes"] = resp_len
            entry["body_bytes"] = req_len + resp_len
            if resp.is_success:
                try:
                    payload = resp.json()
                    entry["restored"] = bool(payload.get("restored"))
                    entry["worker_residual_norm"] = payload.get("residual_norm")
                except ValueError:
                    pass
        except httpx.HTTPError as exc:
            entry["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
        entries.append(entry)
    return entries


@app.post("/v1/round", tags=["训练"])
async def run_round() -> dict[str, Any]:
    """执行一轮全局 Top-K 稀疏训练。

    成功返回 ``status="committed"`` 并推进步号/权重；配额不足或任一端失联时
    返回 ``status="failed"`` 且协调端状态完全不变。

    台账与原子性（修复要点）：
    - ``messages`` 按每条 HTTP 消息的**实际正文长度**记账：两个 GCQ1 查询、
      两个 GCR1 回报，以及失联端返回的紧凑 JSON 错误回包（如 503 的 32 B），
      全部计入 ``bytes_actual`` 与 ``cap_check``；预检仍用确定性尺寸函数，
      边界为 ``> cap``，额度恰好等于估算时两端在线照常提交。
    - 失败分支在返回前对本轮触及的卡片调用 worker 的
      ``POST /v1/control/rollback`` 收尾补偿：各端把残量/ack 水位/候选缓存
      恢复到本轮到“开跑前”的事务快照。因此失败回包到手时，从两端
      ``GET /v1/state`` 即可查到与开跑前一致的残量；步号/权重/入选项照旧，
      响应的 ``failed_worker`` / ``failed_workers`` 与 ``error.worker``
      指出失联的卡。恢复链路后用同一上限重试，查询帧与 ack 重放完全一致，
      入选项和权重与未断链路径相同。
    - 回滚等控制面正文记入 ``control_messages`` / ``bytes_control`` /
      ``bytes_total``，与梯度净荷口径分开但同样逐字节留痕。
    """
    async with state.lock:
        state.busy = True
        seq = state.seq
        state.seq += 1
        round_id = state.step
        k = state.k
        cap = state.cap
        lr = state.lr

        rec: dict[str, Any] = {
            "seq": seq,
            "round": round_id,
            "status": "failed",
            "reason": None,
            "k": k,
            "cap_bytes": cap,
            "learning_rate": lr,
            "step_before": state.step,
            "step_after": state.step,
            "bytes_planned": None,
            "bytes_actual": 0,
            # messages：梯度交换台账，每条正文一条（查询请求体 / 回报响应体，
            # 含失联时的紧凑 JSON 错误回包），body_bytes 一律取实际线上正文长度。
            "messages": [],
            # control_messages：失败收尾/回滚等控制面交换的实际正文台账。
            "control_messages": [],
            "bytes_control": 0,
            "bytes_total": 0,
            "cap_check": None,
            "failed_worker": None,
            "failed_workers": [],
            "selected": [],
            "loss": None,
            "error": None,
            "message": None,
            "timestamp": _now_iso(),
        }

        def _cap_check(planned: int | None, actual: int) -> dict[str, Any]:
            """配额判定口径：cap 针对梯度交换正文（2 查询 + 2 回报，含错误回包）。

            预检用与编解码同一尺寸函数得到的确定性 ``planned``；执行期用每条
            消息实际正文累加的 ``actual``。边界为 ``> cap`` 才算超额——额度
            恰好等于估算（如 K=1 稳态 1120 == cap 1120）时两端在线仍可提交。
            """
            return {
                "cap_scope": "gradient query/report bodies (GCQ1/GCR1 and error replies)",
                "cap_bytes": cap,
                "planned_bytes": planned,
                "actual_bytes": actual,
                "planned_within_cap": None if planned is None else planned <= cap,
                "actual_within_cap": actual <= cap,
                "overage_bytes": max(0, actual - cap),
                "boundary_rule": "reject only when bytes > cap (equality is allowed)",
            }

        async def _finalize_failure(
            failure_rec: dict[str, Any],
            failure: dict[str, Any],
            attempted: list[int],
            actual_bytes: int,
        ) -> dict[str, Any]:
            """记录失败原因、指出失联卡，并做轮次收尾补偿（卡片态回滚）。"""
            failure_rec["reason"] = (
                "quota_exceeded" if failure.get("type") == "quota_exceeded"
                else "worker_unreachable" if failure.get("type") in ("worker_unreachable", "worker_refused")
                else failure.get("type", "round_failed")
            )
            failure_rec["error"] = failure
            fw = failure.get("worker") if isinstance(failure, dict) else None
            failure_rec["failed_worker"] = fw
            failure_rec["failed_workers"] = [fw] if fw is not None else []
            # 收尾：对本轮触及的卡片发 rollback，把各自训练态恢复到开跑前快照。
            # 必须在返回失败回包之前完成，使调用方拿到失败响应时即可从两端
            # /v1/state 查到与开跑前逐向量一致的残量。
            ctrl = await _rollback_attempts(_client(), attempted, round_id)
            failure_rec["control_messages"] = ctrl
            failure_rec["bytes_control"] = sum(int(e.get("body_bytes", 0)) for e in ctrl)
            failure_rec["bytes_total"] = actual_bytes + failure_rec["bytes_control"]
            state.total_control_bytes += failure_rec["bytes_control"]
            # 上限主口径仍是梯度正文（预检/等额提交都基于它）；这里把本轮
            # 收尾（回滚控制交换）正文也并入同一本账，给出全正文合计判定。
            if isinstance(failure_rec.get("cap_check"), dict):
                failure_rec["cap_check"].update({
                    "control_bytes": failure_rec["bytes_control"],
                    "total_bytes_incl_control": failure_rec["bytes_total"],
                    "total_within_cap": failure_rec["bytes_total"] <= cap,
                })
            failure_rec["rollback"] = {
                "targets": attempted,
                "restored_workers": [
                    e["worker"] for e in ctrl if e.get("restored") is True
                ],
                "not_restored_workers": [
                    e["worker"] for e in ctrl if e.get("restored") is False
                ],
            }
            if fw is not None:
                failure_rec["message"] = (
                    f"第 {round_id} 轮未提交：卡 {fw}（worker{fw}）梯度链路失联或拒绝"
                    f"（{failure.get('type', 'round_failed')}，HTTP "
                    f"{failure.get('http_status')}）；步号/权重/入选项照旧，"
                    f"两端残量已回滚到开跑前。恢复卡 {fw} 链路后可用原上限 {cap} B 立即重试。"
                )
            else:
                failure_rec["message"] = (
                    f"第 {round_id} 轮未完成（{failure.get('type', 'round_failed')}）；"
                    "协调端状态与两端残量均保持开跑前。排除故障后用相同配置重试即可。"
                )
            failure_rec["note"] = (
                "本轮未完成：协调端未提交步号/权重/入选项；失败轮的卡片侧训练态"
                "（残量/ack 水位/候选缓存）已通过 /v1/control/rollback 恢复到开跑前，"
                "失败回包中的 messages 为按实际正文记录的梯度台账（含失联回包）。"
            )
            state.history.append(failure_rec)
            return failure_rec

        try:
            # 1) 构造两个查询帧（含上一已提交轮的入选维表作为残量 ack）
            ack_round = round_id - 1 if round_id > 0 else ACK_NONE
            query_bytes: dict[int, bytes] = {}
            for i in (0, 1):
                query_bytes[i] = encode_query(
                    round_id=round_id,
                    ack_round=ack_round,
                    k=k,
                    dims=DIMS,
                    weights=state.w,
                    ack_dims=state.last_ack[i],
                )

            # 2) 整轮字节预算预检：查询尺寸 + 确定的本地 Top-m 回报尺寸
            m = local_item_count(k, DIMS)
            planned = sum(len(query_bytes[i]) + report_size(m) for i in (0, 1))
            rec["bytes_planned"] = planned
            rec["cap_check"] = _cap_check(planned, 0)

            if planned > cap:
                rec["reason"] = "quota_exceeded"
                rec["failed_worker"] = None
                rec["failed_workers"] = []
                rec["cap_check"] = _cap_check(planned, 0)
                rec["error"] = {
                    "type": "quota_exceeded",
                    "planned_bytes": planned,
                    "cap_bytes": cap,
                    "required_bytes": planned,
                    "note": "整轮 2 查询+2 回报的确定性正文预算超过上限；本轮未发送任何梯度消息。",
                }
                rec["message"] = (
                    f"第 {round_id} 轮因配额不足拒绝：预检需要 {planned} B > 上限 {cap} B；"
                    "未发送任何梯度消息，步号/权重/残量均不变。"
                )
                state.history.append(rec)
                return rec

            # 3) 逐端交换并记账（先卡0后卡1，便于失败时定位与对账）
            client = _client()
            reports: dict[int, Any] = {}
            actual = 0
            failure: dict[str, Any] | None = None
            attempted: list[int] = []

            for i in (0, 1):
                attempted.append(i)
                report, err, ledger, added, _served = await _exchange_one(
                    client, i, query_bytes[i], round_id
                )
                rec["messages"].extend(ledger)
                actual += added
                if err is not None:
                    failure = err
                    break
                reports[i] = report

            rec["bytes_actual"] = actual
            rec["bytes_total"] = actual
            rec["cap_check"] = _cap_check(planned, actual)
            state.total_comm_bytes += actual

            if failure is not None:
                return await _finalize_failure(rec, failure, attempted, actual)

            # 4) 防御性实际超额检查（正常编解码下 actual==planned；边界为 > cap）
            if actual > cap:
                cap_err = {
                    "type": "cap_violation", "actual_bytes": actual, "cap_bytes": cap,
                    "note": "两端回报均合法但实际正文超过上限；本轮不提交并回滚卡片态。",
                }
                return await _finalize_failure(rec, cap_err, attempted, actual)

            # 5) 两端候选并集上的全局 Top-K（严格等价于对 128 个坐标全排序）
            selected = merge_global_topk(
                [(i, reports[i].items) for i in (0, 1)], k
            )

            # 6) 未选项按零计算两端平均梯度，更新参数
            g_bar = np.zeros(DIMS, dtype=np.float64)
            for sel in selected:
                g_bar[sel.dim] += sel.value
            g_bar /= float(WORKER_COUNT)
            w_old = state.w
            w_new = w_old - lr * g_bar

            # 7) 原子提交（至此才改协调端状态）
            state.w = w_new
            state.step = round_id + 1
            state.last_selection = [s.to_dict() for s in selected]
            state.last_ack = {
                0: sorted(s.dim for s in selected if s.worker == 0),
                1: sorted(s.dim for s in selected if s.worker == 1),
            }
            state.last_loss = {"worker0": reports[0].loss, "worker1": reports[1].loss}

            rec["status"] = "committed"
            rec["reason"] = None
            rec["step_after"] = state.step
            rec["bytes_actual"] = actual
            rec["bytes_control"] = 0
            rec["bytes_total"] = actual
            rec["failed_worker"] = None
            rec["failed_workers"] = []
            rec["selected"] = state.last_selection
            rec["loss"] = state.last_loss
            rec["message"] = (
                f"第 {round_id} 轮已提交：step {round_id} -> {state.step}，"
                f"梯度正文实际 {actual} B（上限 {cap} B，cap_check={rec['cap_check']['actual_within_cap']}）。"
            )
            rec["update"] = {
                "learning_rate": lr,
                "gradient_average_nonzero_coords": int(np.count_nonzero(g_bar)),
                "weight_norm_before": float(np.linalg.norm(w_old)),
                "weight_norm_after": float(np.linalg.norm(w_new)),
                "update_norm": float(np.linalg.norm(lr * g_bar)),
            }
            state.history.append(rec)
            return rec
        finally:
            state.busy = False
