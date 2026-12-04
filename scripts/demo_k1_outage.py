#!/usr/bin/env python3
"""K=1 / 上限 1120 B / 卡1 失联 → 1123 B 台账与残量原子性 · 端到端演示。

本脚本按任务给定的 /docs 操作顺序完整复现并逐项断言修复后的行为：

  1. 配置 K=1，先成功训练一轮（首轮无 ack，整轮正文 1118 B，全局选中 (0,7)）；
  2. 把字节上限设为 1120 B —— 恰好等于下一轮（ack 计数 [1,0]）的确定性估算
     1120 B；两端在线时“额度==估算”必须允许提交；
  3. 模拟卡 1（worker1）梯度失联；
  4. 下一轮（round_id=1）台账按实际正文记录为 1123 B
     = 卡0 查询 532（含 1 个 ack 维）+ 卡0 回报 29
       + 卡1 查询 530 + 卡1 503 紧凑错误回包 32；
  5. 失败回包指出失联卡=1；步号/权重照旧；失败收尾回滚后，两端
     GET /v1/state 的残量与开跑前逐向量一致（修复前卡0 残量会提前变成
     范数 40.617…）；
  6. 恢复卡1 后用原上限 1120 B 立即重试 → committed（1120 B），
     入选项 (0,48) 与权重与“从未断链”的进程内参考路径完全一致。

用法：
  # 本机 scripts/run_local.sh（端口 8000 / 8011 / 8012，默认）
  python scripts/demo_k1_outage.py
  # Docker Compose 宿主映射端口（8000 / 8001 / 8002）
  python scripts/demo_k1_outage.py --base-url http://localhost:8000 \
      --worker0-url http://localhost:8001 --worker1-url http://localhost:8002
  # Compose 自测容器网络内
  python scripts/demo_k1_outage.py --base-url http://coordinator:8000 \
      --worker0-url http://worker0:8000 --worker1-url http://worker1:8000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 与 app/worker.py 失联分支的紧凑 JSON 错误体严格一致
LINK_DOWN_BODY = b'{"error":"link_down","worker":1}'
EXPECTED_ROUND0_BYTES = 1118
EXPECTED_ROUND1_PLANNED = 1120
EXPECTED_FAILURE_BYTES = 1123
EXPECTED_RETRY_BYTES = 1120


def _wait(url: str, timeout: float = 40.0) -> None:
    import time

    deadline = time.time() + timeout
    last = ""
    while time.time() < deadline:
        try:
            r = httpx.get(f"{url}/health", timeout=3.0)
            if r.status_code == 200:
                return
            last = f"HTTP {r.status_code}"
        except httpx.HTTPError as exc:
            last = type(exc).__name__
        time.sleep(0.5)
    raise RuntimeError(f"等待 {url}/health 超时：{last}")


def _reference_uninterrupted() -> tuple[list[tuple[int, int, float]], list[float]]:
    """用同一份 app.core 状态机计算“从干净状态 K=1 不断链跑两轮”的参考结果。"""
    import numpy as np

    from app.core import (
        ACK_NONE,
        DIMS,
        WorkerCompressor,
        decode_query,
        encode_query,
        make_shard,
        make_true_weights,
        merge_global_topk,
    )

    true_w = make_true_weights()
    comps = [
        WorkerCompressor(i, *make_shard(i, dims=DIMS, true_w=true_w), dims=DIMS)
        for i in (0, 1)
    ]
    w = np.zeros(DIMS, dtype=np.float64)
    last_ack = {0: [], 1: []}
    selections: list[tuple[int, int, float]] = []
    for rnd in range(2):
        ack_round = rnd - 1 if rnd > 0 else ACK_NONE
        reports: dict[int, list[tuple[int, float]]] = {}
        for i in (0, 1):
            q = encode_query(
                round_id=rnd, ack_round=ack_round, k=1, dims=DIMS,
                weights=w, ack_dims=last_ack[i],
            )
            qf = decode_query(q)
            items, _loss, _cand = comps[i].serve_query(
                round_id=qf.round_id, ack_round=qf.ack_round,
                ack_dims=qf.ack_dims, k=1, weights=qf.weights,
            )
            reports[i] = items
        sel = merge_global_topk([(i, reports[i]) for i in (0, 1)], 1)
        s0 = sel[0]
        selections.append((s0.worker, s0.dim, float(s0.value)))
        g_bar = np.zeros(DIMS)
        for s in sel:
            g_bar[s.dim] += s.value
        w = w - 0.02 * (g_bar / 2.0)
        last_ack = {
            0: sorted(s.dim for s in sel if s.worker == 0),
            1: sorted(s.dim for s in sel if s.worker == 1),
        }
    return selections, w.tolist()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--worker0-url", default="http://127.0.0.1:8011")
    ap.add_argument("--worker1-url", default="http://127.0.0.1:8012")
    args = ap.parse_args()
    coord = args.base_url.rstrip("/")
    wurls = [args.worker0_url.rstrip("/"), args.worker1_url.rstrip("/")]

    passed = 0
    failed = 0

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal passed, failed
        if cond:
            passed += 1
            print(f"  ✅ {name}" + (f" — {detail}" if detail else ""))
        else:
            failed += 1
            print(f"  ❌ {name}" + (f" — {detail}" if detail else ""))

    print("=" * 84)
    print("K=1 · cap=1120B · 卡1 失联/恢复 端到端演示（修复 POST /v1/round）")
    print(f"协调端 {coord} | worker0 {wurls[0]} | worker1 {wurls[1]}")
    print("=" * 84)

    for u in [coord, *wurls]:
        _wait(u)
    docs = httpx.get(f"{coord}/docs", timeout=5)
    check("GET /docs 可访问", docs.status_code == 200, f"status={docs.status_code}")

    with httpx.Client(timeout=30) as h:
        # 0) 干净起点
        h.post(f"{coord}/v1/control/reset", json={})

        # 1) K=1，先成功训练一轮（用宽松上限 1250）
        cfg = h.post(f"{coord}/v1/config", json={"k": 1, "max_payload_bytes": 1250}).json()
        check("配置 K=1", cfg["config"]["k"] == 1)
        r0 = h.post(f"{coord}/v1/round").json()
        sel0 = [(s["worker"], s["dim"]) for s in r0.get("selected", [])]
        print(f"\n[第 0 轮] status={r0['status']} bytes={r0.get('bytes_actual')} "
              f"selected={[(s['worker'], s['dim'], round(s['value'], 6)) for s in r0.get('selected', [])]}")
        check("第 0 轮 committed", r0["status"] == "committed", r0.get("reason"))
        check("第 0 轮实际正文 = 1118 B", r0.get("bytes_actual") == EXPECTED_ROUND0_BYTES,
              f"actual={r0.get('bytes_actual')}")
        check("第 0 轮全局唯一入选项 = (卡0, 维7)", sel0 == [(0, 7)], f"selected={sel0}")

        st_after_r0 = h.get(f"{coord}/v1/state").json()
        w_after_r0 = st_after_r0["weights"]
        check("第 0 轮后 step=1", st_after_r0["step"] == 1)
        check("协调端 ack = {'0':[7], '1':[]}",
              st_after_r0["ack_dims_next_query"] == {"0": [7], "1": []},
              str(st_after_r0["ack_dims_next_query"]))

        # 2) 上限设为 1120（恰好等于下一轮估算）
        cfg2 = h.post(f"{coord}/v1/config", json={"k": 1, "max_payload_bytes": 1120}).json()
        planned_next = cfg2["estimate"]["sparse_round_bytes_planned"]
        print(f"\n[配置] K=1 cap=1120；下一轮估算 planned={planned_next} B "
              f"(q0={cfg2['estimate']['query_bytes_worker0']}, "
              f"q1={cfg2['estimate']['query_bytes_worker1']}, "
              f"report={cfg2['estimate']['report_bytes_worker0']})")
        check("cap=1120 恰好等于下一轮现有估算 1120", planned_next == EXPECTED_ROUND1_PLANNED,
              f"planned={planned_next}")
        check("配置生效 max_payload_bytes=1120", cfg2["config"]["max_payload_bytes"] == 1120)

        # 3) 开跑前残量快照（两端）
        pre_res = [h.get(f"{wurls[i]}/v1/state").json()["residual"] for i in (0, 1)]
        pre_norm = [sum(x * x for x in v) ** 0.5 for v in pre_res]
        print(f"[开跑前] 两端残量范数: worker0={pre_norm[0]:.12f} worker1={pre_norm[1]:.12f}")

        # 4) 模拟卡 1 失联
        disc = h.post(f"{coord}/v1/control/disconnect", json={"worker": 1}).json()
        check("下发卡1失联成功", disc.get("ok") is True, str(disc)[:120])
        ws1_down = h.get(f"{wurls[1]}/v1/state").json()
        check("卡1 /v1/state offline=true", ws1_down["offline"] is True)

        # 5) 下一轮（失败场景）
        fr = h.post(f"{coord}/v1/round").json()
        msg_tuples = [(m["worker"], m["kind"], m["body_bytes"], m.get("http_status"))
                      for m in fr.get("messages", [])]
        msg_sum = sum(m["body_bytes"] for m in fr.get("messages", []))
        print(f"\n[失联轮] status={fr.get('status')} reason={fr.get('reason')} "
              f"planned={fr.get('bytes_planned')} actual={fr.get('bytes_actual')}")
        print(f"  台账: {msg_tuples}")
        print(f"  cap_check: {fr.get('cap_check')}")
        print(f"  rollback: {fr.get('rollback')}")
        print(f"  message: {fr.get('message')}")

        check("失联轮 status=failed", fr.get("status") == "failed")
        check("失联轮 reason=worker_unreachable", fr.get("reason") == "worker_unreachable",
              fr.get("reason"))
        check("回包顶层 failed_worker=1 指出失联卡", fr.get("failed_worker") == 1,
              f"failed_worker={fr.get('failed_worker')} failed_workers={fr.get('failed_workers')}")
        check("回包 error.worker=1", (fr.get("error") or {}).get("worker") == 1)
        check("planned=1120（等额预检放行）", fr.get("bytes_planned") == 1120)
        check("台账按实际正文合计 bytes_actual=1123", fr.get("bytes_actual") == EXPECTED_FAILURE_BYTES,
              f"actual={fr.get('bytes_actual')}")
        check("messages 正文之和 == bytes_actual == 1123", msg_sum == EXPECTED_FAILURE_BYTES,
              f"sum={msg_sum}")
        check("台账包含卡1 的 32 B 失联回包(503)",
              any(m["worker"] == 1 and m["kind"] == "report" and m["body_bytes"] == len(LINK_DOWN_BODY)
                  and m.get("http_status") == 503 for m in fr["messages"]),
              f"expected error body {len(LINK_DOWN_BODY)}B")
        check("台账顺序/尺寸为 532/29/530/32",
              msg_tuples == [(0, "query", 532, 200), (0, "report", 29, 200),
                             (1, "query", 530, 503), (1, "report", 32, 503)],
              str(msg_tuples))
        cc = fr.get("cap_check") or {}
        check("cap_check 记录实际 1123 > cap 1120（overage=3，错误回包计入）",
              cc.get("actual_bytes") == 1123 and cc.get("actual_within_cap") is False
              and cc.get("overage_bytes") == 3 and cc.get("planned_within_cap") is True,
              str(cc))
        ctrl_bytes = fr.get("bytes_control", 0)
        check("收尾回滚正文单列并并入全正文合计（1123 + control）",
              fr.get("bytes_total") == 1123 + ctrl_bytes
              and cc.get("control_bytes") == ctrl_bytes
              and cc.get("total_bytes_incl_control") == fr.get("bytes_total")
              and cc.get("total_within_cap") is False,
              f"control={ctrl_bytes} total={fr.get('bytes_total')}")
        rb = fr.get("rollback") or {}
        check("失败收尾已回滚卡0（restored_workers 含 0）", 0 in (rb.get("restored_workers") or []),
              str(rb))
        check("卡1 未产生本轮快照（not_restored 含 1，安全 no-op）",
              1 in (rb.get("not_restored_workers") or []), str(rb))

        # 6) 协调端步号/权重照旧
        after = h.get(f"{coord}/v1/state").json()
        check("失败后步号照旧 = 1", after["step"] == 1, f"step={after['step']}")
        check("失败后权重与第 0 轮后逐维一致",
              all(abs(a - b) < 1e-15 for a, b in zip(after["weights"], w_after_r0)))
        check("失败后 selected_last 仍是第 0 轮的 (0,7)",
              [(s["worker"], s["dim"]) for s in after["selected_last"]] == [(0, 7)])

        # 7) 关键验收：失败回包到手后，两端都能查到开跑前的残量
        post_res = [h.get(f"{wurls[i]}/v1/state").json()["residual"] for i in (0, 1)]
        post_norm = [sum(x * x for x in v) ** 0.5 for v in post_res]
        print(f"[失败后] 两端残量范数: worker0={post_norm[0]:.12f} worker1={post_norm[1]:.12f}")
        check("卡0 残量恢复到开跑前（逐向量一致；修复前范数=40.617…）",
              len(post_res[0]) == len(pre_res[0])
              and all(abs(a - b) < 1e-12 for a, b in zip(post_res[0], pre_res[0])),
              f"pre_norm={pre_norm[0]:.6f} post_norm={post_norm[0]:.6f}")
        check("卡1 残量保持开跑前（逐向量一致）",
              all(abs(a - b) < 1e-12 for a, b in zip(post_res[1], pre_res[1])),
              f"pre_norm={pre_norm[1]:.6f} post_norm={post_norm[1]:.6f}")

        # 8) 恢复链路，原额度立即重试
        recn = h.post(f"{coord}/v1/control/reconnect", json={"worker": 1}).json()
        check("卡1 恢复链路", recn.get("ok") is True and recn.get("link") == "up")
        ws1_up = h.get(f"{wurls[1]}/v1/state").json()
        check("卡1 offline=false", ws1_up["offline"] is False)

        retry = h.post(f"{coord}/v1/round").json()
        retry_pairs = [(s["worker"], s["dim"], round(s["value"], 10))
                       for s in retry.get("selected", [])]
        print(f"\n[恢复后重试] status={retry.get('status')} bytes={retry.get('bytes_actual')} "
              f"selected={retry_pairs}")
        check("原上限 1120 重试 committed", retry.get("status") == "committed",
              f"{retry.get('status')}/{retry.get('reason')}")
        check("重试轮实际正文 = 1120 B（等额可提交）", retry.get("bytes_actual") == EXPECTED_RETRY_BYTES,
              f"actual={retry.get('bytes_actual')}")
        st_retry = h.get(f"{coord}/v1/state").json()
        check("重试后步号 1 -> 2", st_retry["step"] == 2, f"step={st_retry['step']}")

        # 9) 与未断链参考路径逐项一致
        ref_sel, ref_w = _reference_uninterrupted()
        got_sel = [(s["worker"], s["dim"], float(s["value"])) for s in retry.get("selected", [])]
        check("重试入选项与未断链参考一致 (0,48,25.90875144)",
              len(got_sel) == 1 and got_sel[0][0] == ref_sel[1][0]
              and got_sel[0][1] == ref_sel[1][1]
              and abs(got_sel[0][2] - ref_sel[1][2]) < 1e-9,
              f"got={got_sel} ref_round1={ref_sel[1]}")
        check("重试后权重与未断链两轮参考逐维一致",
              all(abs(a - b) < 1e-9 for a, b in zip(st_retry["weights"], ref_w)),
              f"maxdiff={max(abs(a-b) for a,b in zip(st_retry['weights'], ref_w)):.2e}")
        for i, expect_norm in ((0, 40.6170438045), (1, 3.0902811179)):
            ws = h.get(f"{wurls[i]}/v1/state").json()
            check(f"卡{i} 重试后残量按原规则推进（范数≈{expect_norm}）",
                  abs(ws["residual_norm"] - expect_norm) < 1e-6,
                  f"norm={ws['residual_norm']:.10f} applied_ack={ws['applied_ack_round']}")

    print("\n" + "=" * 84)
    print(f"演示结果：{passed} 通过 / {failed} 失败")
    if failed == 0:
        print("DEMO SCENARIO PASSED ✅  断链→1123B 台账→残量原子性→恢复重试等价，全部符合预期。")
        return 0
    print("DEMO SCENARIO FAILED ❌")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
