# 双端 Top-K 稀疏梯度 · 高维传感器标定训练系统

两张“卡”（两个独立 FastAPI + NumPy 进程，Docker Compose 中为 `worker0` / `worker1`
两个容器）各持 **256 条等量的 64 维线性回归样本**，由一个协调端
（`coordinator`）在有限卡间带宽下合训一个 64 维标定权重。每轮在两端全部
`2 × 64 = 128` 个坐标中选绝对值最大的全局 **K** 项（同值按**进程号 → 维号**
排序），未选项按零参与两端平均梯度；每端把未入选分量作为**残量**累积到下一轮；
梯度查询与回报的**实际正文字节**全部计入用户在 `/docs` 填写的通信净荷上限，
超额或一端失联时整轮不提交，步号 / 权重 / 残量全部照旧。

> 结论先行（本机实测，K=4）：单轮稀疏交换实际正文 **1178 B（首轮）/ 1186 B
> （稳态）**，而两端完整梯度回报基线为 **1318 B**；推荐上限 **1250 B < 1318 B**
> 即可完成更新。端到端自测 **242 项断言全部通过**，核心单测 **7/7 通过**；
> 连续 12 轮平均损失 **84.73 → 36.99**；失败 → 重试路径逐项验证通过。
>
> **专项修复（K=1 / cap=1120 B / 卡1 失联）**：K=1 首轮 **1118 B** 选中
> `(0,7)`；上限恰设为下一轮估算 **1120 B**（等额在线可提交）；断卡1 后失败轮
> 台账按实际正文记为 **1123 B**（`532+29+530+32`，含 32 B 失联回包），回包
> 指出卡 1；修复后失败回包到手时两端残量与开跑前逐向量一致（此前卡0 残量会
> 因搭车 ack 被提前推进到范数 40.617）；恢复后用原额度重试，选中 `(0,48)`
> 与权重和未断链路径**逐维相同（最大差 0）**。专项演示脚本
> `scripts/demo_k1_outage.py` **38/38 通过**；Compose 一键演示：
> `docker compose --profile demo up --build`（或
> `docker compose --profile demo run --rm demo`）。修复原理与实测见
> 第 1 节「专项演练」与 [3.5 节](#35-失败语义事务原子性与故障演练)。

---

## 1. 快速开始（Docker Compose，标准交付方式）

```bash
# 在仓库根目录
docker compose up --build -d

# 等待三个服务健康（约 10~20 秒）
docker compose ps

# 协调端交互式文档（在 /docs 里填 K 与字节上限）
open http://localhost:8000/docs
# 卡片端直连文档（调试/看残量）：
#   worker0 -> http://localhost:8001/docs
#   worker1 -> http://localhost:8002/docs

# 一键端到端自测（在 Compose 网络内跑 scripts/selftest.py）
docker compose --profile test run --rm selftest
```

端口映射：

| 服务 | 容器内端口 | 宿主端口 | 角色 |
|---|---|---|---|
| `coordinator` | 8000 | **8000** | 协调端：`/docs`、配置、轮次编排、状态查询、故障注入 |
| `worker0` | 8000 | **8001** | 卡 0 进程：样本分片 0 + 本端残量 |
| `worker1` | 8000 | **8002** | 卡 1 进程：样本分片 1 + 本端残量 |

停止：`docker compose down`。

### 在 /docs 里完成 K=4 的一次更新

1. 打开 `http://localhost:8000/docs` → `POST /v1/config` → **Try it out**，
   请求体填（页面已带默认值 `k=4`、`max_payload_bytes=1250`，可直接 Execute）：

   ```json
   { "k": 4, "max_payload_bytes": 1250 }
   ```

   返回里同时给出下一轮精确预算与完整梯度基线：
   `sparse_round_bytes_planned=1178`、`sparse_round_bytes_steady=1186`、
   `full_gradient_report_bytes_both=1318`。

2. 调用 `POST /v1/round` 执行一轮。返回 `status="committed"`，
   含 `selected`（4 个全局入选项及 rank）、每条消息的 `body_bytes`、
   `bytes_actual`、两端损失与更新范数。

3. 调 `GET /v1/state` 查看 `step`（已变为 1）、`weights`（64 维新权重）、
   `selected_last`；调 `GET /v1/rounds` 看逐轮台账。

4. 故障演练：`POST /v1/control/disconnect`，body `{"worker": 1}`；
   再 `POST /v1/round` → `status="failed", reason="worker_unreachable"`，
   `GET /v1/state` 可见 `step`/`weights` 未变；`POST /v1/control/reconnect`
   `{"worker": 1}` 后再次 `POST /v1/round` 即成功（失败后再试）。

等价 curl：

```bash
curl -s -X POST localhost:8000/v1/config -H 'Content-Type: application/json' \
  -d '{"k":4,"max_payload_bytes":1250}'
curl -s -X POST localhost:8000/v1/round | python -m json.tool
curl -s localhost:8000/v1/state | python -m json.tool
curl -s -X POST localhost:8000/v1/control/disconnect -H 'Content-Type: application/json' -d '{"worker":1}'
curl -s -X POST localhost:8000/v1/control/reconnect  -H 'Content-Type: application/json' -d '{"worker":1}'
```

### 专项演练：K=1 → cap=1120 → 卡1 失联（1123 B）→ 恢复重试等价

这是本次修复覆盖的精确场景，可完全在 `/docs` 上点出来，也可用一键脚本/Compose profile：

```bash
# 方式 A：Compose 内运行专项演示容器（自动建栈/等待健康/断言/退出码）
docker compose --profile demo up --build            # 演示完可用 docker compose down
# 或复用已启动的栈，只跑演示容器：
docker compose --profile demo run --rm demo

# 方式 B：栈已按第 1 节启动（宿主端口 8000/8001/8002）
python scripts/demo_k1_outage.py \
  --base-url http://localhost:8000 \
  --worker0-url http://localhost:8001 --worker1-url http://localhost:8002

# 方式 C：无 Docker 时 scripts/run_local.sh 的本地端口（8000/8011/8012）
python scripts/demo_k1_outage.py
```

在 `/docs` 的手工等价操作与实测数字（修复后）：

1. `POST /v1/control/reset` 后 `POST /v1/config` 填 `{"k":1,"max_payload_bytes":1250}`，
   再 `POST /v1/round`：`status=committed`、`bytes_actual=1118`、唯一入选
   `(worker=0,dim=7,value=13.852857)`；`GET /v1/state` 见 `step=1`、
   `ack_dims_next_query={"0":[7],"1":[]}`（两端残量此时仍为 0，ack 搭下轮查询）。
2. `POST /v1/config` 改填 `{"k":1,"max_payload_bytes":1120}`：返回
   `sparse_round_bytes_planned=1120`（卡0 查询因带 1 个 ack 维为 532 B，
   卡1 查询 530 B，两条 K=1 回报各 29 B）——**上限恰好等于现有估算，两端在线时照常提交**。
3. `POST /v1/control/disconnect` body `{"worker":1}`；分别 `GET`
   `http://localhost:8001/v1/state` 与 `http://localhost:8002/v1/state` 记录
   开跑前残量（本场景均为零向量）。
4. `POST /v1/round`：`status="failed"`、`reason="worker_unreachable"`、
   **`failed_worker=1`（`error.worker` 同为 1）**；台账
   `messages=[(0,query,532,200),(0,report,29,200),(1,query,530,503),(1,report,32,503)]`，
   **`bytes_actual=1123`**（32 B 是卡1 失联分支的紧凑 JSON 回包
   `{"error":"link_down","worker":1}`，与正常 29 B 回报帧相差 3 B）；
   `cap_check` 记录 `planned=1120≤cap`、`actual=1123>cap`、`overage_bytes=3`。
5. 失败回包返回后立刻再查两端 `/v1/state`：**两端残量与第 3 步开跑前逐向量一致**
   （卡0 不再像修复前那样被搭车 ack 提前推进到残量范数 40.6170）；协调端
   `step=1`、权重仍只有 `w[7]=-0.13852857`。轮次记录的 `rollback` 显示
   卡0 `restored_workers=[0]`，卡1 因 503 未产生本轮快照而安全 `not_restored=[1]`。
6. `POST /v1/control/reconnect` `{"worker":1}` 后**不改动上限**直接
   `POST /v1/round`：`committed`、`bytes_actual=1120`、选中 `(0,48,25.90875144)`、
   `step=2`；权重与“全程不断链”的同协议参考两轮结果**逐维相同（最大差 0）**；
   卡0/卡1 残量范数按原规则推进到 40.6170438045 / 3.0902811179。

---

## 2. 无 Docker 时的本地三进程实测方式

本仓库的实测是在一台没有 Docker 守护进程的 Debian 12 沙箱里完成的，
因此提供了等价的本机进程启动脚本（使用 Python 3.11 + 虚拟环境）：

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
bash scripts/run_local.sh          # 起 coordinator:8000 / worker0:8011 / worker1:8012
python scripts/selftest.py         # 默认即指向上述端口
bash scripts/stop_local.sh         # 停止
# 单元测试（协议/选择/残量）
python tests/test_core.py          # 或 pytest -q tests
```

`scripts/selftest.py` 也支持参数指向任意地址（Compose 自测容器即用
`--base-url http://coordinator:8000 --worker0-url http://worker0:8000 ...`）。

---

## 3. 实现说明

### 3.1 进程与信任边界

- **协调端 `app/coordinator.py`**：唯一持有全局权重 `w`、步号 `step`、
  K/上限配置与逐轮台账。它**不导入、不接触任何样本数据**，所有梯度信息
  只能来自 worker 的 HTTP 消息（符合“协调端只能从进程消息得到梯度”）。
- **卡片端 `app/worker.py`**：每个进程启动时用固定种子生成自己的 256×64
  分片（`app/core.py:make_shard`），持有本端残量 `r_i` 与最近一轮候选缓存。
  梯度端点只接收二进制帧、做纯计算；残量推进只发生在对**已提交轮**的
  ack 应用时（见 3.4）。
- 协调端与 worker 之间的梯度交换用**小端紧凑二进制帧**
  （`application/octet-stream`），控制面与状态查询用 JSON。

### 3.2 数据与“首轮梯度量级明显不同”

- 真实标定系数 `w*` 由种子 `20241204` 生成（64 维，第 0/16/32/48 通道
  加强），两端共用同一个 `w*`，样本数严格相等（各 256）。
- 两端激励尺度不同：卡 0 `scale=2.2`（高增益/强激励工位），卡 1
  `scale=0.55`（低增益/弱激励），噪声按尺度比例配置。这模拟两张卡/两个
  标定工位工况差异，也正是“必须做跨两端全局 Top-K、而不是每端均分 K”的原因。
- 损失 `L_i(w)=1/(2n)||X_i w-y_i||²`，梯度 `g_i(w)=X_i^T(X_i w-y_i)/n`
  （均值口径；两端 n 相等，故协调端 `/2` 平均即等权合并口径的稀疏近似）。
- 实测零权重首轮：`||g_0||=42.91`、`||g_1||=3.09`，**比值 13.89**；
  两端损失分别为 158.05 / 11.41。

### 3.3 协议帧与精确字节账

所有“梯度查询/回报”正文都按实际线上 body 长度记账（不计 HTTP 头）：

| 帧 | 方向 | 布局（小端，无填充） | K=4 尺寸 |
|---|---|---|---|
| `GCQ1` 查询 | coord→worker | magic(4)+round_id u32+ack_round u32+k u16+dims u16+ack_count u16 = 18 B 头；+64×f64 权重 512 B；+ack 维表 2·a B | 首轮 a=0：**530 B/端**；稳态 a 之和=K |
| `GCR1` 回报 | worker→coord | magic(4)+round_id u32+worker u8+count u16+loss f64 = 19 B 头；+每条 `dim u16 + value f64` = 10 B | K=4 每端 4 条：**59 B/端**；满 64 条：659 B/端 |

K=4 一轮 4 个正文的合计：

- 首轮（无 ack）：`2×530 + 2×59 = ` **1178 B**
- 稳态（上一轮共 4 个入选维以 ack 回带，查询合计多 `2×4=8 B`）：**1186 B**
- 对照基线“传输两端完整梯度”（同样的 GCR1 帧、每端 64 条）：
  `2×659 = ` **1318 B**；若把查询权重也算进朴素全量交换则为 **2378 B**。

**配额执行**：每轮开始用与编解码同一个尺寸函数做确定性预检
（`round_byte_estimate` / `query_size` / `report_size`），
`planned > cap` 时直接记 `quota_exceeded` 失败、**一个字节都不发**
（自测用 cap=100 验证 worker 接收计数保持 0）。执行期每条消息后累加
`len(请求正文)+len(响应正文)` 写入轮次记录的 `messages[].body_bytes`；
**所有实际正文都进台账与 cap 判定**——包括一端失联时 503 的紧凑 JSON
错误回包（固定 32 B：`{"error":"link_down","worker":i}`），而不仅是合法
GCR1 回报；轮次记录新增 `cap_check`（`planned/actual/cap/overage` 与
边界规则 `bytes > cap` 才超额，**等额允许提交**）。成功路径还有
`actual > cap` 的防御性检查。因此不存在超额发送或漏记：K=1、上一轮 ack
计数 `[1,0]` 时估算恰为 **1120 B**，cap=1120 两端在线可提交；同一状态下
卡1 失联的失败轮实际台账为 **1123 B**（错误回包 32 B 比 1 条 K=1 回报帧
29 B 多 3 B），如实记为 `actual_within_cap=false, overage_bytes=3`，但轮次
主原因仍是 `worker_unreachable` 并指明失联卡。失败收尾的回滚控制交换
（`/v1/control/rollback`）正文记入单独的 `control_messages` /
`bytes_control` / `bytes_total`，不改变梯度净荷 cap 的口径（cap 始终只约束
GCQ1/GCR1 及错误回包等梯度正文），但同样逐字节留痕。

### 3.4 全局 Top-K、tie-break 与残量递推

每轮流程（协调端 `POST /v1/round`，持有 asyncio 锁串行化）：

1. 协调端取当前 `w`、`step`（本轮 round_id）与上一已提交轮的
   每端入选维表 `ack`，向两端发 GCQ1 查询。
2. worker 先幂等应用上一轮 ack（见下），计算 `g_i(w)` 与候选
   `c_i = g_i + r_i`，返回**本端本地 Top-m**（`m=min(K,64)`）条目与本端损失。
3. 协调端合并两端候选，按 `(-|value|, worker_id, dim)` 排序取前 K，
   得到全局入选项（同值严格按进程号、维号升序）。
4. 稀疏平均更新：`ḡ[j] = (Σ_{入选且 dim=j 的端候选值}) / 2`
   （未入选的端坐标按 0），`w ← w − lr·ḡ`（默认 lr=0.02，可在 config 改）。
5. 两端回报均合法后才原子提交 `step += 1`、`w`、`selected_last`、
   新 ack；任一环节失败只追加 failed 记录，协调端状态不动。

**为什么每端只回本地 Top-K 仍然严格等于全局 Top-K**：任一进入全局前 K 的
`(i,j)`，在端 i 内部按同一顺序的排名不可能超过 K——否则端内就有 ≥K 个
排在它前面的条目，它在全局也不可能进前 K。单元测试用 300 组随机向量
（含大量 ±0.7 同值构造）证明“本地截断合并”与“对 128 个坐标暴力全排序”
结果逐对相同；端到端自测对**每一轮**都调 worker 的 `/v1/debug/candidate`
取完整候选做独立暴力比对，全部一致。

**残量递推**（`WorkerCompressor`）：每端维护 `r_i`，
`c_i^t = g_i^t + r_i^t`；本轮入选的 `(i,j)` 其整份候选值被发送，
`r_i^{t+1}[j] = 0`；未入选则 `r_i^{t+1}[j] = c_i^t[j]`（整份候选留到下轮）。
展开后一个长期未入选的坐标会累积各轮梯度，直到被全局选中时一次性发出，
压缩不丢梯度质量。为保证失败原子性，入选反馈不另开消息，而是**搭在下一轮
查询帧的 `ack_round/ack_dims` 字段**里：失败轮的 worker 处理是纯计算
（只缓存候选，不改残量）；ack 应用是按轮次的绝对值赋值且有
`applied_ack_round` 去重，失败重试同一轮时 ack 重放幂等，不会双重累积。

### 3.5 失败语义、事务原子性与故障演练

- **额度不足**：预检失败，不发消息，`step/w/selected/残量` 均不变
  （自测断言 worker 接收字节为 0）。预检边界是 `planned > cap`：
  `planned == cap`（如 K=1 带 `[1,0]` ack 时 1120 == cap 1120）允许提交。
- **一端失联**：`POST /v1/control/disconnect {"worker":i}` 把该 worker 的
  梯度端点切到 503（进程仍存活，可随时接通）；协调端按卡 0→卡 1 顺序
  交换并如实记录已发生的正文字节（例如卡 0 成功、卡 1 返回 32 B 紧凑错误体），
  然后整轮失败、不提交。轮次响应带 `status="failed"`、`reason="worker_unreachable"`、
  顶层 `failed_worker` / `failed_workers` 与 `error.worker`，三处都指出失联的卡。
- **失败轮的卡片态原子性（本次修复的核心）**：查询帧里搭车的是**上一已提交轮**
  的 ack，旧实现会在健康卡处理本轮查询时立即把该 ack 应用到残量——当失败发生在
  后交换的另一端时（典型：K=1 首轮选中卡0 维7 → 第二轮先交换卡0（带
  `ack=[7]`，查询 532 B）成功 → 卡1 503），卡0 的 `/v1/state` 残量已从开跑前
  的零向量提前变成 `c0^0` 清零维7 后的向量（范数 40.6170），违背“失败轮一切照旧”。
  修复后：`WorkerCompressor.serve_query` 入口先 `snapshot_attempt(round_id)`
  深拷贝残量、ack 水位、上一轮候选缓存等训练态；协调端在失败分支**返回失败回包
  之前**对本轮触及的两端统一调用 worker 新增的
  `POST /v1/control/rollback {"round":r}`（worker 端按轮号校验快照，轮号不匹配
  或无快照时安全返回 `restored=false`，例如 503 失联端），把健康卡恢复到开跑前
  快照。于是失败回包到手时，从两端 `GET /v1/state` 即可查到与开跑前逐向量一致的
  残量；协调端步号/权重/入选项本就不动。流量计数（`rx/tx/rounds_served`）反映
  真实线上正文，不回滚；回滚控制交换的正文记入 `control_messages`。
- **恢复后等价重试**：链路恢复后用**原上限**立即 `POST /v1/round`（round_id 仍是
  未推进的 `step`，ack 表也未变）。回滚把 ack 水位与候选缓存一并复原，重试查询
  重放同一 ack，`_apply_ack` 的按轮绝对值赋值 + `applied_ack_round` 去重保证
  结果与“从未断链”的同一轮完全一致。K=1 专项实测：失败轮 1123 B → 恢复重试
  1120 B committed，选中 `(0,48,25.9087514383)`、权重与进程内未断链参考两轮
  结果 `max|Δw|=0`，重试后两端残量范数 40.6170438045 / 3.0902811179 与参考相同。
- 既有故障自测仍全覆盖：
  - 第 0 轮断 worker1：步号 0、零权重、两端残量范数 0、失联端
    `rx_bytes=0/rounds_served=0`；恢复后重试成功且选择与暴力一致；
  - 训练到第 4 轮后断 worker0（此时残量范数已达 91.77/9.11，且上一轮 ack
    在途；断的是先交换的卡0，503 发生在 `serve_query` 之前）：失败前后两端残量
    范数逐字节相等，步号 4→4、权重不变；恢复重试后步号 4→5，选择/更新公式/
    字节账全部核对通过；
  - 新增 K=1/cap1120 场景（`scripts/selftest.py` 7c 节与
    `scripts/demo_k1_outage.py`）专门覆盖“先成功一轮造 ack、再断后交换的卡1、
    健康卡0 被回滚、恢复重试等价”这一旧实现会暴露的路径。
- 也可以用进程级方式演练：`docker compose stop worker1`（连接直接失败），
  再 `docker compose start worker1` 后重试。

### 3.6 可观测接口

- `GET /v1/state`：`step`、64 维 `weights`、`selected_last`（含 rank/worker/dim/value）、
  最近损失、`total_comm_bytes`（梯度正文累计）、`total_control_bytes`（回滚等控制
  正文累计）、成功/失败轮计数、下一轮将携带的 ack。
- `GET /v1/rounds?limit=`：每轮完整记录（计划/实际字节、4 条梯度正文台账
  `messages`、`control_messages` 收尾台账、`bytes_control/bytes_total`、
  `cap_check` 配额判定、`failed_worker/failed_workers`、入选项、损失、更新范数、
  失败原因与错误详情、回滚结果、时间戳）。
- `GET /v1/estimate?k=`：任意 K 的精确字节预算与完整梯度基线。
- `GET /v1/workers`：协调端探测两 worker 的可达性与 offline 标志。
- worker 侧 `GET /v1/state`：完整残量向量与范数、`rx_bytes/tx_bytes`、
  服务轮数、`applied_ack_round`、`offline`；`POST /v1/debug/candidate` 用给定权重
  纯计算 `g / r / c`（独立校验用，不改状态）；`POST /v1/control/rollback`
  按轮号把训练态恢复到该轮查询前快照（失败收尾用）。

---

## 4. 实测记录（2026-12-04，本沙箱）

环境：Debian 12 (Python 3.11.2)，NumPy 2.4.6 / FastAPI 0.165.1 /
Starlette 1.10.0 / Uvicorn 0.55.0 / httpx 0.29.0 / Pydantic 2.14.4；
12 核 / 15 GB。三进程以 `scripts/run_local.sh` 真实启动（与 Compose 相同的
uvicorn + 同一份 `app/` 代码）。

**单元测试**：`python tests/test_core.py` → **7/7 通过**
（帧往返与尺寸、tie-break、300 组选择等价、残量递推/清零/幂等、K=4 字节账、
**K=1/cap1120/1123 字节算术**、**事务快照回滚与同轮重放等价**）。

**端到端自测**：`python scripts/selftest.py` →
**`242 通过 / 0 失败`**（修复后于本机三进程栈复跑；脚本在任意干净栈上可重复
执行，开头自动 reset；新增 7c 节即 K=1/1120/1123 专项回归，含两端残量开跑前
逐向量比对与进程内未断链参考逐维权重比对）。覆盖：OpenAPI/docs 可达、配置
校验 422、配额拒绝且零发送、首轮量级比、每轮选择与暴力 Top-K 一致、权重更新
公式（误差 0）、字节台账三方对账（协调端记录 vs 两端 `rx/tx_bytes`）、
12 轮连续训练收敛、两类失联故障的原子性与恢复重试、**K=1 等额上限与
1123 B 失败台账/残量回滚/恢复等价**。

**专项演示脚本**：`python scripts/demo_k1_outage.py` →
**`38 通过 / 0 失败`**，输出即第 1 节步骤 1–6 的完整 transcript；
Compose 下用 `docker compose --profile demo run --rm demo` 运行同一脚本。

**修复后 K=1 专项实测轨迹（本机三进程，Python 3.11.2 + 同版本依赖）**：

| 步骤 | 结果 |
|---|---|
| K=1 第 0 轮 | committed，`bytes_actual=1118`，入选 `(0,7,13.8528566884)`，step 0→1 |
| 配置 cap=1120 | 下一轮估算 `sparse_round_bytes_planned=1120`（q0=532 含 1 ack、q1=530、r=29×2） |
| 断 worker1 后第 1 轮 | failed/`worker_unreachable`/`failed_worker=1`；台账 `532+29+530+32=1123`；`cap_check.overage=3` |
| 失败后两端残量 | worker0 范数 0.0（修复前为 40.6170438045）、worker1 0.0，与开跑前逐向量一致；coord step=1、`w[7]=-0.1385285669` 不变 |
| 回滚台账 | 卡0 `restored=true`（回滚响应残量范数 0），卡1 轮号不匹配 `restored=false` 安全 no-op；控制正文 2×133 B 入 `control_messages` |
| 恢复后原额度重试 | committed，`bytes_actual=1120`，入选 `(0,48,25.9087514383)`，step 1→2 |
| 与未断链参考比对 | 选择/取值相同；64 维权重 `max|Δw|=0.00e+00`；重试后残量范数 w0=40.6170438045、w1=3.0902811179，与参考一致 |

同一轮修复未改变 K=4 主路径：复跑 12 轮轨迹与下表完全一致
（首轮 1178 B、稳态 1186 B、平均损失 84.7305 → 36.9941、梯度范数比 13.89），
证明事务/记账改动对成功路径零影响。

**K=4 连续 12 轮实测轨迹**（loss 为两端在更新前权重处的平均 MSE）：

| round | 实际字节 | 平均损失 | 全局入选项 `(worker,dim)` |
|---:|---:|---:|---|
| 0 | 1178 | 84.7305 | (0,7)(0,48)(0,54)(0,13) |
| 1 | 1186 | 81.6453 | (0,22)(0,31)(0,17)(0,20) |
| 2 | 1186 | 78.5005 | (0,7)(0,48)(0,10)(0,54) |
| 3 | 1186 | 73.3074 | (0,13)(0,28)(0,14)(0,37) |
| 4 | 1186 | 69.0178 | (0,53)(0,55)(0,41)(0,62) |
| 5 | 1186 | 65.2689 | (0,0)(0,44)(0,33)(0,52) |
| 6 | 1186 | 61.4256 | (0,7)(0,48)(0,22)(0,31) |
| 7 | 1186 | 53.7609 | (0,54)(0,4)(0,1)(0,20) |
| 8 | 1186 | 48.6221 | (0,17)(0,58)(0,56)(0,50) |
| 9 | 1186 | 44.8904 | (0,13)(0,18)(0,59)(0,57) |
| 10 | 1186 | 40.3045 | (0,10)(0,38)(0,37)(0,12) |
| 11 | 1186 | 36.9941 | (0,7)(0,14)(0,48)(0,28) |

后 3 轮均值 40.73 <
前 3 轮均值 81.63×0.8=65.30，断言通过。更长的离线仿真（同协议函数）：
K=4、lr=0.02 跑 40 轮损失 84.73→3.38、64 维全覆盖；200 轮 →0.0241、
128 个 `(端,维)` 槽位中 127 个至少被发送过一次，证明残量机制最终把
所有未入选分量都送了出去。

**故障轮实测字节**：断 worker1（第 0 轮）失败轮台账
`[(0,query,530,200),(0,report,59,200),(1,query,530,503),(1,report,32,503)]`
= **1151 B**（≤ cap 1250；计划预算 1178 B）；中途断 worker0 的失败轮
只发生 2 个正文 = **570 B**。恢复重试轮均为 1178/1186 B 并 committed。

**关于“额度更少”的口径**：本系统把查询正文（含 64 维权重的二进制表示）
也计入限额，因此 K=4 整轮四正文合计约 1.18 KB；而“传输两端完整梯度”
仅回报正文就要 1318 B（若同样计入权重查询则 2378 B）。即使用最严格的
同口径（我们的全部正文 vs 两端完整梯度回报），K=4 实际用量也更低；
配置上限 1250 B 本身也小于 1318 B。若改用 f32 权重或增量权重同步，
查询还可再省 256 B/端（见待补）。

---

## 5. 仓库结构

```
.
├── docker-compose.yml      # coordinator + worker0 + worker1 + 可选 selftest/demo profile
├── Dockerfile              # 三服务共用镜像（python:3.11-slim + requirements）
├── requirements.txt
├── .dockerignore / .gitignore
├── app/
│   ├── core.py             # 数据/梯度/二进制协议/全局Top-K/残量状态机/字节预算/事务快照回滚
│   ├── worker.py           # 卡片端 FastAPI 进程（端口 8000，SCT_WORKER_ID 区分；含 /v1/control/rollback）
│   └── coordinator.py      # 协调端 FastAPI 进程（配置/编排/记账/故障注入/失败收尾回滚/查询）
├── scripts/
│   ├── run_local.sh        # 本机三进程启动（无 Docker 时的实测路径）
│   ├── stop_local.sh
│   ├── selftest.py         # 242 项端到端断言（Compose 与本地通用，含 K=1/1120/1123 专项）
│   └── demo_k1_outage.py   # K=1/cap=1120/断链1123/恢复等价 38 项专项演示（demo profile 调用）
└── tests/
    └── test_core.py        # 7 组核心单元测试（可直接运行或 pytest）
```

---

## 6. 待补内容 / 已知边界

1. **本修复沙箱仍无 Docker 守护进程**（容器内无 `docker` CLI、无
   `/var/run/docker.sock`、非 root 且 CapEff=0，无法自行启动 dockerd），
   因此未在此环境实际执行 `docker compose up --build`。已完成的等效核验：
   用独立下载的 Docker Compose v2.32.4 对 `docker-compose.yml`（含
   `test`/`demo` profile）执行 `config` 解析归一化，4→5 个服务、端口/环境/
   健康检查/依赖条件/命令全部正确；三个服务以与 Compose 完全相同的
   uvicorn 命令、同一份 `app/` 代码在本机进程模式（`scripts/run_local.sh`，
   Python 3.11.2 + NumPy 2.4.6/FastAPI 0.165.1/httpx 0.29.0）真实启动，
   `tests/test_core.py` 7/7、`scripts/selftest.py` **242/0**、
   `scripts/demo_k1_outage.py` **38/0**。在装有 Docker 的机器上按第 1 节
   `docker compose up --build -d` 后，建议先跑
   `docker compose --profile test run --rm selftest` 与
   `docker compose --profile demo run --rm demo` 复核（镜像构建未在本沙箱
   实际执行；Dockerfile 依赖与拷贝结构未改，新增演示脚本会随
   `COPY scripts /app/scripts` 进入镜像）。
2. **未接真实 GPU / 真实传感器**：按题意用 NumPy CPU 进程模拟两张卡；
   数据为固定种子的合成标定分片（两端尺度差异是刻意构造的演示属性）。
   落地时 worker 可换成 CUDA 上的 NumPy/CuPy 或 PyTorch，`core.py` 的
   协议与选择/残量逻辑不变，字节账仍按帧正文精确计算。
3. **残量为进程内存态**：`/v1/control/reset` 与容器重建会清零；
   `docker compose stop/start` 重启单个 worker 后该端残量归零（训练继续、
   选择仍正确，只是丢失历史压缩累积）。失败轮的回滚快照同样是内存态、
   仅保存“最近一次查询尝试”，由协调端在同一轮失败响应前同步调用；若回滚
   控制调用本身网络失败，轮次仍按原失败原因记录并在 `control_messages`
   留错，下一轮同 round_id 重试的 ack 幂等重放仍保证最终一致。如需崩溃
   续训，可把残量/候选/事务快照落盘或由协调端托管。
4. **协议为自有二进制帧**：目标是字节确定、记账严格；未做 TLS/鉴权，
   生产部署应放在可信内网或加 mTLS/反向代理。
5. **超小 cap 的可用性下限**由权重查询体积决定（f64×64=512 B/端）：
   K=1 下 cap 需 ≥1118（首轮）/1120（带 `[1,0]` ack 的下一轮）才能提交；
   K=4 下为 ≥1178（首轮）/1186（稳态）；`GET /v1/estimate` 与
   `POST /v1/config` 的返回会给出精确 required bytes，配额不足时系统
   按设计拒绝本轮而非截断发送。注意失败路径上失联错误回包（32 B）会使
   实际台账比等额估算多 3 B（K=1 场景 1120→1123），`cap_check` 如实标注；
   cap 是梯度正文口径，回滚等控制面正文单列 `bytes_control`，不计入该 cap。
   后续可加 f32/差分权重、查询压缩或权重版本号+按需同步来进一步压低基线。
6. 学习率目前是全局常量（默认 0.02，可经 `SCT_LR` 或 config 的
   `learning_rate` 调整）；未实现学习率调度与多轮评估指标落库。
7. 本次新增的 `/v1/control/rollback` 是“失败轮卡片态补偿”的最小实现：
   它依赖协调端在失败分支立即同步调用；当前协调端 asyncio.Lock 串行化 +
   worker 单事件循环串行处理，保证一轮一快照。若未来把轮次拆成多阶段/
   并发轮，需要把事务快照改为按 `(round_id, attempt)` 多路保存并加锁，
   避免快照覆盖。
