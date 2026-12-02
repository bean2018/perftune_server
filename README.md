# perftune_server

> 服务器业务性能调优 Agent —— 面向数据库 / 分布式存储 / 大数据的极致性能优化
>
> 五层架构：**L0 隔离 → L1 执行 → L2 归因 → L3 寻优 → L4 编排**

压测场景下的性能调优是 agent 最适合的战场：有明确 SLO 目标、有天然隔离的迭代闭环。
本项目把这套方法论工程化，重点解决一个核心问题——**如何让 agent 给出的"优化"是真的，而不是测量漂移**。

---

## 这个项目要解决的真问题

性能优化 Agent 最容易翻车的地方不是"找不到好参数"，而是**把噪声当成了收益**。

实测数据（来自 SWE-Perf / BenchBox / ClickBench 的公开基准）：

| 场景 | 噪声水平 |
|---|---|
| 通用压测 | ±5–10% |
| TPC-H 跨版本 | 2.7% |
| **ClickBench 跨版本** | **54.1%** |
| **TPC-DS 跨版本** | **72.7%** |

在这个噪声水平下，一个单次跑测出来的"快了 20%"极可能什么都不是。

另一个参考数据：**PerfBench 显示 SOTA agent 修性能 bug 成功率仅 3%**，加上性能感知工具和指令后升到 20%。极致优化比功能修复难一个数量级。

所以本项目的设计围绕一条主线：**每一个数字都要可信到可以做决策**。

---

## 五层架构

```
┌─ L4 编排层 ────────────────────────────────────────┐
│  Pilot 编排器 + 专家 Copilot                         │
│  MCP 统一网关 · 驾驶舱 UI · HITL 审批门禁             │
│  参考: PerfPilot-Hub (Pilot/Copilot + MCP 网关)     │
└──────────────────────────────────────────────────┘
          ↓
┌─ L3 寻优层 ────────────────────────────────────────┐
│  空间缩减 → 候选生成 → 施加 → 测量 → 比较 → 门禁    │
│  GPTuner 式知识驱动 + BO/爬山搜索 + CEI 约束优化      │
│  参考: GPTuner (VLDB'24) · AgentTune (SIGMOD'26)    │
└──────────────────────────────────────────────────┘
          ↓
┌─ L2 归因层 ────────────────────────────────────────┐
│  系统指标 + DB 内部指标 + eBPF 内核透视 + 执行计划   │
│  参考: OceanBase DBdoctor (eBPF 内核透视)            │
└──────────────────────────────────────────────────┘
          ↓
┌─ L1 执行层 ────────────────────────────────────────┐
│  压测引擎适配 + 统计稳健测量管道                      │
│  sysbench · ClickBench · BenchBase · k6 · 自定义     │
└──────────────────────────────────────────────────┘
          ↓
┌─ L0 隔离层 ────────────────────────────────────────┐
│  快照 / 还原 / 配置变更 / 回滚 / 断点恢复             │
│  local_process · docker · remote_host (SSH)          │
└──────────────────────────────────────────────────┘
```

---

## 目录结构

```
perftune/
├── common/                     公共类型、配置、统计、异常
│   ├── types.py                Objective / Measurement / Knob / Attribution ...
│   ├── stats.py                中位数 · IQR · Mann-Whitney U · 噪声带 · 比较器
│   ├── config.py               YAML 分层配置 + 环境变量覆盖
│   └── exceptions.py           统一异常体系
│
├── L0_isolation/               隔离层
│   ├── sandbox.py              IsolationStrategy: local_process / docker / remote_host
│   └── rollback.py             RollbackManager：变更历史 · 回滚 · 断点恢复
│
├── L1_execution/               执行层
│   ├── engines/                压测引擎适配器
│   │   ├── base.py             LoadEngine 抽象
│   │   ├── sysbench_engine.py
│   │   ├── clickbench_engine.py
│   │   └── generic_engine.py   正则驱动的通用引擎
│   └── measurement.py          测量管道（多次跑 + 去离群 + 噪声带）
│
├── L2_attribution/             归因层
│   ├── collectors/
│   │   ├── system.py           /proc 系统指标 + 周期采样
│   │   ├── db_metrics.py       DB 内部指标（MySQL/PG/CH）
│   │   └── ebpf.py             eBPF 内核透视（bcc / tracepoint，优雅降级）
│   └── analyzers/attributor.py 瓶颈归因（证据驱动 + 置信度分级）
│
├── L3_optimizer/               寻优层
│   ├── space/
│   │   ├── knob_space.py       旋钮空间 + 黑名单机制
│   │   └── reducer.py          Tuning Lake + 空间缩减 + Lasso 排序
│   ├── search/
│   │   ├── constrained.py      CEI 约束优化
│   │   └── optimizer.py        爬山 / 贝叶斯 / 随机
│   ├── gate.py                 正确性门禁（参数合法性 + 结果一致性 + 生效性）
│   └── tuner.py                主调优器
│
└── L4_orchestration/           编排层
    ├── copilots/               Script/Baseline/Diagnosis/Tuning/Verification/Reporting
    ├── pilot.py                Pilot 编排器 + ApprovalGate
    ├── dashboard.py            驾驶舱 Web UI
    └── gateway/
        ├── mcp_gateway.py      MCP 工具注册表 + 网关
        └── server.py           stdio / HTTP MCP 服务
```

---

## 快速开始

### 安装

```bash
git clone https://github.com/bean2018/perftune_server.git
cd perftune_server
pip install -e ".[dev]"
```

### 跑测试

```bash
pytest tests/ -v
```

### 启动 MCP 网关

```bash
# stdio 模式（给 Claude Code / Cursor 等 MCP 客户端）
python -m perftune.L4_orchestration.gateway.server --stdio --knob-space examples/knobs/mysql_knobs.json

# HTTP 模式
python -m perftune.L4_orchestration.gateway.server --http --port 8848
```

在 MCP 客户端里配置：

```json
{
  "mcpServers": {
    "perftune": {
      "command": "python",
      "args": ["-m", "perftune.L4_orchestration.gateway.server", "--stdio",
               "--knob-space", "examples/knobs/mysql_knobs.json"]
    }
  }
}
```

### 作为库使用

```python
from perftune.common.types import Objective, Direction, TargetType
from perftune.L1_execution.engines import get_engine
from perftune.L1_execution.measurement import MeasurementPipeline, MeasurementPlan
from perftune.L3_optimizer.space.knob_space import KnobSpace
from perftune.L3_optimizer.tuner import Tuner, TunerConfig

space = KnobSpace.load("examples/knobs/mysql_knobs.json")

objective = Objective(
    metrics=("throughput",),
    directions=(Direction.MAXIMIZE,),
    constraints={"p99_latency_ms": 50.0},   # 硬约束：更慢但达标不算改进
)

tuner = Tuner(objective, space, TunerConfig(strategy="hill_climbing"))
result = tuner.tune(
    baseline_config=current_config,
    baseline_measurement=baseline,
    evaluator=my_evaluator,          # (config) -> Measurement
    apply_config=rollback_manager.apply,
)
print(result.report)
```

---

## 核心设计决策

### 1. 测量管道：只有"候选规格"的运行进统计池

预热运行（冷缓存）和交错对照运行（基线配置）都只进 `runs`，不进 `samples`。
否则会把基线数据和冷启动噪声混进候选的统计里——这是实现时真实踩到的 bug。

```python
statistical_runs = []          # 只放候选规格的运行
runs = []                     # 全部运行（含预热、对照），用于审计
```

### 2. 改进判定：三道关，缺一不可

```
① 硬约束   → 不满足 SLA 的"更快"一律不算改进
② 噪声带   → 变化落在噪声带内 = 测量漂移，丢弃
③ 统计显著 → p 值 + 效应量双门槛
```

**效应量门槛**（`effect_size_gate`，默认 3.0）是一个关键修正：
样本量小时（如 n=3）Mann-Whitney 检验效能很低，一个 50 倍噪声带的巨大改进也可能 p > 0.05。
因此 p 值不显著时，只有当效应量低于门槛才否决；超过门槛则认为改进足够明显。

```python
if p_value > alpha and max_effect < effect_size_gate:
    return "统计不显著且效应量不足"
```

### 3. 旋钮黑名单：安全底线

即使能提性能也绝不能调的参数。默认黑名单覆盖：

- **持久性**：`innodb_flush_log_at_trx_commit`（丢数据）、`sync_binlog`（主从不一致）、`innodb_doublewrite`
- **数据路径**：`datadir`、`innodb_data_file_path`、`innodb_redo_log_capacity`
- **连接与认证**：`skip_networking`、`skip_grant_tables`
- **只读副本**：`read_only`、`gtid_purged`

### 4. 正确性门禁：三层

| 层 | 检查 | 拦住的典型问题 |
|---|---|---|
| 参数合法性 | 变更分类为数值/位置/等价替换；黑名单拦截 | 类型错误、危险参数 |
| 结果一致性 | 校验和 / 结果集比对 | 优化出行为不同的系统 |
| 配置生效性 | 回读配置确认真生效 | 参数写了但没效果 |

### 5. LLM 与优化器的分工

**LLM 负责缩小搜索空间，传统优化器负责精细搜索。**

让 LLM 直接猜参数是不可靠的——它的优势是"读懂文档"，不是"数值优化"。
`SpaceReducer` 用 LLM 从旋钮元数据提炼结构化知识（Tuning Lake），
再配合 Lasso 重要性排序、分组保底，把候选空间砍掉 50–90%，
最后交给 BO 或爬山算法精细搜索。

### 6. 空间缩减的三级策略

1. **知识驱动**（GPTuner）：LLM + 手册 + 论坛 → 结构化知识 → 选旋钮 + 定范围
2. **重要性排序**（OtterTune）：Lasso 特征选择，增量式扩展旋钮数
3. **敏感度聚类**（SCARF）：按对旋钮的敏感度聚类历史负载

---

## 与开源方案的关系

本项目不是从零造轮子，而是把多个开源项目的**已验证方法论**工程化：

| 借鉴对象 | 借鉴内容 | 许可/协议 |
|---|---|---|
| [PerfPilot-Hub](https://github.com/canyonlabz/perfpilot-hub) | Pilot + Copilot 架构、统一 MCP 网关、驾驶舱 UI | MIT |
| [GPTuner](https://github.com/SolidLao/GPTuner) | Tuning Lake 知识库、结构化视图、Coarse-to-Fine BO | 见仓库 |
| [AgentTune](https://github.com/intlyy/AgentTune) | 多阶段缩小搜索空间的流水线设计 | 见仓库 |
| [OtterTune](https://github.com/cmu-db/ottertune) | 工作负载表征 + Lasso 旋钮识别 + 增量式调优 | Apache-2.0 |
| [ResTune (阿里云 DAS)](https://dl.acm.org/doi/10.1145/3448016.3457291) | CEI 约束采集函数、元学习迁移 | 论文 |
| [ATTUNE](https://github.com/amazon-science/attune) | 正确性门禁、噪声带判定、单变量迭代 | Apache-2.0 |
| [SWE-Perf](https://github.com/SWE-Perf/SWE-Perf) | 统计稳健的测量流程（20 次 + IQR + Mann-Whitney） | Apache-2.0 |
| [OceanBase DBdoctor](https://www.dbdoctor.cn/) | eBPF 内核透视的归因思路 | 商业产品 |
| [sysbench](https://github.com/akopytov/sysbench) | OLTP 压测 workload | MIT |
| [ClickBench](https://github.com/ClickHouse/ClickBench) | 分析型 DB 横向对比 | Apache-2.0 |

---

## 开发

```bash
pytest tests/ -v              # 单元 + 集成测试
ruff check perftune/          # lint
ruff format perftune/         # 格式化
```

### 配置

配置分三层，后者覆盖前者：

```
configs/default.yaml
  → ~/.perftune/config.yaml
    → perftune.local.yaml
      → 环境变量 PERFTUNE__L3__OPTIMIZER__MAX_ITERATIONS=50
```

---

## License

Apache-2.0
