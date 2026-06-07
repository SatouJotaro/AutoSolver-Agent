# 作品提交信息

## 作品名称

AutoSolver Agent：外卖配送任务自动求解与策略自优化系统

## 作品简介

本作品面向外卖配送任务分配场景，构建了一个可自主探索、评估并筛选求解策略的 AutoSolver Agent。系统输入候选的「订单组合-骑手」关系、预计算分数和接单概率后，在 10 秒/测试用例的约束内输出当前最优分配方案。优化目标以订单覆盖率优先，在覆盖订单数最大化的基础上，进一步降低系统分数、拒单风险和无效分配风险。

系统由提交求解器、策略版本库、本地评估器、实验记录和 demo 编排层组成。`solver.py` 是最终提交入口，仅依赖 Python 标准库；`demo/autosolver_agent_demo.py` 展示 Agent 如何注册多个历史策略、自动运行评估、比较目标函数，并保留当前最优策略。

## 技术报告 / 设计思路

### 1. 问题建模

输入中的每一行被建模为一个候选分配单元：

- `task_id_list`：一个或多个订单组成的任务组合。
- `courier_id`：候选骑手。
- `score`：题目提供的分配成本/分数。
- `willingness`：骑手接起该任务组合的概率预测。

系统将目标拆成多层排序：

1. 优先最大化被覆盖订单数量。
2. 在覆盖相同的情况下，降低非法记录、骑手重复占用和风险代理目标。
3. 对低意愿场景允许同一订单向多个骑手曝光，用接单概率降低预期拒单风险。
4. 对普通和资源紧张场景保持更保守的无重复骑手约束，降低额外成本风险。

### 2. 求解器主体

当前提交入口为根目录 `solver.py`，暴露平台要求的：

```python
solve(input_text: str) -> list
```

返回格式为：

```python
[(task_id_list_str, [courier_id, ...]), ...]
```

核心策略包括：

- 基于 bitmask 的订单覆盖和骑手占用状态表示，保证检查冲突足够快。
- 风险调整代价：将 `score` 与 `willingness` 结合，近似刻画接单失败带来的成本。
- 贪心构造、局部修复、受限精确搜索、概率重叠、低意愿专项策略和 min-cost-flow 形态调整等多版本策略。
- 按 case profile 自适应选择：小规模、普通、低意愿、骑手紧张等场景使用不同策略路径。
- 动态时间预算，避免超过 10 秒/测试用例。

### 3. AutoSolver Agent 循环

demo 编排层位于 `demo/autosolver_agent_demo.py`，用于展示赛题要求中的 Agent 行为：

- 自主策略探索：注册当前求解器和多个历史策略版本，形成候选策略集。
- 自动评估与筛选：每次运行后计算覆盖率、无效记录、重复骑手、`accepted-min` 目标、`penalty90_proxy` 和耗时。
- 迭代改进记录：输出每轮策略的保留/淘汰决策和原因，保留当前最优方案。
- 最终解导出：可通过参数导出 trace 和 solution JSON。

运行命令：

```bash
python3 demo/autosolver_agent_demo.py --cases data/large_seed301.txt
```

多场景 demo：

```bash
python3 demo/autosolver_agent_demo.py \
  --cases data/large_seed301.txt synthetic/low_willingness_x050.txt synthetic/scarce_couriers_050.txt \
  --trace-out experiments/demo_trace.json \
  --solution-out experiments/demo_solution.json
```

查看可用策略：

```bash
python3 demo/autosolver_agent_demo.py --list-strategies
```

### 4. 实验与评估

项目保留了历史版本和本地实验记录：

- `solvers/`：历史求解器快照，用于回溯策略演化。
- `submissions/`：开发过程中冻结的候选版本。
- `experiments/`：demo 输出和实验记录。
- `experiments/version_tags.csv`：版本说明。
- `tools/`：评估、对比、合成样例和实验分析工具。
- `synthetic/` 和 `synthetic_small/`：用于压力测试的合成样例。

本地检查命令：

```bash
PYTHONPYCACHEPREFIX=/private/tmp/auto_solver_pycache python3 -m py_compile solver.py demo/autosolver_agent_demo.py tools/run_case.py
python3 tools/run_case.py --solver solver.py --case data/large_seed301.txt --no-log
```

最近一次本地样例检查结果：

- case：`data/large_seed301.txt`
- 覆盖率：100%
- 覆盖订单：40 / 40
- 无效记录：0
- 重复骑手：0
- 本地耗时：约 3.8 秒

## 系统 Demo

当前项目已包含可运行 demo 脚本。提交表单中的「系统 demo 链接」建议填写以下二选一：

1. 上传录屏到网盘/视频网站后填写视频链接。
2. 如果赛事允许代码内 demo，填写仓库链接并说明 demo 命令：

```text
python3 demo/autosolver_agent_demo.py --cases data/large_seed301.txt
```

录屏建议展示内容：

1. 打开项目根目录，说明 `solver.py` 是最终提交入口。
2. 运行 `python3 demo/autosolver_agent_demo.py --list-strategies` 展示 Agent 策略池。
3. 运行 `python3 demo/autosolver_agent_demo.py --cases data/large_seed301.txt`。
4. 展示输出中的每轮保留/淘汰决策、最终 `best_strategy`、覆盖率和耗时。
5. 展示 `docs/submission_package.md` 中的整体设计说明。

## 团队分工

团队成员：1 人。

- 参赛者：负责赛题理解、需求拆解、实验目标设定、平台提交、结果分析和最终方案选择。
- AI 辅助工具（Codex / GPT-5.5）：辅助代码实现、策略迭代、实验脚本编写、结果整理、文档生成和 demo 编排。

## 建议提交内容

建议打包或提交以下内容：

- `solver.py`：判题入口，必须提交。
- `README.md`：项目入口说明。
- `docs/submission_package.md`：中文作品信息、技术报告和 demo 指引。
- `demo/`：AutoSolver Agent demo。
- `tools/`：本地评估和实验工具。
- `experiments/`：实验记录与 demo 输出。
- `solvers/`、`submissions/`：历史策略和候选版本，用于证明自主探索与迭代过程。

可选内容：

- `synthetic/`、`synthetic_small/`：本地压力测试数据；若提交包大小有限，可以不提交或只保留少量代表样例。
- 录屏文件或公网 demo 链接：赛事明确要求 demo 时建议单独上传并在表单中填写链接。
