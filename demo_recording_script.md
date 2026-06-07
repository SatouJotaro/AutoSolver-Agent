# Demo 录屏脚本

建议时长：3-5 分钟。

录屏目标：说明本作品不是单个固定算法脚本，而是一个可以注册策略、自动评估、自动筛选并输出最优方案的 AutoSolver Agent。

## 录制前准备

打开终端并进入项目根目录：

```bash
cd /path/to/auto_solver
```

建议提前把终端字号调大，保证命令和 JSON 输出可读。

## 画面 1：项目入口

画面操作：

```bash
ls
```

可以打开或展示以下文件：

```bash
sed -n '1,90p' README.md
sed -n '1,120p' docs/submission_package.md
```

台词：

```text
大家好，这是我的 AutoSolver Agent 作品，用于外卖配送任务分配场景。

项目的最终判题入口是根目录下的 solver.py，它暴露 solve(input_text: str) -> list，符合题目要求。

除了最终求解器以外，项目还包含 demo、评估工具、历史策略版本和中文技术说明。其中 docs/submission_package.md 是提交用的作品介绍和设计说明。
```

重点说明：

```text
solver.py 是提交入口。
demo/autosolver_agent_demo.py 是本地演示系统。
```

## 画面 2：展示提交入口

画面操作：

```bash
sed -n '1,80p' solver.py
```

台词：

```text
这里可以看到 solver.py 是一个独立的 Python 标准库实现。

它会解析题目输入，把每一条“订单组合-骑手”关系建模为候选分配单元，并在 10 秒限制内输出分配方案。

求解目标是先保证订单覆盖数量最大化，再结合 score 和 willingness 优化系统成本与接单风险。
```

如果不想展示太多代码，可以补一句：

```text
完整实现比较长，这里只展示入口，核心逻辑包括候选构造、冲突检查、风险评分、局部修复和分场景策略选择。
```

## 画面 3：展示 Agent 策略池

画面操作：

```bash
python3 demo/autosolver_agent_demo.py --list-strategies
```

台词：

```text
下面展示本地 AutoSolver Agent demo。

首先列出系统注册的策略池。这里可以看到，Agent 不是只调用一个手写固定算法，而是会加载当前提交求解器和多个历史策略版本。

这些策略代表不同的求解思路，例如当前提交策略、普通场景的 accepted-min overlap 策略、低意愿场景策略，以及一个保守的确定性基线。
```

画面重点：

```text
name 表示策略名称。
source 表示策略文件。
description 表示策略说明。
```

## 画面 4：运行单 case demo

画面操作：

```bash
python3 demo/autosolver_agent_demo.py --cases data/large_seed301.txt
```

台词：

```text
现在运行一个单 case demo。

Agent 会依次执行策略池里的每个策略，对同一个输入 case 生成分配方案，然后自动计算评估指标。

输出中的 trace 表示完整的策略尝试过程。每一轮都有 round、strategy、decision、ranking_key 和 aggregate 指标。
```

输出出现后讲：

```text
decision 为 kept，表示该策略成为当前最优方案。

decision 为 discarded，表示该策略没有超过当前最优方案，被 Agent 自动淘汰。

最后的 best_strategy 就是本轮 demo 选出的最优策略。
```

画面重点：

```text
coverage_ratio：订单覆盖率。
invalid_count：非法输出数量。
duplicate_courier_count：重复骑手数量。
avg_accepted_min_objective：本地 accepted-min 评估目标。
avg_elapsed_seconds：平均耗时。
```

## 画面 5：运行多场景 demo

画面操作：

```bash
python3 demo/autosolver_agent_demo.py \
  --cases data/large_seed301.txt synthetic/low_willingness_x050.txt synthetic/scarce_couriers_050.txt
```

台词：

```text
再运行一个多场景 demo。

这里同时放入普通 case、低意愿 case 和骑手资源紧张 case，用来展示 Agent 可以在不同任务画像下统一评估策略效果。

profiles 字段会识别每个 case 的基本画像，例如 normal、low_willingness 和 scarce_courier。

Agent 最终仍然按照覆盖率、合法性、目标函数和耗时进行排序，保留综合表现最好的策略。
```

画面重点：

```text
profiles 显示 case 类型。
trace 显示每轮策略评估。
best 显示最终保留结果。
```

## 画面 6：导出 trace 和 solution

画面操作：

```bash
python3 demo/autosolver_agent_demo.py \
  --cases data/large_seed301.txt synthetic/low_willingness_x050.txt synthetic/scarce_couriers_050.txt \
  --trace-out experiments/demo_trace.json \
  --solution-out experiments/demo_solution.json
```

然后展示文件：

```bash
ls experiments/demo_trace.json experiments/demo_solution.json
sed -n '1,120p' experiments/demo_trace.json
```

台词：

```text
demo 还可以把完整的 Agent 运行过程导出。

demo_trace.json 记录每个策略的评估结果、保留或淘汰决策，以及最终 best_strategy。

demo_solution.json 记录最终最优方案，可以作为 demo 的结果输出。
```

## 画面 7：本地有效性和耗时检查

画面操作：

```bash
python3 tools/run_case.py --solver solver.py --case data/large_seed301.txt --no-log
```

台词：

```text
最后展示最终提交求解器的本地有效性检查。

这个工具会运行 solver.py，检查覆盖率、非法记录、重复骑手、重复任务曝光、目标代理值和耗时。

可以看到输出中 coverage_ratio 为 1.0，表示订单全覆盖；invalid_count 为 0，表示没有非法记录；elapsed_seconds 低于 10 秒限制。
```

## 画面 8：总结

画面可以停留在 `docs/submission_package.md` 或 demo 输出。

台词：

```text
总结一下，本作品由三部分组成。

第一，solver.py 是可提交的最终求解器，负责在时间限制内输出配送任务分配方案。

第二，demo/autosolver_agent_demo.py 是 AutoSolver Agent 演示系统，展示策略注册、自动评估、自动筛选和最终解输出。

第三，tools、experiments 和 solvers 保存了本地评估工具、实验记录和历史策略版本，用于证明系统具备自主策略探索和迭代改进能力。

我的团队为一人完成，并使用 Codex / GPT-5.5 作为辅助工具，参与代码实现、实验整理、文档和 demo 编排。
```

## 提交表单可用说明

```text
本作品 demo 为命令行版 AutoSolver Agent 演示系统。运行 demo/autosolver_agent_demo.py 后，系统会自动加载多个候选求解策略，对测试样例逐一评估，计算覆盖率、合法性、目标函数和耗时，并根据评价指标自动保留当前最优策略，最终输出 best_strategy 和最优分配方案。演示命令：python3 demo/autosolver_agent_demo.py --cases data/large_seed301.txt synthetic/low_willingness_x050.txt synthetic/scarce_couriers_050.txt
```
