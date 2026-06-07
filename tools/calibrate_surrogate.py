"""
Surrogate penalty calibration helper.

This is not an official scorer. It compares recorded scores with locally
reproduced outputs only when the matching case file exists. Use it for
hypothesis generation, not as a final decision rule.

用法：
    python3 tools/calibrate_surrogate.py

需要：
    1. data/ 目录下放与记录 case 同名的输入文件（.txt）
    2. GROUND_TRUTH 字典填入已知参考分数
    3. 脚本会输出当前 solver 输出与平台分数最接近的 surrogate penalty
"""

import os
import sys
import math
import time
import argparse
import csv
from collections import defaultdict

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from solver import (
    parse_input,
    solve_risk_adjusted_problem,
    make_prob_state,
    accepted_min_prob_objective,
    accepted_min_task_value,
    bit_indices,
    is_low_willingness_profile,
    is_scarce_courier_profile,
    is_near_scarce_courier_profile,
    is_high_noise_score_profile,
    prob_covered_mask,
    solve,
)

# ============ 配置区 ============

DEFAULT_DATA_DIR = "data"

# 已知的评测器真实分数（从排行榜或本地测评得到）
GROUND_TRUTH = {
    "tiny_seed42.txt": 202.41,
    "small_seed100.txt": 400.71,
    "medium_seed201.txt": 541.43,
    "medium_seed202.txt": 585.71,
    "medium_seed203.txt": 544.62,
    "large_seed301.txt": 716.38,
    "large_seed302.txt": 691.81,
    "high_noise_seed601.txt": 538.50,
    "low_willingness_seed501.txt": 1822.67,
    "scarce_couriers_seed401.txt": 1606.74,
}

# 候选 penalty 值
PENALTY_GRID = [40, 60, 80, 90, 100, 110, 120, 130, 140, 150, 160, 180, 200, 220, 250, 280, 320]

# ============ 校准函数 ============

def case_profile(problem):
    """返回 case 的 profile 标签"""
    tags = []
    if is_low_willingness_profile(problem):
        tags.append("low_willingness")
    if is_scarce_courier_profile(problem):
        tags.append("scarce")
    if is_near_scarce_courier_profile(problem):
        tags.append("near_scarce")
    if is_high_noise_score_profile(problem):
        tags.append("high_noise")
    if not tags:
        tags.append("normal")
    return ",".join(tags)


def case_stats(problem):
    """返回 case 的基础统计"""
    task_count = len(problem.task_to_bit)
    courier_count = len(problem.couriers)
    n = len(problem.candidates)
    avg_w = sum(c.willingness for c in problem.candidates) / max(1, n)
    singles = [c for c in problem.candidates if len(c.tasks) == 1]
    single_w = sum(c.willingness for c in singles) / max(1, len(singles))
    avg_score = sum(c.score for c in problem.candidates) / max(1, n)
    return {
        "tasks": task_count,
        "couriers": courier_count,
        "candidates": n,
        "avg_w": avg_w,
        "single_w": single_w,
        "avg_score": avg_score,
        "scarcity": courier_count / max(1, task_count),
    }


def evaluate_solution_with_penalty(problem, chosen, penalty):
    """用给定 penalty 评估某个解的内部期望成本"""
    state = make_prob_state(problem, chosen)
    return accepted_min_prob_objective(problem, state, penalty)


def get_solution_chosen(input_text):
    """跑一次 solve() 拿到提交的解，反查 chosen indices"""
    problem = parse_input(input_text)
    result = solve(input_text)
    
    # 反向映射：(task_key, courier) -> candidate idx
    lookup = {}
    for cand in problem.candidates:
        lookup[(cand.task_key, cand.courier)] = cand.idx
    
    chosen = []
    for task_key, couriers in result:
        for courier in couriers:
            key = (task_key, courier)
            if key in lookup:
                chosen.append(lookup[key])
    return problem, chosen


def find_best_penalty(problem, chosen, true_score):
    """对单个 case 网格搜索 penalty，返回最匹配的"""
    results = []
    for p in PENALTY_GRID:
        internal = evaluate_solution_with_penalty(problem, chosen, p)
        diff = abs(internal - true_score)
        rel_diff = diff / max(1.0, true_score)
        results.append((p, internal, diff, rel_diff))
    
    # 按绝对差排序
    results.sort(key=lambda x: x[2])
    return results


def analyze_case(filename, input_text, true_score):
    """对单个 case 做完整分析"""
    print(f"\n{'='*70}")
    print(f"Case: {filename}")
    print(f"{'='*70}")
    
    problem, chosen = get_solution_chosen(input_text)
    stats = case_stats(problem)
    profile = case_profile(problem)
    
    print(f"Profile: {profile}")
    print(f"Tasks={stats['tasks']}, Couriers={stats['couriers']}, "
          f"Scarcity={stats['scarcity']:.2f}")
    print(f"Avg willingness={stats['avg_w']:.3f}, Single avg={stats['single_w']:.3f}")
    print(f"Avg score={stats['avg_score']:.2f}")
    print(f"True score: {true_score:.2f}")
    print(f"Chosen candidates: {len(chosen)}, coverage="
          f"{bin(prob_covered_mask(problem, make_prob_state(problem, chosen))).count('1')}/{stats['tasks']}")
    
    results = find_best_penalty(problem, chosen, true_score)
    
    print(f"\n{'Penalty':>8} | {'Internal':>10} | {'Abs Diff':>10} | {'Rel Diff':>8}")
    print("-" * 50)
    for p, internal, diff, rel in results[:8]:  # 展示 top 8
        marker = "  <-- BEST" if p == results[0][0] else ""
        print(f"{p:>8} | {internal:>10.2f} | {diff:>10.2f} | {rel:>7.2%}{marker}")
    
    best_p = results[0][0]
    best_internal = results[0][1]
    
    return {
        "filename": filename,
        "profile": profile,
        "stats": stats,
        "true_score": true_score,
        "best_penalty": best_p,
        "best_internal": best_internal,
        "diff": results[0][2],
        "rel_diff": results[0][3],
    }


def generate_recommendations(all_results):
    """根据所有 case 的校准结果，给出每个 profile 的推荐 penalty"""
    print(f"\n\n{'#'*70}")
    print("# 校准总结")
    print(f"{'#'*70}\n")
    
    # 按 profile 分组
    by_profile = defaultdict(list)
    for r in all_results:
        by_profile[r["profile"]].append(r)
    
    print(f"{'Profile':<30} | {'Best Penalty':>12} | {'Avg Diff':>10}")
    print("-" * 60)
    
    recommendations = {}
    for profile, results in by_profile.items():
        penalties = [r["best_penalty"] for r in results]
        diffs = [r["diff"] for r in results]
        avg_p = sum(penalties) / len(penalties)
        # 中位数 penalty 更稳健
        sorted_p = sorted(penalties)
        median_p = sorted_p[len(sorted_p) // 2]
        avg_diff = sum(diffs) / len(diffs)
        
        recommendations[profile] = median_p
        print(f"{profile:<30} | {median_p:>12.1f} | {avg_diff:>10.2f}")
    
    # 全局统计
    print(f"\n{'='*70}")
    print("# 推荐代码改动")
    print(f"{'='*70}\n")
    
    print("# 1. 修改 low_portfolio_objective 中的 penalty：")
    if "low_willingness" in recommendations:
        p = recommendations["low_willingness"]
        print(f"   accepted_min_prob_objective(problem, state, {p:.0f})  # 原来是 72.0")
    
    print("\n# 2. 修改 profile_objective_penalty 中各分支的返回值：")
    for profile, p in recommendations.items():
        print(f"   {profile} profile -> penalty={p:.0f}")
    
    print("\n# 3. 全局误差分析：")
    total_true = sum(r["true_score"] for r in all_results)
    total_internal = sum(r["best_internal"] for r in all_results)
    print(f"   所有 case 真实总分: {total_true:.2f}")
    print(f"   最佳 penalty 下内部总分: {total_internal:.2f}")
    print(f"   总差距: {abs(total_true - total_internal):.2f} "
          f"({abs(total_true - total_internal) / total_true:.2%})")
    
    return recommendations


def export_to_csv(all_results, filename="calibration_results.csv"):
    """导出详细结果到 CSV，便于后续分析"""
    with open(filename, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "filename",
            "profile",
            "tasks",
            "couriers",
            "scarcity",
            "avg_w",
            "single_w",
            "true_score",
            "best_penalty",
            "best_internal",
            "diff",
            "rel_diff",
        ])
        for r in all_results:
            s = r["stats"]
            writer.writerow([
                r["filename"],
                r["profile"],
                s["tasks"],
                s["couriers"],
                f"{s['scarcity']:.3f}",
                f"{s['avg_w']:.3f}",
                f"{s['single_w']:.3f}",
                f"{r['true_score']:.2f}",
                r["best_penalty"],
                f"{r['best_internal']:.2f}",
                f"{r['diff']:.2f}",
                f"{r['rel_diff']:.4f}",
            ])
    print(f"\n详细结果已导出到 {filename}")


def regression_analysis(all_results):
    """尝试找出 penalty 与 case 特征的关系"""
    if not all_results:
        return

    print("\n# Penalty 回归分析\n")
    print(f"{'avg_w':>8} | {'single_w':>8} | {'scarcity':>8} | {'tasks':>5} | {'penalty':>8} | case")
    print("-" * 85)
    rows = []
    for r in all_results:
        s = r["stats"]
        row = {
            "filename": r["filename"],
            "penalty": float(r["best_penalty"]),
            "avg_w": s["avg_w"],
            "single_w": s["single_w"],
            "scarcity": s["scarcity"],
            "tasks": s["tasks"],
        }
        rows.append(row)

    for row in sorted(rows, key=lambda x: (x["avg_w"], x["scarcity"], x["tasks"])):
        print(
            f"{row['avg_w']:>8.3f} | {row['single_w']:>8.3f} | "
            f"{row['scarcity']:>8.2f} | {row['tasks']:>5d} | "
            f"{row['penalty']:>8.1f} | {row['filename']}"
        )

    if len(rows) < 4:
        print("\n样本少于 4 个，跳过线性回归拟合。")
        return

    try:
        import numpy as np
    except ImportError:
        print("\n未安装 numpy，跳过线性回归拟合。")
        return

    x = np.array([
        [row["avg_w"], row["single_w"], row["scarcity"], math.log(max(1, row["tasks"]))]
        for row in rows
    ])
    y = np.array([row["penalty"] for row in rows])
    x_aug = np.column_stack([np.ones(len(x)), x])
    coef, *_ = np.linalg.lstsq(x_aug, y, rcond=None)
    print(
        "\n线性回归: penalty ≈ "
        f"{coef[0]:.1f} + {coef[1]:.1f}*avg_w + {coef[2]:.1f}*single_w "
        f"+ {coef[3]:.1f}*scarcity + {coef[4]:.1f}*log(tasks)"
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Calibrate objective penalty values against known platform scores.")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="case 输入文件目录，默认 data")
    parser.add_argument("--csv", default="calibration_results.csv", help="导出的 CSV 路径")
    parser.add_argument(
        "--case",
        action="append",
        default=None,
        help="只跑指定文件名，可重复传入，例如 --case large_seed301.txt",
    )
    return parser.parse_args()


# ============ 主流程 ============

def main():
    args = parse_args()
    data_dir = args.data_dir
    ground_truth = GROUND_TRUTH
    if args.case:
        requested = set(args.case)
        ground_truth = dict((name, score) for name, score in GROUND_TRUTH.items() if name in requested)
        missing_config = sorted(requested - set(ground_truth))
        for filename in missing_config:
            print(f"⚠️  跳过 {filename}: GROUND_TRUTH 中没有真实分数")

    print("开始校准...")
    print(f"数据目录: {data_dir}")
    print(f"待校准 case: {len(ground_truth)}")
    
    all_results = []
    for filename in sorted(ground_truth.keys()):
        filepath = os.path.join(data_dir, filename)
        if not os.path.exists(filepath):
            print(f"⚠️  跳过 {filename}: 文件不存在")
            continue
        
        with open(filepath, "r", encoding="utf-8") as f:
            input_text = f.read()
        
        true_score = ground_truth[filename]
        
        t0 = time.perf_counter()
        try:
            result = analyze_case(filename, input_text, true_score)
            elapsed = time.perf_counter() - t0
            print(f"\n耗时: {elapsed:.2f}s")
            all_results.append(result)
        except Exception as e:
            print(f"❌ 处理 {filename} 时出错: {e}")
            import traceback
            traceback.print_exc()
    
    if not all_results:
        print("\n❌ 没有成功处理任何 case")
        return
    
    generate_recommendations(all_results)
    regression_analysis(all_results)
    export_to_csv(all_results, args.csv)


if __name__ == "__main__":
    main()
