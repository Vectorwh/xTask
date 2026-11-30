#!/usr/bin/env python3
"""CTR 基准测试结果后处理模块。

解析容器内 CTR 基准测试的输出结果：
- 性能：ctr_perf_result.json（QPS、平均延迟）
- 精度：ctr_acc_result.json（分数 diff 分桶统计、accept_diff 判定）
- 流量回放：ctr_replay_result.json（Sharingan DiffRate/Pass/Badcases）

check_score / is_accept_diff 逻辑移植自 ctr-regression-test/utils/score_diff.py，
为纯数值对比，不依赖 protobuf，便于单元测试。
"""
import json
import logging
import os


# ---------------------------------------------------------------------------
# 分数 diff 对比核心逻辑（移植自 ctr-regression-test/utils/score_diff.py）
# ---------------------------------------------------------------------------

DIFF_BUCKETS = [
    ("less_1e_6", 1e-6),
    ("less_1e_5", 1e-5),
    ("less_1e_4", 1e-4),
    ("less_1e_3", 1e-3),
    ("less_1e_2", 1e-2),
    ("less_1e_1", 1e-1),
]


def check_score(local_scores, real_scores, output_tensor_names):
    """对比 local_scores 与 real_scores，按差异量级分桶统计比例。

    Args:
        local_scores: {tensor_name: [float, ...]} 基准分数
        real_scores: {tensor_name: [float, ...]} 实际响应分数
        output_tensor_names: 参与对比的 tensor 名称列表

    Returns:
        {tensor_name: {less_1e_6: pct, less_1e_5: pct, ...}} 各分桶百分比
    """
    name2diff = {}
    for output_tensor_name in output_tensor_names:
        target_local_scores = local_scores[output_tensor_name]
        target_real_scores = real_scores[output_tensor_name]
        if len(target_local_scores) != len(target_real_scores):
            raise ValueError(
                f"Score length mismatch for {output_tensor_name}: "
                f"local={len(target_local_scores)}, real={len(target_real_scores)}"
            )

        bucket_counts = {name: 0 for name, _ in DIFF_BUCKETS}
        bucket_counts["less_1e_0"] = 0
        count = 0

        for i in range(len(target_local_scores)):
            a = target_local_scores[i]
            b = target_real_scores[i]
            count += 1
            diff = abs(a - b)

            placed = False
            for bucket_name, threshold in DIFF_BUCKETS:
                if diff < threshold:
                    bucket_counts[bucket_name] += 1
                    placed = True
                    break
            if not placed:
                bucket_counts["less_1e_0"] += 1

        total_bucketed = sum(bucket_counts.values())
        if total_bucketed != count:
            raise ValueError(
                f"Score count not match for {output_tensor_name}: "
                f"bucketed={total_bucketed}, total={count}"
            )

        name2diff[output_tensor_name] = {
            bucket_name: bucket_count / count * 100
            for bucket_name, bucket_count in bucket_counts.items()
        }

    return name2diff


def is_accept_diff(name2diff):
    """判定分数差异是否可接受：所有 diff 必须 < 1e-5。

    即 less_1e_5 及以上分桶的百分比必须全部为 0。
    """
    reject_buckets = [
        "less_1e_5", "less_1e_4", "less_1e_3",
        "less_1e_2", "less_1e_1", "less_1e_0",
    ]
    for value in name2diff.values():
        for bucket in reject_buckets:
            if value.get(bucket, 0) > 0:
                return False
    return True


# ---------------------------------------------------------------------------
# 结果后处理入口（对接 base_benchmark.py）
# ---------------------------------------------------------------------------

def _read_json_result(output_path, result_filename):
    """读取容器输出的 JSON 结果文件。"""
    result_file = os.path.join(output_path, result_filename)
    if not os.path.exists(result_file):
        logging.error("CTR result file not found: %s", result_file)
        return None
    try:
        with open(result_file, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        logging.error("Failed to read CTR result file %s: %s", result_file, exc)
        return None


def ctr_bench_post_process(task_config, output_path, init_entries):
    """CTR 性能结果后处理。

    读取 ctr_perf_result.json，提取 QPS 和延迟指标。

    Returns:
        (post_processed_result, benchmark_outputdir)
    """
    perf_result = _read_json_result(output_path, "ctr_perf_result.json")
    if perf_result is None:
        logging.error("CTR perf post process failed: no result file.")
        return None, ""

    qps = float(perf_result.get("qps", 0))
    avg_latency_ms = float(perf_result.get("avg_latency_ms", 0))
    total_requests = int(perf_result.get("total_requests", 0))
    elapsed_seconds = float(perf_result.get("elapsed_seconds", 0))

    post_processed_result = {
        "benchmark_type": "ctr_bench",
        "total_requests": total_requests,
        "elapsed_seconds": elapsed_seconds,
        "qps": qps,
        "avg_latency_ms": avg_latency_ms,
    }

    logging.info(
        "CTR perf result: qps=%.2f, avg_latency=%.2fms, total=%d",
        qps, avg_latency_ms, total_requests,
    )
    return post_processed_result, output_path


def ctr_bench_acc_post_process(task_config, output_path, init_entries):
    """CTR 精度结果后处理。

    读取 ctr_acc_result.json，提取分数 diff 分桶统计和 accept_diff 判定。

    Returns:
        (post_processed_result, benchmark_outputdir)
    """
    acc_result = _read_json_result(output_path, "ctr_acc_result.json")
    if acc_result is None:
        logging.error("CTR acc post process failed: no result file.")
        return None, ""

    accept_diff = bool(acc_result.get("accept_diff", False))
    name2diff = acc_result.get("name2diff", {})

    post_processed_result = {
        "benchmark_type": "ctr_bench",
        "accept_diff": accept_diff,
        "name2diff": name2diff,
    }

    status_str = "PASS" if accept_diff else "FAIL"
    logging.info("CTR acc result: %s (all diffs < 1e-5: %s)", status_str, accept_diff)
    for tensor_name, diff_stats in name2diff.items():
        logging.info("  tensor %s: %s", tensor_name, diff_stats)

    return post_processed_result, output_path


def ctr_bench_replay_post_process(task_config, output_path, init_entries):
    """CTR 流量回放结果后处理。

    读取 ctr_replay_result.json，提取 Sharingan 回放的 DiffRate/Pass/Badcases
    及整体判定结果。

    Returns:
        (post_processed_result, benchmark_outputdir)
    """
    replay_result = _read_json_result(output_path, "ctr_replay_result.json")
    if replay_result is None:
        logging.error("CTR replay post process failed: no result file.")
        return None, ""

    overall_pass = bool(replay_result.get("overall_pass", False))
    sign_results = replay_result.get("sign_results", {})
    job = replay_result.get("job", "")
    session_count = int(replay_result.get("session_count", 0))
    report_urls = replay_result.get("report_urls", {})

    # 脚本异常兜底写入的 error 字段（网络错误、API 异常等）
    error_msg = replay_result.get("error", "")
    if error_msg:
        logging.error("CTR replay script error: %s", error_msg)
        tb = replay_result.get("traceback", "")
        if tb:
            logging.error("CTR replay traceback:\n%s", tb)

    post_processed_result = {
        "benchmark_type": "ctr_bench",
        "overall_pass": overall_pass,
        "job": job,
        "session_count": session_count,
        "sharingan_url": replay_result.get("sharingan_url", ""),
        "project": replay_result.get("project", ""),
        "traffic_signs": replay_result.get("traffic_signs", []),
        "diff_threshold": replay_result.get("diff_threshold", 0),
        "sign_results": sign_results,
        "report_urls": report_urls,
    }

    status_str = "PASS" if overall_pass else "FAIL"
    logging.info(
        "CTR replay result: %s (job=%s, sessions=%d)",
        status_str, job, session_count,
    )
    for traffic_sign, sign_info in sign_results.items():
        logging.info(
            "  traffic_sign %s: pass=%s, diff_rate=%s, sign_pass=%s",
            traffic_sign,
            sign_info.get("pass"),
            sign_info.get("diff_rate"),
            sign_info.get("sign_pass"),
        )
        badcases = sign_info.get("badcases", [])
        if badcases:
            logging.warning(
                "  traffic_sign %s has %d badcases", traffic_sign, len(badcases)
            )

    for traffic_sign, url in report_urls.items():
        logging.info("  traffic_sign %s report: %s", traffic_sign, url)

    return post_processed_result, output_path