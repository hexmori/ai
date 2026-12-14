import argparse
import asyncio
import aiohttp
import csv
import json
import math
import random
import statistics
import time

from pathlib import Path

# ==========================================
# 1. 动态流量配置
# ==========================================

PHASES = [
    ("LOW", 0.5, "copy"),
    ("MEDIUM", 4.0, "code"),
    ("PEAK", 12.0, "mixed"),
    ("COOLING", 2.0, "reasoning"),
    ("BURST", 8.0, "mixed"),
    ("IDLE", 0.5, "copy"),
]

PROMPTS = {
    "copy": [
        "请连续复述以下内容，不要总结："
        + ("人工智能技术正在推动计算系统的发展。"
           "高性能计算需要合理利用硬件资源。") * 30
    ],
    "code": [
        "使用Python实现一个完整的LRU缓存，"
        "包含详细注释、单元测试和使用示例。",
        "使用Python实现一个线程池，"
        "包括任务队列、异常处理和完整测试代码。",
        "编写一个完整的B+树实现，"
        "包含插入、删除、查询和详细注释。"
    ],
    "reasoning": [
        "详细推导矩阵乘法的时间复杂度，"
        "并分析分块矩阵乘法的性能。",
        "分析分布式系统中的一致性协议，"
        "结合具体例子逐步推导。",
        "详细解释概率论中的贝叶斯公式，"
        "给出多个数学推导和计算示例。"
    ],
    "creative": [
        "写一篇关于未来人工智能城市的长篇科幻故事。",
        "详细描写一场发生在未来太空站的探索经历。",
        "创作一个关于机器人学习人类语言的故事。"
    ]
}


# ==========================================
# 2. 统计工具
# ==========================================

def mean(values):
    return statistics.mean(values) if values else None


def percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    index = max(
        0, math.ceil(len(values) * p / 100) - 1
    )
    return values[index]

def save_csv(path, rows):
    if not rows:
        return

    keys = list(dict.fromkeys(
        key for row in rows for key in row
    ))

    with open(path, "w", newline="",
              encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


# ==========================================
# 3. 生成固定请求到达序列
# ==========================================

def build_schedule(args):
    rng = random.Random(args.seed)
    schedule = []
    offset = 0.0
    request_id = 0
    for cycle in range(args.cycles):
        for phase, rate, kind in PHASES:
            rate *= args.rate_scale
            elapsed = 0.0
            while True:
                # 泊松到达过程
                elapsed += rng.expovariate(rate)
                if elapsed >= args.phase_seconds:
                    break
                real_kind = kind
                if kind == "mixed":
                    real_kind = rng.choice(
                        list(PROMPTS.keys())
                    )
                prompt = rng.choice(
                    PROMPTS[real_kind]
                )
                # 请求ID放在前面，降低重复前缀缓存影响
                prompt = (
                        f"任务编号：{request_id:08d}\n"
                        + prompt
                )
                schedule.append({
                    "id": request_id,
                    "cycle": cycle,
                    "phase": phase,
                    "kind": real_kind,
                    "arrival": offset + elapsed,
                    "prompt": prompt
                })
                request_id += 1
            offset += args.phase_seconds
    return schedule, offset


# ==========================================
# 4. 发送单个流式请求
# ==========================================

async def send_request(
        session, args, job, start_time):
    result = {
        "id": job["id"],
        "cycle": job["cycle"],
        "phase": job["phase"],
        "kind": job["kind"],
        "arrival_s": job["arrival"],
        "success": False
    }

    # 按预定时间发送，而不是等待上一个请求完成
    delay = (
            start_time + job["arrival"]
            - time.perf_counter()
    )

    if delay > 0:
        await asyncio.sleep(delay)
    begin = time.perf_counter()
    result["dispatch_delay_ms"] = (
                                          begin - start_time - job["arrival"]
                                  ) * 1000

    payload = {
        "text": job["prompt"],
        "sampling_params": {
            "temperature": 0.0,
            "max_new_tokens": args.output_len,
            "ignore_eos": True
        },
        "stream": True
    }
    first_token_time = None
    first_token_count = 0
    last_token_time = None
    completion_tokens = 0
    meta = {}

    try:
        async with session.post(
                args.url + "/generate",
                json=payload
        ) as response:
            response.raise_for_status()
            # SGLang原生接口使用SSE返回数据
            async for raw_line in response.content:
                line = raw_line.decode(
                    "utf-8"
                ).strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                if not data:
                    continue
                obj = json.loads(data)
                current_meta = obj.get("meta_info", {})
                meta.update(current_meta)
                current_count = int(
                    current_meta.get(
                        "completion_tokens",
                        completion_tokens
                    )
                )

                now = time.perf_counter()
                if current_count > completion_tokens:
                    if first_token_time is None:
                        first_token_time = now
                        first_token_count = current_count
                    last_token_time = now
                    completion_tokens = current_count

        end = time.perf_counter()
        if first_token_time is None:
            raise RuntimeError("没有收到有效输出Token")
        # 投机解码可能在第一个SSE事件中返回多个Token
        remaining = (
                completion_tokens - first_token_count
        )
        tpot = None
        if remaining > 0:
            tpot = (
                           last_token_time - first_token_time
                   ) * 1000 / remaining
        # 接受长度必须使用服务端暴露的统计量
        verify_ct = meta.get("spec_verify_ct")
        accept_length = meta.get(
            "spec_accept_length"
        )
        if accept_length is None and verify_ct:
            accept_length = (
                    completion_tokens / verify_ct
            )

        result.update({
            "success": True,
            "finish_s": end - start_time,
            "prompt_tokens": meta.get("prompt_tokens"),
            "completion_tokens": completion_tokens,
            "first_chunk_tokens": first_token_count,
            "ttft_ms": (
                               first_token_time - begin
                       ) * 1000,
            "tpot_ms": tpot,
            "e2e_ms": (end - begin) * 1000,
            "spec_verify_ct": verify_ct,
            "spec_accept_length": accept_length
        })

    except Exception as e:
        result.update({
            "error": repr(e),
            "finish_s": (
                    time.perf_counter() - start_time
            )
        })
    return result


# ==========================================
# 5. 监控服务端自适应状态
# ==========================================

async def monitor(session, args, start, stop):
    path = Path(args.output) / "monitor.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        while not stop.is_set():
            record = {
                "time_s": round(
                    time.perf_counter() - start, 3
                )
            }
            try:
                async with session.get(
                        args.url + "/server_info",
                        timeout=aiohttp.ClientTimeout(
                            total=5
                        )
                ) as response:

                    response.raise_for_status()

                    info = await response.json()

                    # 保留原始状态，兼容不同SGLang版本
                    record["server_info"] = info

            except Exception as e:
                record["error"] = repr(e)

            f.write(
                json.dumps(
                    record, ensure_ascii=False
                ) + "\n"
            )

            f.flush()

            try:
                await asyncio.wait_for(
                    stop.wait(),
                    timeout=args.monitor_interval
                )
            except asyncio.TimeoutError:
                pass


# ==========================================
# 6. 汇总结果
# ==========================================

def summarize(rows, duration):
    ok = [r for r in rows if r["success"]]

    def values(key):
        return [
            r[key] for r in ok
            if r.get(key) is not None
        ]

    output_tokens = sum(
        values("completion_tokens")
    )

    verify_rows = [
        r for r in ok
        if r.get("spec_verify_ct", 0)
           and r["spec_verify_ct"] > 0
    ]

    verify_total = sum(
        r["spec_verify_ct"] for r in verify_rows
    )

    weighted_accept = None

    if verify_total > 0:
        weighted_accept = sum(
            r["completion_tokens"]
            for r in verify_rows
        ) / verify_total

    return {
        "requests": len(rows),
        "success": len(ok),
        "failed": len(rows) - len(ok),
        "duration_s": duration,
        "output_tokens": output_tokens,
        "output_tokens_per_s":
            output_tokens / duration
            if duration > 0 else None,
        "request_throughput":
            len(ok) / duration
            if duration > 0 else None,
        "mean_ttft_ms":
            mean(values("ttft_ms")),
        "p95_ttft_ms":
            percentile(values("ttft_ms"), 95),
        "mean_tpot_ms":
            mean(values("tpot_ms")),
        "p95_tpot_ms":
            percentile(values("tpot_ms"), 95),
        "mean_e2e_ms":
            mean(values("e2e_ms")),
        "p95_e2e_ms":
            percentile(values("e2e_ms"), 95),
        "mean_accept_length":
            mean(values("spec_accept_length")),
        "tokens_per_verify":
            weighted_accept,

        "p95_dispatch_delay_ms":
            percentile(
                values("dispatch_delay_ms"), 95
            )
    }


# ==========================================
# 7. 执行压测
# ==========================================

async def benchmark(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    schedule, planned_duration = build_schedule(
        args
    )
    with open(output / "schedule.json", "w",
              encoding="utf-8") as f:
        json.dump(
            schedule, f,
            ensure_ascii=False, indent=2
        )

    print("实验名称:", args.name)
    print("目标地址:", args.url)
    print("请求总数:", len(schedule))
    print("计划时间:", planned_duration)
    print("输出长度:", args.output_len)

    connector = aiohttp.TCPConnector(limit=0)
    timeout = aiohttp.ClientTimeout(
        total=args.timeout
    )
    async with aiohttp.ClientSession(
            connector=connector,
            timeout=timeout
    ) as session:
        # 正式实验前预热
        print("开始预热...")

        for batch in [1, 8, 32, 64]:

            if batch > args.warmup_max_bs:
                continue

            warmup_start = time.perf_counter()

            jobs = [{
                "id": -i - 1,
                "cycle": -1,
                "phase": "WARMUP",
                "kind": "code",
                "arrival": 0,
                "prompt": (
                        f"预热任务{batch}-{i}\n"
                        + PROMPTS["code"][0]
                )
            } for i in range(batch)]

            warmup_results = await asyncio.gather(
                *[
                    send_request(
                        session, args,
                        job, warmup_start
                    )
                    for job in jobs
                ]
            )

            if not all(
                    r["success"] for r in warmup_results
            ):
                raise RuntimeError(
                    "预热失败，请检查服务端日志"
                )

            print(f"Warmup BS={batch} complete")

        print("正式压测开始...")

        start = time.perf_counter()

        stop = asyncio.Event()

        monitor_task = asyncio.create_task(
            monitor(session, args, start, stop)
        )

        tasks = [
            asyncio.create_task(
                send_request(
                    session, args, job, start
                )
            )
            for job in schedule
        ]

        results = await asyncio.gather(*tasks)

        # 确保所有实验具有相同的流量注入窗口
        remaining = (
                planned_duration
                - (time.perf_counter() - start)
        )

        if remaining > 0:
            await asyncio.sleep(remaining)

        duration = time.perf_counter() - start

        stop.set()
        await monitor_task

    summary = summarize(results, duration)

    summary.update({
        "name": args.name,
        "seed": args.seed,
        "output_len": args.output_len,
        "planned_duration_s": planned_duration,
        "drain_s": max(
            0, duration - planned_duration
        ),
        "rate_scale": args.rate_scale
    })

    phase_results = []

    for cycle in range(args.cycles):

        for phase, rate, kind in PHASES:
            rows = [
                r for r in results
                if r["cycle"] == cycle
                   and r["phase"] == phase
            ]

            # 按请求到达阶段分组。
            # 不将跨阶段完成的Token错误计入
            # 当前阶段的实际吞吐量。
            phase_summary = summarize(
                rows, args.phase_seconds
            )

            phase_summary.pop(
                "output_tokens_per_s", None
            )

            phase_summary.pop(
                "request_throughput", None
            )

            phase_summary.update({
                "cycle": cycle,
                "phase": phase,
                "request_rate":
                    rate * args.rate_scale
            })

            phase_results.append(phase_summary)

    save_csv(
        output / "requests.csv", results
    )

    save_csv(
        output / "phases.csv", phase_results
    )

    with open(output / "summary.json", "w",
              encoding="utf-8") as f:

        json.dump(
            summary, f,
            ensure_ascii=False, indent=2
        )

    print(json.dumps(
        summary, ensure_ascii=False, indent=2
    ))


# ==========================================
# 8. 自动比较实验结果
# ==========================================

def compare(files):
    rows = [
        json.loads(
            Path(file).read_text(
                encoding="utf-8"
            )
        )
        for file in files
    ]

    def fmt(v):
        return f"{v:.2f}" if v is not None else "N/A"

    print(
        f"{'NAME':<18}"
        f"{'TOK/S':>12}"
        f"{'TTFT':>12}"
        f"{'TPOT':>12}"
        f"{'P95 TPOT':>12}"
        f"{'ACCEPT':>12}"
        f"{'FAILED':>10}"
    )

    for r in rows:
        print(
            f"{r['name']:<18}"
            f"{fmt(r['output_tokens_per_s']):>12}"
            f"{fmt(r['mean_ttft_ms']):>12}"
            f"{fmt(r['mean_tpot_ms']):>12}"
            f"{fmt(r['p95_tpot_ms']):>12}"
            f"{fmt(r['mean_accept_length']):>12}"
            f"{r['failed']:>10}"
        )

    baseline = rows[0]

    for r in rows[1:]:

        speedup = (
                          r["output_tokens_per_s"]
                          / baseline["output_tokens_per_s"]
                          - 1
                  ) * 100

        print(
            f"{r['name']} vs {baseline['name']}: "
            f"吞吐收益={speedup:+.2f}%"
        )

        for key in [
            "mean_tpot_ms",
            "p95_tpot_ms",
            "mean_ttft_ms",
            "p95_e2e_ms"
        ]:

            base = baseline.get(key)
            current = r.get(key)

            if base and current is not None:
                gain = (
                               1 - current / base
                       ) * 100

                print(
                    f"  {key} 改善={gain:+.2f}%"
                )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--url", default="http://127.0.0.1:30000"
    )
    parser.add_argument(
        "--name", default="adaptive"
    )
    parser.add_argument(
        "--output", default="results/adaptive"
    )
    parser.add_argument(
        "--seed", type=int, default=42
    )

    parser.add_argument(
        "--cycles", type=int, default=2
    )

    parser.add_argument(
        "--phase-seconds", type=int, default=60
    )

    parser.add_argument(
        "--output-len", type=int, default=512
    )

    parser.add_argument(
        "--rate-scale", type=float, default=1.0
    )

    parser.add_argument(
        "--timeout", type=int, default=1800
    )

    parser.add_argument(
        "--warmup-max-bs", type=int, default=64
    )

    parser.add_argument(
        "--monitor-interval", type=float, default=2
    )

    parser.add_argument(
        "--compare", nargs="+"
    )

    args = parser.parse_args()

    args.url = args.url.rstrip("/")

    if args.compare:
        compare(args.compare)
    else:
        asyncio.run(benchmark(args))
