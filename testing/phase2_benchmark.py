import argparse
import base64
import csv
import json
import os
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import boto3
from botocore.config import Config

REGION = "us-east-2"
BUCKET = "tcss462-image-processing"
RESULTS_DIR = os.path.join("testing", "results")

ARCH_CHOICES = [
    "isolation",
    "switchboard_3call_s3",
    "switchboard_1call_s3",
    "switchboard_1call_tmp",
]

TIERS = {
    "small": {"key": "input/mallard_small.jpg", "ext": "jpg", "bytes": 459776},
    "medium": {"key": "input/mallard_medium.png", "ext": "png", "bytes": 5830082},
    "large": {"key": "input/mallard_large.png", "ext": "png", "bytes": 13579059},
}

STEP_FIELDS = [
    "timestamp_utc", "run_id", "aws_request_id", "arch", "cpu", "state", "tier",
    "image_bytes", "iteration", "step_name", "function_name", "status", "rtt_ms",
    "aws_duration_ms", "aws_billed_ms", "aws_init_ms", "aws_max_mem_mb",
    "network_overhead_ms", "saaf_runtime_ms", "saaf_user_runtime_ms",
    "saaf_framework_ms", "newcontainer", "invocations", "download_ms",
    "process_ms", "upload_ms", "tmp_cache_hits", "cpu_user_delta",
    "cpu_kernel_delta", "cpu_idle_delta", "cpu_iowait_delta",
    "cpu_steal_delta", "utilized_cpus", "page_faults_delta",
    "major_page_faults_delta", "cpu_type", "cpu_model", "boot_time",
    "saaf_uuid", "container_id", "error",
]

PIPELINE_FIELDS = [
    "timestamp_utc", "run_id", "arch", "cpu", "state", "tier", "image_bytes",
    "iteration", "status", "num_invocations", "cold_steps", "all_cold",
    "any_cold", "total_rtt_ms", "total_aws_duration_ms", "total_aws_billed_ms",
    "total_aws_init_ms", "max_mem_mb", "total_network_overhead_ms",
    "total_saaf_runtime_ms", "total_download_ms", "total_process_ms",
    "total_upload_ms", "total_tmp_cache_hits",
]


def make_lambda_client(max_pool: int = 64):
    cfg = Config(
        region_name=REGION,
        read_timeout=90,
        connect_timeout=15,
        max_pool_connections=max_pool,
        retries={"max_attempts": 1},
    )
    return boto3.client("lambda", config=cfg)


def force_cold_start(client, fn_names: list[str]):
    """Update a dummy env var to recycle all warm containers and poll until Successful."""
    bust_val = f"{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}"
    for fn in fn_names:
        curr = client.get_function_configuration(FunctionName=fn)
        env_vars = curr.get("Environment", {}).get("Variables", {})
        env_vars["CACHE_BUST"] = bust_val
        client.update_function_configuration(
            FunctionName=fn,
            Environment={"Variables": env_vars},
        )
    for fn in fn_names:
        for _ in range(30):
            status = client.get_function_configuration(FunctionName=fn).get("LastUpdateStatus")
            if status == "Successful":
                break
            if status == "Failed":
                raise RuntimeError(f"Lambda update failed for {fn}")
            time.sleep(1)
        else:
            raise TimeoutError(f"Timed out waiting for {fn} update to complete")


def get_functions_for_config(arch: str, cpu: str) -> list[str]:
    if arch == "isolation":
        return [f"blur-{cpu}", f"flip-{cpu}", f"resize-{cpu}"]
    return [f"switchboard-{cpu}"]


def parse_report_line(log_b64: str) -> dict:
    if not log_b64:
        return {}
    text = base64.b64decode(log_b64).decode("utf-8", errors="replace")
    out = {}
    for line in text.splitlines():
        if line.startswith("REPORT RequestId:"):
            for key, pat, cast in [
                ("aws_duration_ms", r"Duration:\s*([\d.]+)\s*ms", float),
                ("aws_billed_ms", r"Billed Duration:\s*([\d.]+)\s*ms", float),
                ("aws_init_ms", r"Init Duration:\s*([\d.]+)\s*ms", float),
                ("aws_max_mem_mb", r"Max Memory Used:\s*(\d+)\s*MB", int),
            ]:
                m = re.search(pat, line)
                if m:
                    out[key] = cast(m.group(1))
    return out


def invoke_once(client, fn_name: str, payload: dict) -> dict:
    t0 = time.perf_counter()
    try:
        resp = client.invoke(
            FunctionName=fn_name,
            InvocationType="RequestResponse",
            LogType="Tail",
            Payload=json.dumps(payload).encode("utf-8"),
        )
        rtt_ms = (time.perf_counter() - t0) * 1000.0
        raw_payload = resp["Payload"].read().decode("utf-8", errors="replace")
        body = json.loads(raw_payload) if raw_payload else {}
        report = parse_report_line(resp.get("LogResult", ""))
        return {
            "request_id": resp.get("ResponseMetadata", {}).get("RequestId", ""),
            "rtt_ms": round(rtt_ms, 2),
            "func_error": resp.get("FunctionError"),
            "body": body if isinstance(body, dict) else {"raw": str(body)},
            "report": report,
        }
    except Exception as e:
        rtt_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "request_id": "",
            "rtt_ms": round(rtt_ms, 2),
            "func_error": type(e).__name__,
            "body": {"status": "error", "error": str(e)},
            "report": {},
        }


def build_step_row(meta: dict, step_name: str, fn_name: str, res: dict) -> dict:
    b = res["body"]
    r = res["report"]
    billed = r.get("aws_billed_ms", 0.0)
    rtt = res["rtt_ms"]
    status = "error" if res["func_error"] or b.get("status") != "success" else "success"

    cpu_info = b.get("cpuInfo")
    first_core = (
        cpu_info[0]
        if isinstance(cpu_info, list) and cpu_info and isinstance(cpu_info[0], dict)
        else {}
    )
    cpu_type = b.get("cpuType") or first_core.get("CPU_part", "")
    cpu_model = b.get("cpuModel") or first_core.get("BogoMIPS", "")

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": meta["run_id"],
        "aws_request_id": res.get("request_id", ""),
        "arch": meta["arch"],
        "cpu": meta["cpu"],
        "state": meta["state"],
        "tier": meta["tier"],
        "image_bytes": meta["image_bytes"],
        "iteration": meta["iteration"],
        "step_name": step_name,
        "function_name": fn_name,
        "status": status,
        "rtt_ms": rtt,
        "aws_duration_ms": r.get("aws_duration_ms", 0.0),
        "aws_billed_ms": billed,
        "aws_init_ms": r.get("aws_init_ms", 0.0),
        "aws_max_mem_mb": r.get("aws_max_mem_mb", 0),
        "network_overhead_ms": round(max(0.0, rtt - billed), 2),
        "saaf_runtime_ms": b.get("runtime", 0),
        "saaf_user_runtime_ms": b.get("userRuntime", 0),
        "saaf_framework_ms": b.get("frameworkRuntime", 0),
        "newcontainer": b.get("newcontainer", -1),
        "invocations": b.get("invocations", -1),
        "download_ms": b.get("downloadTimeMs", 0),
        "process_ms": b.get("processTimeMs", 0),
        "upload_ms": b.get("uploadTimeMs", 0),
        "tmp_cache_hits": b.get("tmpCacheHits", 0),
        "cpu_user_delta": b.get("cpuUserDelta", 0.0),
        "cpu_kernel_delta": b.get("cpuKernelDelta", 0.0),
        "cpu_idle_delta": b.get("cpuIdleDelta", 0.0),
        "cpu_iowait_delta": b.get("cpuIOWaitDelta", 0.0),
        "cpu_steal_delta": b.get("cpuStealDelta", 0.0),
        "utilized_cpus": b.get("utilizedCPUs", 0.0),
        "page_faults_delta": b.get("pageFaultsDelta", 0),
        "major_page_faults_delta": b.get("majorPageFaultsDelta", 0),
        "cpu_type": cpu_type,
        "cpu_model": cpu_model,
        "boot_time": b.get("bootTime", 0),
        "saaf_uuid": b.get("uuid", ""),
        "container_id": b.get("containerID", ""),
        "error": b.get("error", res["func_error"] or ""),
    }


def run_single_pipeline(client, arch: str, cpu: str, state: str, tier: str, iteration: int):
    t_info = TIERS[tier]
    ext = t_info["ext"]
    run_id = f"{arch}_{cpu}_{state}_{tier}_{iteration}_{uuid.uuid4().hex[:6]}"
    meta = {
        "run_id": run_id,
        "arch": arch,
        "cpu": cpu,
        "state": state,
        "tier": tier,
        "image_bytes": t_info["bytes"],
        "iteration": iteration,
    }
    step_rows = []
    raw_records = []

    if arch in ("switchboard_1call_s3", "switchboard_1call_tmp"):
        mode = "s3" if arch == "switchboard_1call_s3" else "tmp"
        fn = f"switchboard-{cpu}"
        payload = {
            "bucket": BUCKET,
            "inputKey": t_info["key"],
            "outputKey": f"output/bench_{run_id}.{ext}",
            "storageMode": mode,
            "operations": ["blur", "flip", "resize"],
            "blurRadius": 5,
            "flipDirection": "horizontal",
            "scale": 0.5,
        }
        res = invoke_once(client, fn, payload)
        raw_records.append({"run_id": run_id, "step_name": "pipeline", "fn": fn, "res": res})
        step_rows.append(build_step_row(meta, "pipeline", fn, res))

    elif arch == "switchboard_3call_s3":
        fn = f"switchboard-{cpu}"
        k1 = f"in-process/bench_{run_id}_step1_blur.{ext}"
        k2 = f"in-process/bench_{run_id}_step2_flip.{ext}"
        k3 = f"output/bench_{run_id}_final.{ext}"

        steps = [
            ("blur", fn, {
                "bucket": BUCKET, "inputKey": t_info["key"], "outputKey": k1,
                "storageMode": "s3", "operation": "blur", "blurRadius": 5,
            }),
            ("flip", fn, {
                "bucket": BUCKET, "inputKey": k1, "outputKey": k2,
                "storageMode": "s3", "operation": "flip", "flipDirection": "horizontal",
            }),
            ("resize", fn, {
                "bucket": BUCKET, "inputKey": k2, "outputKey": k3,
                "storageMode": "s3", "operation": "resize", "scale": 0.5,
            }),
        ]
        for step_name, target_fn, payload in steps:
            res = invoke_once(client, target_fn, payload)
            raw_records.append({"run_id": run_id, "step_name": step_name, "fn": target_fn, "res": res})
            row = build_step_row(meta, step_name, target_fn, res)
            step_rows.append(row)
            if row["status"] != "success":
                break

    elif arch == "isolation":
        k1 = f"in-process/bench_{run_id}_step1_blur.{ext}"
        k2 = f"in-process/bench_{run_id}_step2_flip.{ext}"
        k3 = f"output/bench_{run_id}_final.{ext}"

        steps = [
            ("blur", f"blur-{cpu}", {
                "bucket": BUCKET, "inputKey": t_info["key"], "outputKey": k1, "blurRadius": 5,
            }),
            ("flip", f"flip-{cpu}", {
                "bucket": BUCKET, "inputKey": k1, "outputKey": k2, "flipDirection": "horizontal",
            }),
            ("resize", f"resize-{cpu}", {
                "bucket": BUCKET, "inputKey": k2, "outputKey": k3, "scale": 0.5,
            }),
        ]
        for step_name, target_fn, payload in steps:
            res = invoke_once(client, target_fn, payload)
            raw_records.append({"run_id": run_id, "step_name": step_name, "fn": target_fn, "res": res})
            row = build_step_row(meta, step_name, target_fn, res)
            step_rows.append(row)
            if row["status"] != "success":
                break

    expected_steps = 1 if arch in ("switchboard_1call_s3", "switchboard_1call_tmp") else 3
    all_ok = len(step_rows) == expected_steps and all(r["status"] == "success" for r in step_rows)
    cold_steps = sum(1 for r in step_rows if r["newcontainer"] == 1)

    pipeline_row = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "arch": arch,
        "cpu": cpu,
        "state": state,
        "tier": tier,
        "image_bytes": t_info["bytes"],
        "iteration": iteration,
        "status": "success" if all_ok else "error",
        "num_invocations": len(step_rows),
        "cold_steps": cold_steps,
        "all_cold": int(len(step_rows) == expected_steps and cold_steps == expected_steps),
        "any_cold": int(cold_steps > 0),
        "total_rtt_ms": round(sum(r["rtt_ms"] for r in step_rows), 2),
        "total_aws_duration_ms": round(sum(r["aws_duration_ms"] for r in step_rows), 2),
        "total_aws_billed_ms": round(sum(r["aws_billed_ms"] for r in step_rows), 2),
        "total_aws_init_ms": round(sum(r["aws_init_ms"] for r in step_rows), 2),
        "max_mem_mb": max((r["aws_max_mem_mb"] for r in step_rows), default=0),
        "total_network_overhead_ms": round(sum(r["network_overhead_ms"] for r in step_rows), 2),
        "total_saaf_runtime_ms": sum(r["saaf_runtime_ms"] for r in step_rows),
        "total_download_ms": sum(r["download_ms"] for r in step_rows),
        "total_process_ms": sum(r["process_ms"] for r in step_rows),
        "total_upload_ms": sum(r["upload_ms"] for r in step_rows),
        "total_tmp_cache_hits": sum(r["tmp_cache_hits"] for r in step_rows),
    }
    return step_rows, pipeline_row, raw_records


def append_rows(path: str, fieldnames: list, rows: list):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            w.writeheader()
        w.writerows(rows)


def append_jsonl(path: str, records: list):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")


def main():
    p = argparse.ArgumentParser(description="TCSS 462 Phase 2 Automated Benchmark Runner (4-Mode Ablation)")
    p.add_argument("--archs", nargs="+", default=ARCH_CHOICES, choices=ARCH_CHOICES)
    p.add_argument("--cpus", nargs="+", default=["x86", "arm"], choices=["x86", "arm"])
    p.add_argument("--tiers", nargs="+", default=["small", "medium", "large"], choices=["small", "medium", "large"])
    p.add_argument("--states", nargs="+", default=["warm", "cold"], choices=["warm", "cold"])
    p.add_argument("--cold-mode", default="burst", choices=["burst", "sequential"],
                   help="burst: 1 cache-bust + N concurrent calls; sequential: cache-bust before every call")
    p.add_argument("--runs", type=int, default=50, help="Iterations per configuration")
    p.add_argument("--tag", default="final", help="Output filename suffix")
    args = p.parse_args()

    steps_csv = os.path.join(RESULTS_DIR, f"benchmark_steps_{args.tag}.csv")
    pipes_csv = os.path.join(RESULTS_DIR, f"benchmark_pipelines_{args.tag}.csv")
    raw_jsonl = os.path.join(RESULTS_DIR, f"benchmark_raw_{args.tag}.jsonl")
    client = make_lambda_client(max_pool=max(64, args.runs + 16))

    suite_t0 = time.perf_counter()

    for state in args.states:
        for arch in args.archs:
            for cpu in args.cpus:
                fns = get_functions_for_config(arch, cpu)
                for tier in args.tiers:
                    cfg_t0 = time.perf_counter()
                    label = f"{arch} | {cpu} | {state} | {tier}"
                    print(f"\n>>> Running {label} ({args.runs} iterations)...")

                    if state == "warm":
                        # 1 throwaway warmup call
                        run_single_pipeline(client, arch, cpu, "warmup", tier, 0)
                        ok_count, warm_count = 0, 0
                        for i in range(1, args.runs + 1):
                            s_rows, p_row, raw_recs = run_single_pipeline(client, arch, cpu, state, tier, i)
                            append_rows(steps_csv, STEP_FIELDS, s_rows)
                            append_rows(pipes_csv, PIPELINE_FIELDS, [p_row])
                            append_jsonl(raw_jsonl, raw_recs)
                            if p_row["status"] == "success":
                                ok_count += 1
                            if p_row["any_cold"] == 0:
                                warm_count += 1
                            if i % 10 == 0 or i == args.runs:
                                print(f"  [{i}/{args.runs}] last_rtt={p_row['total_rtt_ms']}ms billed={p_row['total_aws_billed_ms']}ms")
                        elapsed = time.perf_counter() - cfg_t0
                        print(f"  Done in {elapsed:.1f}s: {ok_count}/{args.runs} ok, {warm_count}/{args.runs} strictly warm")

                    elif state == "cold" and args.cold_mode == "burst":
                        print(f"  Forcing cold start on {fns}...")
                        force_cold_start(client, fns)
                        all_s, all_p, all_raw = [], [], []
                        with ThreadPoolExecutor(max_workers=args.runs) as ex:
                            futs = [
                                ex.submit(run_single_pipeline, client, arch, cpu, state, tier, i)
                                for i in range(1, args.runs + 1)
                            ]
                            for fut in as_completed(futs):
                                s_rows, p_row, raw_recs = fut.result()
                                all_s.extend(s_rows)
                                all_p.append(p_row)
                                all_raw.extend(raw_recs)
                        append_rows(steps_csv, STEP_FIELDS, all_s)
                        append_rows(pipes_csv, PIPELINE_FIELDS, all_p)
                        append_jsonl(raw_jsonl, all_raw)
                        ok_count = sum(1 for r in all_p if r["status"] == "success")
                        avg_cold = sum(r["cold_steps"] for r in all_p) / max(len(all_p), 1)
                        elapsed = time.perf_counter() - cfg_t0
                        print(f"  Done in {elapsed:.1f}s: {ok_count}/{args.runs} ok, avg_cold_steps={avg_cold:.2f}")

                    elif state == "cold" and args.cold_mode == "sequential":
                        ok_count = 0
                        total_cold_steps = 0
                        for i in range(1, args.runs + 1):
                            force_cold_start(client, fns)
                            s_rows, p_row, raw_recs = run_single_pipeline(client, arch, cpu, state, tier, i)
                            append_rows(steps_csv, STEP_FIELDS, s_rows)
                            append_rows(pipes_csv, PIPELINE_FIELDS, [p_row])
                            append_jsonl(raw_jsonl, raw_recs)
                            if p_row["status"] == "success":
                                ok_count += 1
                            total_cold_steps += p_row["cold_steps"]
                            if i % 10 == 0 or i == args.runs:
                                print(f"  [{i}/{args.runs}] last_rtt={p_row['total_rtt_ms']}ms init={p_row['total_aws_init_ms']}ms cold_steps={p_row['cold_steps']}")
                        elapsed = time.perf_counter() - cfg_t0
                        avg_cold = total_cold_steps / max(args.runs, 1)
                        print(f"  Done in {elapsed:.1f}s: {ok_count}/{args.runs} ok, avg_cold_steps={avg_cold:.2f}")

    total_min = (time.perf_counter() - suite_t0) / 60.0
    print(f"\nAll requested benchmarks complete in {total_min:.1f} min.\n  Steps: {steps_csv}\n  Pipelines: {pipes_csv}\n  Raw: {raw_jsonl}")


if __name__ == "__main__":
    main()
