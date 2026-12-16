import base64
import json
import re
import time
import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

REGION = "us-east-2"
BUCKET = "tcss462-image-processing"

LAMBDAS = [
    "switchboard-x86", "blur-x86", "flip-x86", "resize-x86",
    "switchboard-arm", "blur-arm", "flip-arm", "resize-arm",
]

EXPECTED_IMAGES = [
    "input/mallard_small.jpg",
    "input/mallard_medium.png",
    "input/mallard_large.png",
]

cfg = Config(region_name=REGION, read_timeout=90, connect_timeout=15)
lam = boto3.client("lambda", config=cfg)
s3 = boto3.client("s3", config=cfg)


def parse_report_line(log_b64: str) -> dict:
    """Extract AWS Lambda REPORT metrics from base64-encoded tail logs."""
    if not log_b64:
        return {}
    text = base64.b64decode(log_b64).decode("utf-8", errors="replace")
    metrics = {}
    for line in text.splitlines():
        if line.startswith("REPORT RequestId:"):
            m_dur = re.search(r"Duration:\s*([\d.]+)\s*ms", line)
            m_bill = re.search(r"Billed Duration:\s*([\d.]+)\s*ms", line)
            m_init = re.search(r"Init Duration:\s*([\d.]+)\s*ms", line)
            m_mem = re.search(r"Max Memory Used:\s*(\d+)\s*MB", line)
            if m_dur:
                metrics["aws_duration_ms"] = float(m_dur.group(1))
            if m_bill:
                metrics["aws_billed_ms"] = float(m_bill.group(1))
            if m_init:
                metrics["aws_init_ms"] = float(m_init.group(1))
            if m_mem:
                metrics["aws_max_mem_mb"] = int(m_mem.group(1))
    return metrics


def invoke_lambda(fn_name: str, payload: dict) -> dict:
    t0 = time.perf_counter()
    resp = lam.invoke(
        FunctionName=fn_name,
        InvocationType="RequestResponse",
        LogType="Tail",
        Payload=json.dumps(payload).encode("utf-8"),
    )
    rtt_ms = (time.perf_counter() - t0) * 1000.0
    body = json.loads(resp["Payload"].read().decode("utf-8"))
    report = parse_report_line(resp.get("LogResult", ""))
    return {
        "fn": fn_name,
        "status_code": resp.get("StatusCode"),
        "func_error": resp.get("FunctionError"),
        "rtt_ms": round(rtt_ms, 1),
        "body": body,
        "report": report,
    }


def check_lambdas():
    print("\n=== 1. CHECKING ALL 8 LAMBDA CONFIGURATIONS ===")
    for fn in LAMBDAS:
        try:
            c = lam.get_function_configuration(FunctionName=fn)
            print(
                f"  [OK] {fn:16s} | {c['Runtime']:6s} | {c['Architectures'][0]:6s} | "
                f"{c['MemorySize']}MB | {c['Timeout']}s | {c['CodeSize']/1e6:.2f}MB | "
                f"Handler: {c['Handler']}"
            )
        except ClientError as e:
            print(f"  [FAIL] {fn:16s} | {e.response['Error']['Message']}")


def check_s3_inputs():
    print("\n=== 2. CHECKING S3 INPUT DATASET ===")
    for key in EXPECTED_IMAGES:
        try:
            head = s3.head_object(Bucket=BUCKET, Key=key)
            size_mib = head["ContentLength"] / (1024 * 1024)
            print(f"  [OK] s3://{BUCKET}/{key} ({size_mib:.2f} MiB)")
        except ClientError as e:
            print(f"  [FAIL] s3://{BUCKET}/{key} | {e.response['Error']['Message']}")


def check_cold_start_permission():
    print("\n=== 3. CHECKING COLD-START FORCE PERMISSION (UpdateFunctionConfiguration) ===")
    fn = "switchboard-x86"
    try:
        curr = lam.get_function_configuration(FunctionName=fn)
        env_vars = curr.get("Environment", {}).get("Variables", {})
        env_vars["CACHE_BUST"] = str(int(time.time()))
        lam.update_function_configuration(
            FunctionName=fn,
            Environment={"Variables": env_vars},
        )
        print("  [OK] UpdateFunctionConfiguration ALLOWED -> Phase 2 can force cold starts cleanly.")
    except ClientError as e:
        print(
            f"  [DENIED] UpdateFunctionConfiguration blocked: {e.response['Error']['Code']}. "
            "Ask Roman to add lambda:UpdateFunctionConfiguration, or use concurrent bursts/hibernation."
        )


def print_result(label: str, res: dict):
    b = res["body"]
    r = res["report"]
    status = b.get("status", "UNKNOWN")
    if res["func_error"] or status != "success":
        print(f"  [FAIL] {label}: func_error={res['func_error']}, body={b}")
        return
    print(
        f"  [OK] {label:28s} | RTT={res['rtt_ms']:7.1f}ms | "
        f"SAAF_rt={b.get('runtime')}ms | Billed={r.get('aws_billed_ms')}ms | "
        f"Init={r.get('aws_init_ms', 0)}ms | Mem={r.get('aws_max_mem_mb')}MB | "
        f"newc={b.get('newcontainer')} | "
        f"dl={b.get('downloadTimeMs')}ms proc={b.get('processTimeMs')}ms ul={b.get('uploadTimeMs')}ms | "
        f"tmpHits={b.get('tmpCacheHits', 'N/A')}"
    )


def smoke_test_large():
    print("\n=== 4. STRESS SMOKE TEST ON mallard_large.png (12.90 MiB) ===")
    img = "input/mallard_large.png"

    for arch in ["x86", "arm"]:
        # A. Switchboard S3-backed (3-op chained test)
        sb_fn = f"switchboard-{arch}"
        res_s3 = invoke_lambda(sb_fn, {
            "bucket": BUCKET,
            "inputKey": img,
            "outputKey": f"output/p1_sb_s3_{arch}.png",
            "storageMode": "s3",
            "operations": ["blur", "flip", "resize"],
            "blurRadius": 5,
            "flipDirection": "horizontal",
            "scale": 0.5,
        })
        print_result(f"Switchboard-S3 ({arch})", res_s3)

        # B. Switchboard /tmp-cached (3-op chained test)
        res_tmp = invoke_lambda(sb_fn, {
            "bucket": BUCKET,
            "inputKey": img,
            "outputKey": f"output/p1_sb_tmp_{arch}.png",
            "storageMode": "tmp",
            "operations": ["blur", "flip", "resize"],
            "blurRadius": 5,
            "flipDirection": "horizontal",
            "scale": 0.5,
        })
        print_result(f"Switchboard-tmp ({arch})", res_tmp)

        # C. Full Service Isolation (3 separate Lambdas: blur -> flip -> resize)
        k1 = f"in-process/p1_iso_{arch}_step1_blur.png"
        k2 = f"in-process/p1_iso_{arch}_step2_flip.png"
        k3 = f"output/p1_iso_{arch}_final.png"

        r1 = invoke_lambda(f"blur-{arch}", {
            "bucket": BUCKET, "inputKey": img, "outputKey": k1, "blurRadius": 5
        })
        print_result(f"Isolation-Blur ({arch})", r1)

        r2 = invoke_lambda(f"flip-{arch}", {
            "bucket": BUCKET, "inputKey": k1, "outputKey": k2, "flipDirection": "horizontal"
        })
        print_result(f"Isolation-Flip ({arch})", r2)

        r3 = invoke_lambda(f"resize-{arch}", {
            "bucket": BUCKET, "inputKey": k2, "outputKey": k3, "scale": 0.5
        })
        print_result(f"Isolation-Resize ({arch})", r3)


if __name__ == "__main__":
    check_lambdas()
    check_s3_inputs()
    check_cold_start_permission()
    smoke_test_large()
    print("\nPhase 1 verification complete.")
