import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def log(message: str) -> None:
    print(f"[MemAgentRunner] {message}", flush=True)


def parse_model_spec(spec: str):
    if "=" not in spec:
        raise ValueError(f"Invalid model spec {spec!r}. Expected TAG=PATH.")
    tag, path = spec.split("=", 1)
    tag = tag.strip()
    path = path.strip()
    if not tag or not path:
        raise ValueError(f"Invalid model spec {spec!r}. Expected TAG=PATH.")
    return tag, path


def try_shutdown_serve(dash_port: int) -> None:
    try:
        subprocess.run(
            f"yes | serve shutdown -a http://localhost:{dash_port}",
            shell=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    except Exception:
        pass


def fetch_models_json(url: str):
    with _NO_PROXY_OPENER.open(url, timeout=10) as response:
        payload = response.read().decode("utf-8")
    return payload


def check_torch_cuda(python_bin: str, env: dict[str, str]) -> None:
    probe = subprocess.run(
        [
            python_bin,
            "-c",
            (
                "import os,sys,torch; "
                "print('exe=',sys.executable); "
                "print('CVD=',os.getenv('CUDA_VISIBLE_DEVICES','')); "
                "print('is_available=',torch.cuda.is_available()); "
                "print('count=',torch.cuda.device_count()); "
                "sys.exit(0 if torch.cuda.is_available() else 1)"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode != 0:
        detail = (probe.stdout or "") + (probe.stderr or "")
        detail = detail.strip()
        raise RuntimeError(
            "CUDA is not available in the selected Python/runtime environment. "
            f"Python={python_bin}. Details:\n{detail}"
        )


def wait_for_server(
    serve_port: int,
    timeout_s: int,
    process: subprocess.Popen | None = None,
) -> None:
    deadline = time.time() + timeout_s
    models_url = f"http://127.0.0.1:{serve_port}/v1/models"
    health_url = f"http://127.0.0.1:{serve_port}/health"
    while time.time() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(
                f"Model server exited early with code={process.returncode} before becoming ready."
            )
        try:
            payload = fetch_models_json(models_url)
            model_ids = []
            try:
                parsed = json.loads(payload)
                if isinstance(parsed, dict):
                    data = parsed.get("data", [])
                    if isinstance(data, list):
                        for item in data:
                            if isinstance(item, dict):
                                model_id = item.get("id")
                                if isinstance(model_id, str):
                                    model_ids.append(model_id)
            except Exception:
                pass

            if model_ids:
                log(f"Connected to model server (models={model_ids}).")
                return

            # Fallback: treat a healthy endpoint as ready even if model ids are unavailable.
            with _NO_PROXY_OPENER.open(health_url, timeout=10) as response:
                if response.status == 200:
                    log("Connected to model server (health endpoint ready).")
                    return
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(5)
    raise TimeoutError(f"Timed out waiting for model server readiness at {models_url}.")


def start_server(
    memagent_root: Path,
    python_bin: str,
    server_backend: str,
    model_path: str,
    tensor_parallel: int,
    serve_host: str,
    serve_port: int,
    dash_port: int,
    vllm_dtype: str,
    vllm_gpu_memory_utilization: float,
    vllm_max_model_len: int,
):
    project_root = Path(__file__).resolve().parent
    expected_model_id = Path(model_path).name if Path(model_path).is_dir() else model_path

    if server_backend == "memagent-legacy":
        serve_script = memagent_root / "serve" / "llm070.py"
        if not serve_script.exists():
            raise FileNotFoundError(f"Serve script not found: {serve_script}")
        try_shutdown_serve(dash_port)
        cmd = [
            python_bin,
            str(serve_script),
            "--model",
            model_path,
            "--tp",
            str(tensor_parallel),
        ]
    elif server_backend == "vllm-openai":
        compat_server_entry = Path(__file__).resolve().parent / "vllm_api_server_compat.py"
        if not compat_server_entry.exists():
            raise FileNotFoundError(f"Compatibility server entry not found: {compat_server_entry}")
        cmd = [
            python_bin,
            str(compat_server_entry),
            "--model",
            model_path,
            "--host",
            serve_host,
            "--port",
            str(serve_port),
            "--tensor-parallel-size",
            str(tensor_parallel),
            "--served-model-name",
            expected_model_id,
            "--dtype",
            vllm_dtype,
            "--gpu-memory-utilization",
            str(vllm_gpu_memory_utilization),
        ]
        if vllm_max_model_len > 0:
            cmd.extend(["--max-model-len", str(vllm_max_model_len)])
    else:
        raise ValueError(f"Unknown server backend: {server_backend}")

    log(f"Starting server: {' '.join(cmd)}")
    env = os.environ.copy()
    current_pythonpath = env.get("PYTHONPATH", "")
    project_root_str = str(project_root)
    if current_pythonpath:
        env["PYTHONPATH"] = f"{project_root_str}:{current_pythonpath}"
    else:
        env["PYTHONPATH"] = project_root_str

    if server_backend == "vllm-openai":
        # Keep GPU visibility stable for vLLM child processes.
        env.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        env.setdefault("VLLM_PATCH_NVML_INDEX", "1")
        log(
            "vLLM env: "
            f"CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES', '')} "
            f"VLLM_WORKER_MULTIPROC_METHOD={env.get('VLLM_WORKER_MULTIPROC_METHOD', '')} "
            f"VLLM_PATCH_NVML_INDEX={env.get('VLLM_PATCH_NVML_INDEX', '')}"
        )
        check_torch_cuda(python_bin=python_bin, env=env)

    launched_process: subprocess.Popen | None = None

    def _launch(server_env: dict[str, str]) -> subprocess.Popen:
        nonlocal launched_process
        launched_process = subprocess.Popen(
            cmd,
            cwd=str(memagent_root),
            env=server_env,
            preexec_fn=os.setsid,
        )
        wait_for_server(serve_port=serve_port, timeout_s=900, process=launched_process)
        return launched_process

    try:
        process = _launch(env)
    except (RuntimeError, TimeoutError) as exc:
        should_retry = (
            server_backend == "vllm-openai"
            and (
                "Model server exited early" in str(exc)
                or "Timed out waiting for model server" in str(exc)
            )
        )
        if not should_retry:
            raise

        if launched_process is not None and launched_process.poll() is None:
            try:
                os.killpg(os.getpgid(launched_process.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass

        retry_env = env.copy()
        retry_env["VLLM_WORKER_MULTIPROC_METHOD"] = (
            retry_env.get("VLLM_WORKER_MULTIPROC_METHOD", "").strip() or "spawn"
        )
        retry_env["VLLM_PATCH_NVML_INDEX"] = retry_env.get("VLLM_PATCH_NVML_INDEX", "").strip() or "1"
        retry_env.setdefault("VLLM_LOGGING_LEVEL", "DEBUG")
        log(
            "Model server failed on first start; retrying once with "
            f"CUDA_VISIBLE_DEVICES={retry_env.get('CUDA_VISIBLE_DEVICES', '')} "
            f"VLLM_WORKER_MULTIPROC_METHOD={retry_env['VLLM_WORKER_MULTIPROC_METHOD']}, "
            f"VLLM_PATCH_NVML_INDEX={retry_env['VLLM_PATCH_NVML_INDEX']}."
        )
        process = _launch(retry_env)

    return process


def stop_server(process: subprocess.Popen | None, dash_port: int, server_backend: str) -> None:
    if server_backend == "memagent-legacy":
        try_shutdown_serve(dash_port)
    if process is None:
        return
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGINT)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass


def summarize_jsonl(path: Path):
    total = 0
    f1_sum = 0.0
    em_sum = 0.0
    sub_em_sum = 0.0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            total += 1
            f1_sum += float(record.get("judge_f1", 0.0))
            em_sum += float(record.get("judge_em", 0.0))
            sub_em_sum += float(record.get("judge_sub_em", 0.0))
    if total == 0:
        return {
            "num_examples": 0,
            "mean_f1": 0.0,
            "mean_em": 0.0,
            "mean_sub_em": 0.0,
        }
    return {
        "num_examples": total,
        "mean_f1": f1_sum / total,
        "mean_em": em_sum / total,
        "mean_sub_em": sub_em_sum / total,
    }


def run_hqa_eval(
    python_bin: str,
    memory_eval_dir: Path,
    save_dir: Path,
    save_file: str,
    model_name: str,
    tokenizer_path: str,
    api_mode: str,
    n_proc: int,
    length: int,
    force: bool,
    dataroot: Path,
):
    save_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        python_bin,
        "ruler_hqa.py",
        "--length",
        str(length),
        "--save_dir",
        str(save_dir),
        "--save_file",
        save_file,
        "--model",
        model_name,
        "--tokenizer",
        tokenizer_path,
        "--api",
        api_mode,
        "--n_proc",
        str(n_proc),
    ]
    if force:
        cmd.append("--force")
    log(f"Running HQA eval: {' '.join(cmd)}")
    env = os.environ.copy()
    env["DATAROOT"] = str(dataroot)
    subprocess.run(cmd, cwd=str(memory_eval_dir), env=env, check=True)
    return save_dir / f"{save_file}.jsonl"


def run_general_eval(
    python_bin: str,
    memory_eval_dir: Path,
    save_dir: Path,
    save_file: str,
    model_name: str,
    tokenizer_path: str,
    api_mode: str,
    n_proc: int,
    split: str,
    length: int,
    force: bool,
    dataroot: Path,
):
    save_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        python_bin,
        "ruler_general.py",
        "--split",
        split,
        "--length",
        str(length),
        "--save_dir",
        str(save_dir),
        "--save_file",
        save_file,
        "--model",
        model_name,
        "--tokenizer",
        tokenizer_path,
        "--api",
        api_mode,
        "--n_proc",
        str(n_proc),
    ]
    if force:
        cmd.append("--force")
    log(f"Running general eval ({split}) : {' '.join(cmd)}")
    env = os.environ.copy()
    env["DATAROOT"] = str(dataroot)
    subprocess.run(cmd, cwd=str(memory_eval_dir), env=env, check=True)
    return save_dir / f"{save_file}.jsonl"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--memagent-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--model-spec", action="append", default=[], help="Format: TAG=PATH")
    parser.add_argument("--hqa-tests", type=int, nargs="+", default=[50, 100])
    parser.add_argument("--squad-tests", type=int, nargs="+", default=[32768, 65536])
    parser.add_argument("--run-hqa", type=int, default=1, choices=[0, 1])
    parser.add_argument("--run-squad", type=int, default=1, choices=[0, 1])
    parser.add_argument("--api-mode", type=str, default="recurrent", choices=["openai", "recurrent", "boxed", "recurrent-boxed"])
    parser.add_argument("--tensor-parallel", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--serve-port", type=int, default=8000)
    parser.add_argument("--dash-port", type=int, default=8265)
    parser.add_argument("--serve-host", type=str, default="127.0.0.1")
    parser.add_argument("--dataroot-hqa", type=Path, required=True)
    parser.add_argument("--dataroot-squad", type=Path, default=None)
    parser.add_argument("--python-bin", type=str, default=sys.executable)
    parser.add_argument(
        "--server-backend",
        type=str,
        default="vllm-openai",
        choices=["vllm-openai", "memagent-legacy"],
    )
    parser.add_argument("--fallback-legacy-on-vllm-failure", type=int, default=0, choices=[0, 1])
    parser.add_argument("--vllm-dtype", type=str, default="bfloat16")
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--vllm-max-model-len", type=int, default=32768)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--recurrent-max-context-len", type=int, default=100000000000)
    parser.add_argument("--recurrent-chunk-size", type=int, default=5000)
    parser.add_argument("--recurrent-max-new", type=int, default=1024)
    args = parser.parse_args()

    if not args.model_spec:
        raise ValueError("At least one --model-spec TAG=PATH is required.")
    if args.run_hqa == 0 and args.run_squad == 0:
        raise ValueError("Both --run-hqa and --run-squad are 0. Nothing to evaluate.")

    memory_eval_dir = args.memagent_root / "taskutils" / "memory_eval"
    if not memory_eval_dir.is_dir():
        raise FileNotFoundError(f"MemAgent memory_eval directory not found: {memory_eval_dir}")

    dataroot_hqa = args.dataroot_hqa.expanduser().resolve()
    dataroot_squad = (args.dataroot_squad or args.dataroot_hqa).expanduser().resolve()
    if not dataroot_hqa.is_dir():
        raise FileNotFoundError(f"HQA dataroot not found: {dataroot_hqa}")
    if not dataroot_squad.is_dir():
        raise FileNotFoundError(f"SQuAD dataroot not found: {dataroot_squad}")

    os.environ["SERVE_PORT"] = str(args.serve_port)
    os.environ["DASH_PORT"] = str(args.dash_port)
    os.environ["SERVE_HOST"] = str(args.serve_host)
    os.environ["RECURRENT_MAX_CONTEXT_LEN"] = str(args.recurrent_max_context_len)
    os.environ["RECURRENT_CHUNK_SIZE"] = str(args.recurrent_chunk_size)
    os.environ["RECURRENT_MAX_NEW"] = str(args.recurrent_max_new)

    args.output_root.mkdir(parents=True, exist_ok=True)
    summary_rows = []

    for spec in args.model_spec:
        tag, model_path = parse_model_spec(spec)
        model_path = str(Path(model_path).expanduser().resolve())
        model_dir = Path(model_path)
        model_name = model_dir.name if model_dir.is_dir() else model_path
        tag_root = args.output_root / tag
        tag_root.mkdir(parents=True, exist_ok=True)
        log(f"========== Model {tag} ==========")

        server_process = None
        active_backend = args.server_backend
        try:
            try:
                server_process = start_server(
                    memagent_root=args.memagent_root,
                    python_bin=args.python_bin,
                    server_backend=active_backend,
                    model_path=model_path,
                    tensor_parallel=args.tensor_parallel,
                    serve_host=args.serve_host,
                    serve_port=args.serve_port,
                    dash_port=args.dash_port,
                    vllm_dtype=args.vllm_dtype,
                    vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
                    vllm_max_model_len=args.vllm_max_model_len,
                )
            except (RuntimeError, TimeoutError) as exc:
                should_fallback = (
                    active_backend == "vllm-openai"
                    and args.fallback_legacy_on_vllm_failure == 1
                )
                if not should_fallback:
                    raise
                log(
                    "vLLM backend failed to start "
                    f"({exc}). Falling back to memagent-legacy backend."
                )
                active_backend = "memagent-legacy"
                server_process = start_server(
                    memagent_root=args.memagent_root,
                    python_bin=args.python_bin,
                    server_backend=active_backend,
                    model_path=model_path,
                    tensor_parallel=args.tensor_parallel,
                    serve_host=args.serve_host,
                    serve_port=args.serve_port,
                    dash_port=args.dash_port,
                    vllm_dtype=args.vllm_dtype,
                    vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
                    vllm_max_model_len=args.vllm_max_model_len,
                )

            if args.run_hqa == 1:
                for length in args.hqa_tests:
                    save_dir = tag_root / f"ruler_hqa_{length}"
                    jsonl_path = run_hqa_eval(
                        python_bin=args.python_bin,
                        memory_eval_dir=memory_eval_dir,
                        save_dir=save_dir,
                        save_file=tag,
                        model_name=model_name,
                        tokenizer_path=model_path,
                        api_mode=args.api_mode,
                        n_proc=args.concurrency,
                        length=length,
                        force=args.force,
                        dataroot=dataroot_hqa,
                    )
                    metrics = summarize_jsonl(jsonl_path)
                    metrics.update(
                        {
                            "tag": tag,
                            "model_path": model_path,
                            "test": f"ruler_hqa_{length}",
                            "result_path": str(jsonl_path),
                        }
                    )
                    summary_rows.append(metrics)
                    log(
                        f"[Summary] {tag} ruler_hqa_{length}: "
                        f"sub_em={metrics['mean_sub_em']:.4f} em={metrics['mean_em']:.4f} "
                        f"f1={metrics['mean_f1']:.4f} n={metrics['num_examples']}"
                    )

            if args.run_squad == 1:
                for length in args.squad_tests:
                    save_dir = tag_root / f"ruler_qa_1_{length}"
                    jsonl_path = run_general_eval(
                        python_bin=args.python_bin,
                        memory_eval_dir=memory_eval_dir,
                        save_dir=save_dir,
                        save_file=tag,
                        model_name=model_name,
                        tokenizer_path=model_path,
                        api_mode=args.api_mode,
                        n_proc=args.concurrency,
                        split="qa_1",
                        length=length,
                        force=args.force,
                        dataroot=dataroot_squad,
                    )
                    metrics = summarize_jsonl(jsonl_path)
                    metrics.update(
                        {
                            "tag": tag,
                            "model_path": model_path,
                            "test": f"ruler_squad_{length}",
                            "result_path": str(jsonl_path),
                        }
                    )
                    summary_rows.append(metrics)
                    log(
                        f"[Summary] {tag} ruler_squad_{length}: "
                        f"sub_em={metrics['mean_sub_em']:.4f} em={metrics['mean_em']:.4f} "
                        f"f1={metrics['mean_f1']:.4f} n={metrics['num_examples']}"
                    )
        finally:
            stop_server(
                server_process,
                dash_port=args.dash_port,
                server_backend=active_backend,
            )

    summary_path = args.output_root / "summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary_rows, handle, ensure_ascii=False, indent=2)
    log(f"Wrote summary to {summary_path}")


if __name__ == "__main__":
    main()
