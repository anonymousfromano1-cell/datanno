import subprocess
import time
import requests

_process = None


def start_vllm(model_id: str, port: int = 8000, api_key: str = "token"):
    global _process

    cmd = [
        "vllm", "serve", model_id,
        "--port", str(port),
        "--api-key", api_key,
        "--gpu-memory-utilization", "0.95",
    ]

    print(f"[vllm] iniciando {model_id}...")
    _process = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    base_url = f"http://localhost:{port}/health"
    for _ in range(120):
        try:
            r = requests.get(base_url, timeout=2)
            if r.status_code == 200:
                print(f"[vllm] servidor pronto ({model_id})")
                return
        except requests.exceptions.ConnectionError:
            pass
        time.sleep(5)

    stop_vllm()
    raise RuntimeError(f"[vllm] timeout ao iniciar {model_id}")


def stop_vllm():
    global _process
    if _process is not None:
        print("[vllm] encerrando servidor...")
        _process.terminate()
        try:
            _process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            _process.kill()
        _process = None
        print("[vllm] servidor encerrado")
