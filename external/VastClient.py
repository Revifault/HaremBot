import config
from paths import *
import os
from pathlib import Path
from dotenv import load_dotenv
from vastai import VastAI
import time
import subprocess
import shlex
from external.HuggingFaceCloud import upload_huggingface_repo

env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

vastai_key = os.getenv('VAST_AI_API_KEY')
vast = VastAI(api_key=vastai_key)
user = vast.show_user()
BlackListedMachines = {155202}


class CloudMachine:
    print("user initialized at:", user)
    Base_Model = config.Base_Model
    reqs = " ".join(shlex.quote(r) for r in config.CLOUD_COMPUTING_REQUIREMENTS)
    ON_START = (
        "("
        "mkdir -p /workspace/utils /workspace/data /workspace/results && "
        "apt-get update -qq > /workspace/install.log 2>&1 && "
        "apt-get install -y --no-install-recommends rsync build-essential >> /workspace/install.log 2>&1 && "
        "pip install uv >> /workspace/install.log 2>&1 && "
        f"uv pip install --system {reqs} >> /workspace/install.log 2>&1 && "
        "touch /workspace/.deploy_ready"
        ") || touch /workspace/.deploy_failed"
    )

    def __init__(self, gpuName : str, gpuRam : float, diskSpace : int, dollarPerHour : float, model_id : int):
        self.gpuName = gpuName
        self.gpuRam = float(gpuRam)
        self.diskSpace = diskSpace
        self.dollarPerHour = dollarPerHour
        self.instance_id = None
        self.model_id = model_id

    def rent_GPU_Instance(self):
        offers = vast.search_offers(
            query= (
                f"gpu_name={self.gpuName} num_gpus=1 gpu_ram>={self.gpuRam} "
                "verified=true direct_port_count>=1 rentable=true "
                f"dph<={self.dollarPerHour} disk_space>={self.diskSpace} "
                "reliability>=0.9 cuda_vers>=12.8"
                    ),     # direct_port_count>=1 At least 1 directly accessible port (needed for direct SSH)
            order= "dlperf_usd-",      #Sort by DL performance per dollar, best value first
            limit= 5,
        )
        if not offers:
            raise Exception("No offers found")
        #Rent the machine using create_instance
        for offer in offers:
            if offer["id"] not in BlackListedMachines:
                chosenOffer = offer
            else:
                raise Exception("No offers found")

        rentedMachine = vast.create_instance(
            id= chosenOffer["id"],
            image="pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime",
            disk=self.diskSpace,
            onstart_cmd=self.ON_START,
            ssh=True,
            direct=True,
        )
        self.instance_id = rentedMachine["new_contract"]
        while True:
            info = vast.show_instance(id=self.instance_id)
            status = info.get("actual_status")
            print(f"Status: {status}")
            if status == "running":
                break
            time.sleep(10)

    def wait_for_deployment(self, timeout=3600):
        ssh_url = vast.ssh_url(id=self.instance_id)
        host, port = ssh_url.replace("ssh://", "").split("@")[1].split(":")
        start = time.time()
        while time.time() - start < timeout:
            try:
                r = subprocess.run(
                    ["ssh", "-p", port,
                     "-o", "StrictHostKeyChecking=no",
                     "-o", "UserKnownHostsFile=/dev/null",
                     "-o", "BatchMode=yes",
                     "-o", "ConnectTimeout=10",
                     "-o", "ServerAliveInterval=5",
                     "-o", "ServerAliveCountMax=3",
                     f"root@{host}",
                     "test -f /workspace/.deploy_ready && echo DEPLOYMENT_READY; "
                     "test -f /workspace/.deploy_failed && echo DEPLOYMENT_FAILED; "
                     "tail -n 3 /workspace/install.log 2>/dev/null"],
                    capture_output=True, text=True, timeout=30,
                )
            except subprocess.TimeoutExpired:
                print(f"[{int(time.time() - start)}s] ssh hung, retrying")
                time.sleep(15)
                continue
            if r.returncode == 255:
                print(f"[{int(time.time() - start)}s] SSH not reachable: {r.stderr.strip()[-150:]}")
            elif "DEPLOYMENT_READY" in r.stdout:
                print("Dependencies ready")
                return
            elif "DEPLOYMENT_FAILED" in r.stdout:
                raise RuntimeError("pip install failed:\n" + r.stdout)
            else:
                print(f"[{int(time.time() - start)}s] SSH ok, installing... last log: {r.stdout.strip()[-150:]}")
            time.sleep(15)
        raise TimeoutError("Deployment did not finish. Check /workspace/install.log")

    def resume_instance(self, instance_id, timeout=600):
        self.instance_id = instance_id
        vast.start_instance(id=instance_id)

        deadline = time.time() + timeout
        while time.time() < deadline:
            info = vast.show_instance(id=instance_id)
            if info.get("actual_status") == "running":
                return True
            time.sleep(15)

        vast.stop_instance(id=instance_id)  # cancel the pending start
        return False

    def run_training(self, on_log):
        ssh_url = vast.ssh_url(id=self.instance_id)
        host, port = ssh_url.replace("ssh://", "").split("@")[1].split(":")
        repo_id = "minhphamtdn2310/HaremBot"
        start_cmd = (
            f"export HF_TOKEN={shlex.quote(config.huggingface_token)} && "
            f"export author_id={shlex.quote(str(self.model_id))} && "
            f"export Base_Model={shlex.quote(self.Base_Model)} && "
            "cd /workspace && "
            "rm -f .training_done .training_failed && "
            f"hf download {shlex.quote(repo_id)} --repo-type dataset --local-dir /workspace >> /workspace/install.log 2>&1 && "
            "ls -R /workspace/data/ && "
            "{ nohup sh -c 'python utils/TrainModel.py > train.log 2>&1 "
            "&& touch .training_done || touch .training_failed' > /dev/null 2>&1 & }"
        )
        subprocess.run(
            ["ssh", "-p", port, "-o", "StrictHostKeyChecking=no", f"root@{host}", start_cmd],
            check=True
        )
        print("Training started in the background. Waiting for completion...")
        on_log("Training started. Waiting for completion...")

        start_time = time.time()
        timeout = 26967
        while time.time() - start_time < timeout:
            check_cmd = (
                "test -f /workspace/.training_done && echo TRAINING_DONE; "
                "test -f /workspace/.training_failed && echo TRAINING_FAILED; "
                "tail -n 2 /workspace/train.log"
            )
            try:
                r = subprocess.run(
                    ["ssh", "-p", port, "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=10", f"root@{host}", check_cmd],
                    capture_output=True, text=True, timeout=30
                )
                if "TRAINING_DONE" in r.stdout:
                    print("Training finished successfully!")
                    return
                elif "TRAINING_FAILED" in r.stdout:
                    print("Training failed! Downloading logs...")
                    subprocess.run([
                        "scp", "-P", port,
                        "-o", "StrictHostKeyChecking=no",
                        f"root@{host}:/workspace/train.log",
                        f"{CLOUD_DATA_DIR}/logs/train.log",
                    ])
                    raise RuntimeError("Training failed. Check train.log")
                print(f"Still training... Last log: {r.stdout.strip()}")

                on_log(r.stdout.strip())

            except subprocess.TimeoutExpired:
                print("SSH connection timed out. The server might be busy or the network dropped. Retrying in 60s...")

            except subprocess.CalledProcessError as e:
                print(f"SSH error: {e}. Retrying in 60s...")

            time.sleep(60)
        raise TimeoutError("Training timed out.")

    def close_Instance(self):
        if self.instance_id is not None:
            vast.destroy_instance(id=self.instance_id)
        else:
            raise Exception("Instance not found")


# dummy example code
def CloudComputeWaifu():
    machine = CloudMachine("RTX_5060_Ti", 16, 80, 0.4)
    try:
        machine.rent_GPU_Instance()
        machine.wait_for_deployment()
        machine.load_prerequisites()
        machine.run_training()
    finally:
        # if machine.instance_id is not None:
        #     machine.close_Instance()
        pass


# if __name__ == "__main__":
#     machine = CloudMachine("RTX_5060_Ti", 16, 80, 0.4, 6969)
#     machine.resume_instance(65272120)
#     machine.load_prerequisites()
#     machine.run_training()