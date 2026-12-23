"""Diagnostic hors ligne et test LoRA sur un petit réseau synthétique."""
import json
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import psutil
import torch
import yaml
from accelerate import Accelerator
from diffusers import StableDiffusionPipeline
from peft import LoraConfig, get_peft_model
from transformers import CLIPTextModel
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]


def smoke_test():
    device = Accelerator().device
    torch.manual_seed(42)
    base = torch.nn.Sequential(torch.nn.Linear(32, 32)).to(device)
    original = base[0].weight
    snapshot = original.detach().clone()
    model = get_peft_model(base, LoraConfig(r=4, target_modules=["0"]))
    trainable = {k: v for k, v in model.named_parameters() if v.requires_grad}
    assert trainable and all("lora_" in k for k in trainable)
    previous = [p.detach().clone() for p in trainable.values()]
    optimizer = torch.optim.AdamW(trainable.values(), lr=0.001, weight_decay=0)
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        result = model(torch.randn(8, 32, device=device))
    loss = result.float().square().mean()
    assert torch.isfinite(loss)
    loss.backward()
    optimizer.step()
    assert not original.requires_grad and torch.equal(original, snapshot)
    assert any(not torch.equal(a, b) for a, b in zip(previous, trainable.values()))
    return dict(device=str(device), dtype=str(result.dtype), rank=4,
                trainable=sum(p.numel() for p in trainable.values()),
                base_frozen=True, adapter_updated=True)


def main():
    config = yaml.safe_load((ROOT / "config/project.yaml").read_text(encoding="utf8"))
    assert list(config["experiments"].values()) == [
        [r, s] for r in (4, 8, 16) for s in (500, 1000)]
    ram = psutil.virtual_memory()
    disks = {p.anchor for p in (ROOT, Path.home())}
    report = dict(
        utc=datetime.now(timezone.utc).isoformat(), system=platform.platform(),
        python=platform.python_version(), cpu=platform.processor(),
        cores=psutil.cpu_count(logical=False), threads=psutil.cpu_count(),
        git=subprocess.check_output(["git", "--version"], text=True).strip(),
        ram_gib=round(ram.total / 2**30, 2), available_gib=round(ram.available / 2**30, 2),
        free_disk_gib={d: round(shutil.disk_usage(d).free / 2**30, 2) for d in disks},
        packages={p: version(p) for p in ("torch", "torchvision", "diffusers",
                  "transformers", "peft", "accelerate", "huggingface-hub", "safetensors")},
        cuda_runtime=torch.version.cuda, nvcc=shutil.which("nvcc"),
        cuda_available=torch.cuda.is_available(), gpu=[])
    if shutil.which("nvidia-smi"):
        report["driver"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True).strip()
    if report["cuda_available"]:
        for i in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(i)
            report["gpu"].append(dict(name=torch.cuda.get_device_name(i),
                                      free_mib=free // 2**20, total_mib=total // 2**20))
    report["synthetic_test"] = smoke_test()
    output = json.dumps(report, ensure_ascii=False, indent=2)
    (ROOT / "docs/environment.json").write_text(output + "\n", encoding="utf8")
    print(output)


if __name__ == "__main__":
    main()
