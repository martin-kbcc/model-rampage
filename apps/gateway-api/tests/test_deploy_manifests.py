from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import yaml


def test_oci_dockerfiles_compose_k8s_and_skypilot_cover_all_registered_specialists() -> None:
    repo_root = Path(__file__).resolve().parents[3]

    # 1. Verify Dockerfiles & .dockerignore exist
    for rel in (
        ".dockerignore",
        "deploy/docker/Dockerfile.gateway",
        "deploy/docker/Dockerfile.specialist",
        "deploy/docker/Dockerfile.web",
        "deploy/compose/docker-compose.prod.yml",
        "deploy/compose/.env.prod.example",
        "deploy/k8s/00-namespace-and-config.yaml",
        "deploy/k8s/01-data-and-vllm.yaml",
        "deploy/k8s/02-specialists-gpu.yaml",
        "deploy/k8s/03-gateway-and-ingress.yaml",
        "deploy/skypilot/rampage-dual-gpu.yaml",
        "deploy/skypilot/rampage-ray-batch-job.yaml",
    ):
        assert (repo_root / rel).exists(), f"Missing deployment artifact: {rel}"

    # 2. Verify 100% parity between services_registry.yaml and Compose + Kubernetes
    reg = yaml.safe_load((repo_root / "services_registry.yaml").read_text())
    services = reg.get("services", reg)
    assert len(services) >= 12

    compose = yaml.safe_load((repo_root / "deploy/compose/docker-compose.prod.yml").read_text())
    gw_compose_env = compose["services"]["gateway-api"]["environment"]

    k8s_00 = list(yaml.safe_load_all((repo_root / "deploy/k8s/00-namespace-and-config.yaml").read_text()))
    k8s_cm = next(d["data"] for d in k8s_00 if d["kind"] == "ConfigMap")

    k8s_02 = list(yaml.safe_load_all((repo_root / "deploy/k8s/02-specialists-gpu.yaml").read_text()))
    k8s_deps = {d["metadata"]["name"]: d for d in k8s_02 if d["kind"] == "Deployment"}
    k8s_svcs = {d["metadata"]["name"]: d for d in k8s_02 if d["kind"] == "Service"}

    for sid, cfg in services.items():
        url_env = cfg["url_env"]
        assert sid in compose["services"], f"{sid} missing from docker-compose.prod.yml"
        b_dir = compose["services"][sid]["build"]["args"]["SERVICE_DIR"]
        assert (repo_root / b_dir / "service.py").exists(), f"Invalid SERVICE_DIR {b_dir} for {sid}"
        assert url_env in gw_compose_env
        assert url_env in k8s_cm
        assert sid in k8s_deps and sid in k8s_svcs

    # 3. Verify Docker Compose CLI validates interpolation & schema cleanly
    if shutil.which("docker"):
        proc = subprocess.run(
            ["docker", "compose", "-f", str(repo_root / "deploy/compose/docker-compose.prod.yml"), "config", "-q"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"docker compose config failed: {proc.stderr}"

    # 4. Verify SkyPilot multi-cloud GPU & Spot batch configs parse cleanly
    sky_cluster = yaml.safe_load((repo_root / "deploy/skypilot/rampage-dual-gpu.yaml").read_text())
    sky_spot = yaml.safe_load((repo_root / "deploy/skypilot/rampage-ray-batch-job.yaml").read_text())
    assert 3000 in sky_cluster["resources"]["ports"] and 8080 in sky_cluster["resources"]["ports"]
    assert sky_spot["resources"]["any_of"][0]["use_spot"] is True
    print(
        f"\n[Phase 10b Deploy Pack] OCI Dockerfiles + Docker Compose v2 + Kubernetes GPU + SkyPilot verified across all {len(services)} specialists!"
    )
