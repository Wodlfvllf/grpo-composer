# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.11.0",
#     "pyyaml>=6.0",
#     "omegaconf>=2.3.0",
#     "hydra-core>=1.3.0",
#     "datasets>=2.14.0",
#     "pandas>=2.0.0",
#     "matplotlib>=3.7.0",
#     "huggingface_hub>=0.23.0",
# ]
# ///

import marimo

__generated_with = "0.11.0"
app = marimo.App(width="full", app_title="GRPO Composer — Molab Experiment Studio")


@app.cell
def _():
    import copy
    import json
    import os
    import platform
    import shlex
    import shutil
    import subprocess
    import sys
    import tarfile
    import time
    from importlib.metadata import PackageNotFoundError, version
    from pathlib import Path

    import marimo as mo
    import yaml

    def pkg_ver(name: str) -> str:
        try:
            return version(name)
        except PackageNotFoundError:
            return "not-installed"

    def detect_hardware() -> dict:
        info = {
            "python": platform.python_version(),
            "platform": f"{platform.system()} {platform.machine()}",
            "cpu_count": os.cpu_count() or 1,
            "cuda_available": False,
            "gpu_count": 0,
            "gpu_names": [],
            "gpu_vram_gb": [],
            "compute_caps": [],
        }
        try:
            import torch as _torch

            info["torch"] = _torch.__version__
            info["cuda_available"] = bool(_torch.cuda.is_available())
            if info["cuda_available"]:
                info["gpu_count"] = int(_torch.cuda.device_count())
                for _idx in range(info["gpu_count"]):
                    _props = _torch.cuda.get_device_properties(_idx)
                    info["gpu_names"].append(_props.name)
                    info["gpu_vram_gb"].append(round(_props.total_memory / (1024**3), 1))
                    info["compute_caps"].append(f"sm_{_props.major}{_props.minor}")
        except Exception:
            info["torch"] = pkg_ver("torch")
        return info

    hw_info = detect_hardware()
    _gpu_badge = (
        f"✅ **{hw_info['gpu_count']}× {hw_info['gpu_names'][0]}** ({hw_info['gpu_vram_gb'][0]} GB VRAM, `{hw_info['compute_caps'][0]}`)"
        if hw_info["cuda_available"] and hw_info["gpu_names"]
        else "⚠️ **No CUDA GPU attached** — click the **Notebook Specs** button in the molab header to toggle on an NVIDIA GPU before training!"
    )

    _banner = mo.md(
        f"""
        # 🧪 GRPO Composer — Molab Experiment Studio
        **26 Curated Mix-and-Match Variants + 14 Verified Paper Baselines + Live Custom Switchboard**

        | Runtime Environment | Detected Status |
        | :--- | :--- |
        | **Compute / GPU** | {_gpu_badge} |
        | **Python / Host** | `{hw_info['python']}` on `{hw_info['platform']}` ({hw_info['cpu_count']} CPUs) |
        | **Core RL Stack** | `torch={hw_info.get('torch')}` &bull; `verl={pkg_ver('verl')}` &bull; `vllm={pkg_ver('vllm')}` &bull; `ray={pkg_ver('ray')}` &bull; `transformers={pkg_ver('transformers')}` |
        """
    )
    _banner
    return (
        Path,
        copy,
        detect_hardware,
        hw_info,
        json,
        mo,
        os,
        pkg_ver,
        shlex,
        shutil,
        subprocess,
        sys,
        tarfile,
        time,
        yaml,
    )


@app.cell(hide_code=True)
def _(Path, hw_info, mo, os):
    # Auto-detect repo root if running inside a cloned checkout, else default to ./grpo-composer
    _candidates = [
        Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd(),
        Path.cwd(),
        Path.cwd() / "grpo-composer",
        Path.cwd() / "grpo_composer",
    ]
    _default_repo = str(Path.cwd() / "grpo-composer")
    for _cand in _candidates:
        if (_cand / "grpo_composer").is_dir() and (_cand / "scripts" / "train_grpo.py").exists():
            _default_repo = str(_cand.resolve())
            break

    repo_dir_input = mo.ui.text(
        value=_default_repo,
        label="Local Repository Path",
        full_width=True,
    )
    git_url_input = mo.ui.text(
        value="https://github.com/Wodlfvllf/grpo-composer.git",
        label="Git Clone URL (used only if Local Path does not exist yet)",
        full_width=True,
    )
    git_branch_input = mo.ui.text(
        value="main",
        label="Git Branch",
    )
    # Blackwell GPUs (sm_100 / sm_120: B200, RTX PRO 6000 Blackwell, RTX 5090) require CUDA 12.8 (torch>=2.8 / vllm==0.11.0).
    _is_blackwell = any(
        (cap.startswith("sm_") and cap[3:].isdigit() and int(cap[3:]) >= 100)
        for cap in hw_info.get("compute_caps", [])
    ) or any("blackwell" in g.lower() or "b200" in g.lower() for g in hw_info.get("gpu_names", []))
    _blackwell_label = "Modal + Blackwell GPU (Python 3.11 via uv — verl==0.6.1 + vllm==0.11.0 / CUDA 12.8)"
    _ampere_label = "Exact Modal Replica for A100/H100/L4 (Python 3.11 via uv — verl==0.6.1 + vllm==0.8.5)"
    install_profile = mo.ui.dropdown(
        options={
            _blackwell_label: "modal_py311_b200",
            _ampere_label: "modal_py311",
            "Skip install (use existing /tmp/grpo-py311 or current kernel)": "skip",
        },
        value=_blackwell_label if _is_blackwell else _ampere_label,
        label="Dependency Install Mode (auto-selects CUDA 12.8 stack on Blackwell GPUs)",
        full_width=True,
    )
    wandb_key_input = mo.ui.text(
        value=os.environ.get("WANDB_API_KEY", ""),
        kind="password",
        label="WANDB_API_KEY (optional — CSV fallback is always saved)",
        full_width=True,
    )
    hf_token_input = mo.ui.text(
        value=os.environ.get("HF_TOKEN", ""),
        kind="password",
        label="HF_TOKEN (optional — for gated models or Hub checkpoint upload)",
        full_width=True,
    )
    setup_btn = mo.ui.run_button(label="⚙️ Run Workspace & Dependency Setup", kind="info")

    _setup_panel = mo.accordion(
        {
            "🛠️ Step 1: Molab Workspace, Secrets & Dependency Setup (click to expand)": mo.vstack(
                [
                    mo.hstack([repo_dir_input, git_url_input, git_branch_input], widths=[2, 2, 1]),
                    install_profile,
                    mo.hstack([wandb_key_input, hf_token_input]),
                    setup_btn,
                ]
            )
        }
    )
    _setup_panel
    return (
        git_branch_input,
        git_url_input,
        hf_token_input,
        install_profile,
        repo_dir_input,
        setup_btn,
        wandb_key_input,
    )


@app.cell(hide_code=True)
def _(
    Path,
    git_branch_input,
    git_url_input,
    hf_token_input,
    install_profile,
    mo,
    os,
    pkg_ver,
    repo_dir_input,
    setup_btn,
    shlex,
    shutil,
    subprocess,
    sys,
    time,
    wandb_key_input,
):
    if wandb_key_input.value.strip():
        os.environ["WANDB_API_KEY"] = wandb_key_input.value.strip()
    if hf_token_input.value.strip():
        os.environ["HF_TOKEN"] = hf_token_input.value.strip()
        os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_token_input.value.strip()

    # Redirect caches to writable /tmp directories when container $HOME/.cache is read-only (as on Molab)
    _home_cache = Path.home() / ".cache"
    if not os.access(Path.home(), os.W_OK) or (_home_cache.exists() and not os.access(_home_cache, os.W_OK)):
        for _k, _v in {
            "PIP_CACHE_DIR": "/tmp/pip-cache",
            "UV_CACHE_DIR": "/tmp/uv-cache",
            "UV_PYTHON_INSTALL_DIR": "/tmp/uv-python",
            "HF_HOME": "/tmp/hf-cache",
            "XDG_CACHE_HOME": "/tmp/xdg-cache",
            "XDG_CONFIG_HOME": "/tmp/xdg-config",
            "WANDB_DIR": "/tmp/wandb",
            "WANDB_CACHE_DIR": "/tmp/wandb-cache",
            "WANDB_CONFIG_DIR": "/tmp/wandb-config",
            "TORCHINDUCTOR_CACHE_DIR": "/tmp/torchinductor-cache",
            "TRITON_CACHE_DIR": "/tmp/triton-cache",
        }.items():
            os.environ[_k] = _v
            Path(os.environ[_k]).mkdir(parents=True, exist_ok=True)

    resolved_repo_root = Path(repo_dir_input.value).expanduser().resolve()
    _py311_venv = Path("/tmp/grpo-py311")
    _py311_bin = _py311_venv / "bin" / "python"
    _step_results: list[dict] = []
    _live_lines: list[str] = []

    def _active_train_python() -> str:
        return str(_py311_bin) if _py311_bin.exists() else sys.executable

    def _probe_stack_badge(py_exe: str) -> str:
        try:
            _p = subprocess.run(
                [
                    py_exe,
                    "-c",
                    (
                        "import sys, importlib.metadata as m; "
                        "v = lambda p: m.version(p) if p in {d.metadata['Name'].lower() for d in m.distributions()} else 'n/a'; "
                        "print(f'py={sys.version.split()[0]} | verl={v(\"verl\")} | vllm={v(\"vllm\")} | torch={v(\"torch\")}')"
                    ),
                ],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            return _p.stdout.strip() or f"py={py_exe}"
        except Exception:
            return f"verl={pkg_ver('verl')} | vllm={pkg_ver('vllm')}"

    def _render_live_console(active_label: str | None = None):
        _repo_ready = (resolved_repo_root / "scripts" / "train_grpo.py").exists()
        _cur_py = _active_train_python()
        _header = mo.md(
            f"📂 **Active Repo Root:** `{resolved_repo_root}` "
            f"({'✅ found' if _repo_ready else '⚠️ not found yet'}) "
            f"&bull; **Training Python:** `{_cur_py}` (`{_probe_stack_badge(_cur_py)}`)"
        )
        _step_rows = []
        for _s in _step_results:
            _icon = "✅" if _s["rc"] == 0 else ("⏳" if _s["rc"] is None else f"❌ (exit {_s['rc']})")
            _step_rows.append(f"- {_icon} **{_s['title']}** (`{_s['elapsed']:.1f}s`) — `{_s['cmd_str']}`")
        _steps_block = mo.md("\n".join(_step_rows)) if _step_rows else mo.md("")
        _tail = "".join(_live_lines[-120:])
        _log_box = (
            mo.md(f"**Live Command Output ({len(_live_lines)} lines):**\n```text\n{_tail}\n```")
            if _live_lines
            else mo.md("")
        )
        _items = [_header]
        if active_label:
            _items.append(mo.callout(mo.md(f"🔄 **Running:** `{active_label}`"), kind="info"))
        if _step_rows:
            _items.append(_steps_block)
        if _live_lines:
            _items.append(_log_box)
        return mo.vstack(_items)

    def _run_cmd_streaming(title: str, cmd: list[str]) -> int:
        _cmd_str = " ".join(shlex.quote(c) for c in cmd)
        _t0 = time.time()
        _entry = {"title": title, "cmd_str": _cmd_str, "rc": None, "elapsed": 0.0, "output": []}
        _step_results.append(_entry)
        _banner_line = f"\n==================== {title} ====================\n$ {_cmd_str}\n"
        _live_lines.append(_banner_line)
        _entry["output"].append(_banner_line)
        print(_banner_line, end="", flush=True)
        mo.output.replace(_render_live_console(f"{title}: $ {_cmd_str}"))

        _proc = subprocess.Popen(
            cmd,
            env=os.environ.copy(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert _proc.stdout is not None
        _last_ui = time.time()
        for _line in _proc.stdout:
            _live_lines.append(_line)
            _entry["output"].append(_line)
            _entry["elapsed"] = time.time() - _t0
            print(_line, end="", flush=True)
            if time.time() - _last_ui >= 0.25:
                mo.output.replace(_render_live_console(f"{title} ({_entry['elapsed']:.1f}s)"))
                _last_ui = time.time()

        _rc = _proc.wait()
        _entry["rc"] = _rc
        _entry["elapsed"] = time.time() - _t0
        _done_line = f"[exit code: {_rc} | elapsed: {_entry['elapsed']:.1f}s]\n"
        _live_lines.append(_done_line)
        _entry["output"].append(_done_line)
        print(_done_line, end="", flush=True)
        mo.output.replace(_render_live_console(None))
        return _rc

    if setup_btn.value:
        if not (resolved_repo_root / "grpo_composer").is_dir():
            resolved_repo_root.parent.mkdir(parents=True, exist_ok=True)
            _clone_cmd = [
                "git",
                "clone",
                "--progress",
                "--branch",
                git_branch_input.value.strip() or "main",
                git_url_input.value.strip(),
                str(resolved_repo_root),
            ]
            _run_cmd_streaming("Git Clone Repository", _clone_cmd)
        elif (resolved_repo_root / ".git").is_dir():
            _run_cmd_streaming("Git Pull Latest Changes", ["git", "-C", str(resolved_repo_root), "pull", "--ff-only"])

        _mode = install_profile.value
        if _mode in ("modal_py311", "modal_py311_b200"):
            # Replicate scripts/modal_app.py: Python 3.11 + pyproject.toml + CANONICAL_PIP_PACKAGES via uv!
            _uv_bin = shutil.which("uv")
            if not _uv_bin:
                for _cand_uv in ("/usr/local/bin/uv", "/root/.local/bin/uv", "/home/marimo/.local/bin/uv"):
                    if Path(_cand_uv).exists():
                        _uv_bin = _cand_uv
                        break
            if not _uv_bin:
                _run_cmd_streaming("Bootstrap uv Package Manager", [sys.executable, "-m", "pip", "install", "--no-cache-dir", "uv"])
                _uv_cmd_prefix = [sys.executable, "-m", "uv"]
            else:
                _uv_cmd_prefix = [_uv_bin]

            _vllm_pin = "vllm==0.8.5" if _mode == "modal_py311" else "vllm==0.11.0"
            _pip_cmds: list[tuple[str, list[str]]] = []
            _has_verl = (
                _py311_bin.exists()
                and subprocess.run(
                    [str(_py311_bin), "-c", "import importlib.metadata as m; assert m.version('verl') == '0.6.1'"],
                    capture_output=True,
                    check=False,
                ).returncode
                == 0
            )
            if not _has_verl:
                _pip_cmds.append(
                    (
                        "Create Clean Python 3.11 Virtualenv (/tmp/grpo-py311)",
                        [*_uv_cmd_prefix, "venv", "--python", "3.11", "--clear", "--seed", str(_py311_venv)],
                    )
                )
            _pip_cmds.extend(
                [
                    (
                        f"Install grpo-composer + Modal RL Stack (verl==0.6.1, {_vllm_pin}, NumPy-1.x ABI-pinned deps)",
                        [
                            *_uv_cmd_prefix,
                            "pip",
                            "install",
                            "--python",
                            str(_py311_bin),
                            "--index-strategy",
                            "unsafe-best-match",
                            "--exclude-newer",
                            "2025-12-01T00:00:00Z",
                            "-e",
                            str(resolved_repo_root),
                            "verl==0.6.1",
                            "ray[default]>=2.41.0,<2.53.0",
                            _vllm_pin,
                            "transformers>=4.55.2,<5.0.0" if _mode == "modal_py311_b200" else "transformers>=4.51.0,<5.0.0",
                            "tensordict>=0.8.0,<=0.10.0,!=0.9.0",
                            "pyarrow>=19.0.0,<21.0.0",
                            "pandas<2.3.0",
                            "scipy<1.16.0",
                            "datasets>=3.6.0,<4.0.0",
                            "fsspec>=2024.6.1,<=2025.9.0",
                            "huggingface-hub>=0.34.0,<1.0.0",
                            "torchdata",
                            "math-verify",
                            "latex2sympy2_extended",
                            "wandb>=0.16.0",
                        ],
                    ),
                    (
                        "Verify Python 3.11 Stack, Datasets/PyArrow ABI & GPU CUDA Kernel",
                        [
                            str(_py311_bin),
                            "-c",
                            (
                                "import sys, torch, numpy, pyarrow, pandas, datasets, ray, vllm, verl, grpo_composer; "
                                "print('Python:', sys.version.split()[0]); "
                                "print('PyTorch:', torch.__version__, '| CUDA:', torch.version.cuda, '| Archs:', torch.cuda.get_arch_list()); "
                                "print('NumPy:', numpy.__version__, '| PyArrow:', pyarrow.__version__, '| Pandas:', pandas.__version__, '| Datasets:', datasets.__version__); "
                                "print('veRL:', verl.__version__, '| vLLM:', vllm.__version__, '| Ray:', ray.__version__); "
                                "mm = (torch.ones((16, 16), device='cuda') @ torch.ones((16, 16), device='cuda')).sum().item() if torch.cuda.is_available() else None; "
                                "print('GPU kernel smoke test (16x16 matmul sum=4096.0):', mm, 'on', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
                            ),
                        ],
                    ),
                ]
            )
        else:
            _pip_cmds = []

        for _step_title, _cmd in _pip_cmds:
            _rc = _run_cmd_streaming(_step_title, _cmd)
            if _rc != 0:
                break

    if str(resolved_repo_root) not in sys.path and resolved_repo_root.exists():
        sys.path.insert(0, str(resolved_repo_root))

    train_python_exe = _active_train_python()
    _final_blocks = [_render_live_console(None)]
    if _step_results:
        _accordions = {
            f"{'✅' if _s['rc'] == 0 else '❌'} {_s['title']} (exit {_s['rc']}, {_s['elapsed']:.1f}s) — Full Uncut Log": mo.md(
                f"```text\n{''.join(_s['output'])}\n```"
            )
            for _s in _step_results
        }
        _final_blocks.append(mo.accordion(_accordions))

    _out_view = mo.vstack(_final_blocks)
    _out_view
    return resolved_repo_root, train_python_exe


@app.cell
def _(Path, resolved_repo_root, yaml):
    def _dapo_filter_block(enabled: bool = True, max_batches: int = 16) -> dict:
        if not enabled:
            return {}
        return {
            "filter_groups": {
                "enable": True,
                "metric": "seq_reward",
                "max_num_gen_batches": max_batches,
            }
        }

    # Complete self-contained catalog of all 26 orthogonal mix-and-match variants!
    HYBRID_VARIANTS: dict[str, dict] = {
        # ── Family A: Stable Reasoning Backbones ──────────────────────────────
        "h01_kalman_dapo": {
            "title": "#01 Kalman-DAPO",
            "family": "A. Stable Backbones",
            "tournament": True,
            "hypothesis": "Replaces noisy small-G sample mean/std in DAPO with KRPO's intra-prompt sequential Kalman baseline & posterior uncertainty sqrt(P_{i|i}).",
            "config": {
                "algorithm": {"adv_estimator": "kalman_grpo", "kalman_Q": 1e-5, "kalman_R": 1e-2, **_dapo_filter_block(True)},
                "actor_rollout_ref": {"actor": {"policy_loss": {"loss_mode": "composer"}}, "rollout": {"n": 8}},
                "composer": {"clip_mode": "asymmetric", "clip_ratio": 0.2, "clip_ratio_low": 0.2, "clip_ratio_high": 0.28, "agg_mode": "global_token", "regularizer": "none", "reg_coef": 0.0},
                "trainer": {"balance_batch": False},
            },
        },
        "h02_ms_dapo": {
            "title": "#02 MS-DAPO (Multi-Scale DAPO)",
            "family": "A. Stable Backbones",
            "tournament": False,
            "hypothesis": "Combines pairwise + multi-scale subgroup contrast (MS-GRPO) with DAPO Clip-Higher & dynamic sampling for sharper credit when 1 or G-1 rollouts pass.",
            "config": {
                "algorithm": {"adv_estimator": "multi_scale_grpo", "ms_tau_min": 2, "ms_num_scales": 4, "ms_samples_per_scale": 8, **_dapo_filter_block(True)},
                "actor_rollout_ref": {"actor": {"policy_loss": {"loss_mode": "composer"}}, "rollout": {"n": 8}},
                "composer": {"clip_mode": "asymmetric", "clip_ratio": 0.2, "clip_ratio_low": 0.2, "clip_ratio_high": 0.28, "agg_mode": "global_token", "regularizer": "none", "reg_coef": 0.0},
                "trainer": {"balance_batch": False},
            },
        },
        "h03_unbiased_clip_higher": {
            "title": "#03 Unbiased-ClipHigher (Dr.DAPO)",
            "family": "A. Stable Backbones",
            "tournament": False,
            "hypothesis": "Removes both 1/|o_i| length bias and 1/std difficulty bias (Dr.GRPO) while adding DAPO's Clip-Higher and zero-variance group skipping.",
            "config": {
                "algorithm": {"adv_estimator": "unbiased_grpo", "norm_adv_by_std_in_grpo": False, **_dapo_filter_block(True)},
                "actor_rollout_ref": {"actor": {"policy_loss": {"loss_mode": "composer"}}, "rollout": {"n": 8}},
                "composer": {"clip_mode": "asymmetric", "clip_ratio": 0.2, "clip_ratio_low": 0.2, "clip_ratio_high": 0.28, "agg_mode": "token_sum", "regularizer": "none", "reg_coef": 0.0},
                "trainer": {"balance_batch": False},
            },
        },
        "h04_sharpness_dapo": {
            "title": "#04 Sharpness-DAPO (TR-DAPO)",
            "family": "A. Stable Backbones",
            "tournament": True,
            "hypothesis": "Adds TR-GRPO stop-gradient token-probability trust-region shaping w_{i,t} + weighted Schulman KL onto DAPO to prevent late-run sharpness/entropy collapse.",
            "config": {
                "algorithm": {"adv_estimator": "grpo", **_dapo_filter_block(True)},
                "actor_rollout_ref": {"actor": {"policy_loss": {"loss_mode": "composer"}}, "rollout": {"n": 8}},
                "composer": {"clip_mode": "weighted_trust", "clip_ratio": 0.2, "clip_ratio_low": 0.2, "clip_ratio_high": 0.28, "agg_mode": "global_token", "regularizer": "weighted_kl", "reg_coef": 0.001, "tr_alpha": 2.0, "tr_tau": 9.0, "tr_mu": 0.25, "tr_l": 1.0, "tr_u": 1.4},
                "trainer": {"balance_batch": False},
            },
        },
        "h05_kalman_tr_grpo": {
            "title": "#05 Kalman-TR-GRPO",
            "family": "A. Stable Backbones",
            "tournament": False,
            "hypothesis": "Stacks orthogonal stabilizers on 3 distinct axes: Kalman baseline (advantage) + confidence-regulated trust region (clip) + weighted Schulman KL (regularizer).",
            "config": {
                "algorithm": {"adv_estimator": "kalman_grpo", "kalman_Q": 1e-5, "kalman_R": 1e-2, **_dapo_filter_block(True)},
                "actor_rollout_ref": {"actor": {"policy_loss": {"loss_mode": "composer"}}, "rollout": {"n": 8}},
                "composer": {"clip_mode": "weighted_trust", "clip_ratio": 0.2, "clip_ratio_low": 0.2, "clip_ratio_high": 0.24, "agg_mode": "global_token", "regularizer": "weighted_kl", "reg_coef": 0.001, "tr_alpha": 2.0, "tr_tau": 9.0, "tr_mu": 0.25, "tr_l": 1.0, "tr_u": 1.4},
                "trainer": {"balance_batch": False},
            },
        },
        # ── Family B: Anti-Collapse & Pass@k Diversity Engines ────────────────
        "h06_dra_dapo_hidden": {
            "title": "#06 DRA-DAPO (Actor-Hidden SMI)",
            "family": "B. Anti-Collapse & Pass@k",
            "tournament": True,
            "hypothesis": "Zero-overhead semantic diversity inside DAPO: reuses actor hidden states to down-weight duplicate correct reasoning paths via 1/(1 + SMI) while keeping wrong=0.",
            "config": {
                "algorithm": {"adv_estimator": "grpo", **_dapo_filter_block(True)},
                "actor_rollout_ref": {"actor": {"policy_loss": {"loss_mode": "composer"}}, "rollout": {"n": 8}},
                "composer": {"clip_mode": "asymmetric", "clip_ratio": 0.2, "clip_ratio_low": 0.2, "clip_ratio_high": 0.28, "agg_mode": "global_token", "regularizer": "none", "reg_coef": 0.0, "reward_pipeline": ["diversity_adjusted"], "diversity_reward_source": "correctness", "diversity_embedding_source": "actor_hidden", "diversity_epsilon": 1e-6},
                "trainer": {"balance_batch": False},
            },
        },
        "h07_unlikely_dapo": {
            "title": "#07 Unlikely-DAPO",
            "family": "B. Anti-Collapse & Pass@k",
            "tournament": False,
            "hypothesis": "Pairs probability-rank unlikeliness reward perturbation (boosting rare correct solutions) with DAPO's Clip-Higher [0.8, 1.28] + light Schulman KL.",
            "config": {
                "algorithm": {"adv_estimator": "grpo", **_dapo_filter_block(True)},
                "actor_rollout_ref": {"actor": {"policy_loss": {"loss_mode": "composer"}}, "rollout": {"n": 8}},
                "composer": {"clip_mode": "asymmetric", "clip_ratio": 0.2, "clip_ratio_low": 0.2, "clip_ratio_high": 0.28, "agg_mode": "global_token", "regularizer": "kl", "kl_type": "low_var_kl", "reg_coef": 0.02, "unlikeliness_beta": 0.25, "composer_reward_pipeline": ["unlikeliness"]},
                "trainer": {"balance_batch": False},
            },
        },
        "h08_xrpo_dapo": {
            "title": "#08 XRPO-DAPO (Novelty-Sharpened DAPO)",
            "family": "B. Anti-Collapse & Pass@k",
            "tournament": False,
            "hypothesis": "Sharpens advantages of low-likelihood full-reward rollouts via continuous sequence novelty eta_i = exp(s_i - s_bar) inside a KL-free DAPO loop.",
            "config": {
                "algorithm": {"adv_estimator": "novelty_sharp_grpo", **_dapo_filter_block(True)},
                "actor_rollout_ref": {"actor": {"policy_loss": {"loss_mode": "composer"}}, "rollout": {"n": 8}},
                "composer": {"clip_mode": "asymmetric", "clip_ratio": 0.2, "clip_ratio_low": 0.2, "clip_ratio_high": 0.28, "agg_mode": "global_token", "regularizer": "none", "reg_coef": 0.0, "novelty_lambda": 2.5, "novelty_kappa": 0.5, "novelty_full_reward_threshold": 1.0},
                "trainer": {"balance_batch": False},
            },
        },
        "h09_dual_diversity_grpo": {
            "title": "#09 Dual-Diversity GRPO (Unlikeliness + SMI)",
            "family": "B. Anti-Collapse & Pass@k",
            "tournament": False,
            "hypothesis": "Chains probability-rank penalty + semantic hidden-state SMI penalty into unbiased_grpo, penalizing both high-prob modes and semantic paraphrases.",
            "config": {
                "algorithm": {"adv_estimator": "unbiased_grpo", "norm_adv_by_std_in_grpo": False, **_dapo_filter_block(True)},
                "actor_rollout_ref": {"actor": {"policy_loss": {"loss_mode": "composer"}}, "rollout": {"n": 8}},
                "composer": {"clip_mode": "asymmetric", "clip_ratio": 0.2, "clip_ratio_low": 0.2, "clip_ratio_high": 0.28, "agg_mode": "global_token", "regularizer": "kl", "kl_type": "low_var_kl", "reg_coef": 0.01, "unlikeliness_beta": 0.25, "composer_reward_pipeline": ["unlikeliness", "diversity_adjusted"], "diversity_embedding_source": "actor_hidden"},
                "trainer": {"balance_batch": False},
            },
        },
        "h10_info_dapo": {
            "title": "#10 Info-DAPO (Latent-Seed MI + DAPO)",
            "family": "B. Anti-Collapse & Pass@k",
            "tournament": True,
            "hypothesis": "Combines Info-GRPO's 2G latent-seeded rollouts & full-vocab categorical MI regularizer (alpha*H_ori - H_aug) with DAPO dynamic filtering & Clip-Higher.",
            "config": {
                "algorithm": {"adv_estimator": "grpo", **_dapo_filter_block(True)},
                "actor_rollout_ref": {"actor": {"use_dynamic_bsz": False, "shuffle": False, "ppo_micro_batch_size_per_gpu": 8, "policy_loss": {"loss_mode": "composer"}}, "rollout": {"n": 8}},
                "composer": {"clip_mode": "asymmetric", "clip_ratio": 0.2, "clip_ratio_low": 0.2, "clip_ratio_high": 0.28, "agg_mode": "global_token", "regularizer": "mutual_info", "info_alpha": 0.5, "info_detach_ori_entropy": False, "info_num_latents": 10, "info_seed_template": "\nChoosing random seed {z}...", "reg_coef": 0.005, "composer_flow": "info_grpo"},
                "trainer": {"balance_batch": False},
            },
        },
        "h11_info_dr_grpo": {
            "title": "#11 Info-Dr.GRPO",
            "family": "B. Anti-Collapse & Pass@k",
            "tournament": False,
            "hypothesis": "Unbiased Dr.GRPO token-sum Monte Carlo gradient regularized by structured latent-seed mutual information instead of KL or raw entropy.",
            "config": {
                "algorithm": {"adv_estimator": "unbiased_grpo", "norm_adv_by_std_in_grpo": False},
                "actor_rollout_ref": {"actor": {"use_dynamic_bsz": False, "shuffle": False, "ppo_micro_batch_size_per_gpu": 8, "policy_loss": {"loss_mode": "composer"}}, "rollout": {"n": 8}},
                "composer": {"clip_mode": "symmetric", "clip_ratio": 0.2, "agg_mode": "token_sum", "regularizer": "mutual_info", "info_alpha": 0.5, "info_detach_ori_entropy": False, "info_num_latents": 10, "info_seed_template": "\nChoosing random seed {z}...", "reg_coef": 0.005, "composer_flow": "info_grpo"},
                "trainer": {"balance_batch": False},
            },
        },
        # ── Family C: Intra-Group Contrastive Preference Hybrids (AMIR) ───────
        "h12_amir_unlikeliness": {
            "title": "#12 AMIR + Unlikeliness (Rare-Preferred DPO)",
            "family": "C. Contrastive Preference (AMIR)",
            "tournament": True,
            "hypothesis": "Unlikeliness breaks binary {0,1} ties among correct rollouts so AMIR constructs intra-correct DPO preference pairs (rare correct > common correct > wrong).",
            "config": {
                "algorithm": {"adv_estimator": "grpo", **_dapo_filter_block(True)},
                "actor_rollout_ref": {"actor": {"use_dynamic_bsz": False, "shuffle": False, "ppo_micro_batch_size_per_gpu": 8, "policy_loss": {"loss_mode": "composer"}}, "rollout": {"n": 8}},
                "composer": {"clip_mode": "asymmetric", "clip_ratio": 0.2, "clip_ratio_low": 0.2, "clip_ratio_high": 0.28, "agg_mode": "global_token", "regularizer": "preference", "reg_coef": 0.05, "beta_dpo": 0.1, "delta_reward": 0.01, "unlikeliness_beta": 0.25, "composer_reward_pipeline": ["unlikeliness"]},
                "trainer": {"balance_batch": False},
            },
        },
        "h13_amir_dra": {
            "title": "#13 AMIR + DRA (Diverse-Preferred DPO)",
            "family": "C. Contrastive Preference (AMIR)",
            "tournament": False,
            "hypothesis": "DRA hidden-state SMI breaks ties among correct rollouts so AMIR forms DPO pairs pushing mass from redundant proofs onto semantically unique proofs.",
            "config": {
                "algorithm": {"adv_estimator": "grpo", **_dapo_filter_block(True)},
                "actor_rollout_ref": {"actor": {"use_dynamic_bsz": False, "shuffle": False, "ppo_micro_batch_size_per_gpu": 8, "policy_loss": {"loss_mode": "composer"}}, "rollout": {"n": 8}},
                "composer": {"clip_mode": "symmetric", "clip_ratio": 0.2, "agg_mode": "token_mean", "regularizer": "preference", "reg_coef": 0.05, "beta_dpo": 0.1, "delta_reward": 0.01, "reward_pipeline": ["diversity_adjusted"], "diversity_reward_source": "correctness", "diversity_embedding_source": "actor_hidden"},
                "trainer": {"balance_batch": False},
            },
        },
        "h14_amir_grpo_lead": {
            "title": "#14 AMIR + GRPO-LEAD (Concise-Preferred DPO)",
            "family": "C. Contrastive Preference (AMIR)",
            "tournament": False,
            "hypothesis": "GRPO-LEAD scores short correct > long correct > wrong (-1), inducing DPO preference pairs in AMIR that directly prefer concise valid proofs over verbose ones.",
            "config": {
                "algorithm": {"adv_estimator": "difficulty_aware_grpo", **_dapo_filter_block(True)},
                "actor_rollout_ref": {"actor": {"use_dynamic_bsz": False, "shuffle": False, "ppo_micro_batch_size_per_gpu": 8, "policy_loss": {"loss_mode": "composer"}}, "rollout": {"n": 8}},
                "composer": {"clip_mode": "symmetric", "clip_ratio": 0.2, "agg_mode": "token_mean", "regularizer": "preference", "reg_coef": 0.05, "beta_dpo": 0.1, "delta_reward": 0.02, "difficulty_A": 0.4, "difficulty_B": 1.5, "difficulty_k": 10.0, "difficulty_rho_0": 0.75, "composer_reward_pipeline": ["length_dependent"]},
                "trainer": {"balance_batch": False},
            },
        },
        "h15_calibrated_amir_dapo": {
            "title": "#15 Calibrated AMIR-DAPO (Brier XML)",
            "family": "C. Contrastive Preference (AMIR)",
            "tournament": False,
            "forced_preset": "amir_gsm8k",
            "hypothesis": "Enables verbalized <confidence> Brier score calibration (1 - (a - c)^2) with AMIR intra-group DPO + DAPO Clip-Higher & global_token loss.",
            "config": {
                "data": {"preset": "amir_gsm8k"},
                "algorithm": {"adv_estimator": "grpo", **_dapo_filter_block(True)},
                "custom_reward_function": {"path": "grpo_composer/rewards/amir_xml.py", "name": "compute_score", "reward_kwargs": {"calibration": True, "correctness_weight": 1.0, "strict_format_weight": 1.0, "xml_weight": 1.0, "int_weight": 1.0, "brier_weight": 1.0}},
                "actor_rollout_ref": {"actor": {"use_dynamic_bsz": False, "shuffle": False, "ppo_micro_batch_size_per_gpu": 8, "policy_loss": {"loss_mode": "composer"}}, "rollout": {"n": 8}},
                "composer": {"clip_mode": "asymmetric", "clip_ratio": 0.2, "clip_ratio_low": 0.2, "clip_ratio_high": 0.28, "agg_mode": "global_token", "regularizer": "preference", "reg_coef": 0.1, "beta_dpo": 0.1, "delta_reward": 0.0},
                "trainer": {"balance_batch": False},
            },
        },
        # ── Family D: Length & Reasoning-Efficiency Controllers ───────────────
        "h16_lambda_dapo": {
            "title": "#16 λ-DAPO (Adaptive Length DAPO)",
            "family": "D. Length & Efficiency",
            "tournament": True,
            "hypothesis": "Replaces DAPO's fixed uniform token weight f=1 with λ-GRPO's SGD-learned length exponent f_λ(o_i), adapting length preference dynamically.",
            "config": {
                "algorithm": {"adv_estimator": "grpo", **_dapo_filter_block(True)},
                "actor_rollout_ref": {"actor": {"use_dynamic_bsz": False, "shuffle": False, "ppo_micro_batch_size_per_gpu": 8, "policy_loss": {"loss_mode": "composer"}}, "rollout": {"n": 8}},
                "composer": {"clip_mode": "asymmetric", "clip_ratio": 0.2, "clip_ratio_low": 0.2, "clip_ratio_high": 0.28, "agg_mode": "group_learnable", "regularizer": "none", "reg_coef": 0.0, "lambda_learnable": True, "lambda_init": 0.0, "lambda_r": 0.1111, "lambda_lr": 0.1},
                "trainer": {"balance_batch": False},
            },
        },
        "h17_lambda_dr_grpo": {
            "title": "#17 λ-Dr.GRPO (Unbiased Adv + Learned f_λ)",
            "family": "D. Length & Efficiency",
            "tournament": False,
            "hypothesis": "Eliminates question-difficulty std bias (unbiased_grpo) while learning the response-length preference exponent lambda online.",
            "config": {
                "algorithm": {"adv_estimator": "unbiased_grpo", "norm_adv_by_std_in_grpo": False, **_dapo_filter_block(True)},
                "actor_rollout_ref": {"actor": {"use_dynamic_bsz": False, "shuffle": False, "ppo_micro_batch_size_per_gpu": 8, "policy_loss": {"loss_mode": "composer"}}, "rollout": {"n": 8}},
                "composer": {"clip_mode": "asymmetric", "clip_ratio": 0.2, "clip_ratio_low": 0.2, "clip_ratio_high": 0.28, "agg_mode": "group_learnable", "regularizer": "none", "reg_coef": 0.0, "lambda_learnable": True, "lambda_init": 0.0, "lambda_r": 0.1111, "lambda_lr": 0.1},
                "trainer": {"balance_batch": False},
            },
        },
        "h18_lead_dapo": {
            "title": "#18 LEAD-DAPO",
            "family": "D. Length & Efficiency",
            "tournament": False,
            "hypothesis": "Upgrades GRPO-LEAD from token_mean (which double-penalizes length alongside exp(-alpha*z)) to global_token + Clip-Higher + dynamic filtering.",
            "config": {
                "algorithm": {"adv_estimator": "difficulty_aware_grpo", **_dapo_filter_block(True)},
                "actor_rollout_ref": {"actor": {"policy_loss": {"loss_mode": "composer"}}, "rollout": {"n": 8}},
                "composer": {"clip_mode": "asymmetric", "clip_ratio": 0.2, "clip_ratio_low": 0.2, "clip_ratio_high": 0.28, "agg_mode": "global_token", "regularizer": "none", "reg_coef": 0.0, "difficulty_A": 0.4, "difficulty_B": 1.5, "difficulty_k": 10.0, "difficulty_rho_0": 0.75, "composer_reward_pipeline": ["length_dependent"]},
                "trainer": {"balance_batch": False},
            },
        },
        "h19_gdpo_lambda": {
            "title": "#19 GDPO + λ-GRPO",
            "family": "D. Length & Efficiency",
            "tournament": False,
            "hypothesis": "Combines GDPO decoupled [correctness, conditioned_length] multi-reward normalization with λ-GRPO learnable response-length aggregation.",
            "config": {
                "algorithm": {"adv_estimator": "decoupled_grpo", "filter_groups": {"enable": True, "metric": "gdpo_rewards", "max_num_gen_batches": 16}},
                "custom_reward_function": {"path": "grpo_composer/rewards/gdpo_math.py", "name": "compute_score"},
                "actor_rollout_ref": {"actor": {"use_dynamic_bsz": False, "shuffle": False, "ppo_micro_batch_size_per_gpu": 8, "policy_loss": {"loss_mode": "composer"}}, "rollout": {"n": 8}},
                "composer": {"clip_mode": "asymmetric", "clip_ratio": 0.2, "clip_ratio_low": 0.2, "clip_ratio_high": 0.28, "agg_mode": "group_learnable", "regularizer": "kl", "kl_type": "mse", "reg_coef": 0.0005, "lambda_learnable": True, "lambda_init": 0.0, "lambda_r": 0.1111, "lambda_lr": 0.05, "composer_reward_pipeline": ["multi_reward"], "multi_reward_source": "gdpo_math", "multi_reward_weights": [1.0, 1.0], "multi_reward_use_batch_norm": True, "gdpo_length_limit": 2048, "condition_length_on_correctness": True},
                "trainer": {"balance_batch": False},
            },
        },
        "h20_heuristic_posterior_dr": {
            "title": "#20 Heuristic Posterior-Dr.GRPO",
            "family": "D. Length & Efficiency",
            "tournament": False,
            "forced_preset": "posterior_math",
            "hypothesis": "Outcome-gated heuristic reasoning structure reward R_f + R_o + R_o*R_t paired with unbiased_grpo + Clip-Higher (no external RM needed).",
            "config": {
                "data": {"preset": "posterior_math"},
                "algorithm": {"adv_estimator": "unbiased_grpo", "norm_adv_by_std_in_grpo": False, **_dapo_filter_block(True)},
                "custom_reward_function": {"path": "grpo_composer/rewards/posterior.py", "name": "compute_score", "reward_kwargs": {"format_mode": "think_answer_tags", "outcome_mode": "math", "thinking_mode": "heuristic"}},
                "actor_rollout_ref": {"actor": {"policy_loss": {"loss_mode": "composer"}}, "rollout": {"n": 8}},
                "composer": {"clip_mode": "asymmetric", "clip_ratio": 0.2, "clip_ratio_low": 0.2, "clip_ratio_high": 0.28, "agg_mode": "global_token", "regularizer": "none", "reg_coef": 0.0, "posterior_strict": True, "composer_reward_pipeline": ["posterior"]},
                "trainer": {"balance_batch": False},
            },
        },
        # ── Family E: Automatic Difficulty Curricula (DARO) ───────────────────
        "h21_filtered_daro_unbiased": {
            "title": "#21 Filtered DARO + Unbiased Adv",
            "family": "E. Difficulty Curricula",
            "tournament": True,
            "hypothesis": "Tests whether DARO's learned weights on signed bin losses balance difficulty groups under unbiased_grpo.",
            "config": {
                "algorithm": {"adv_estimator": "unbiased_grpo", "norm_adv_by_std_in_grpo": False, **_dapo_filter_block(True)},
                "actor_rollout_ref": {"actor": {"use_dynamic_bsz": False, "shuffle": False, "ppo_micro_batch_size_per_gpu": 8, "policy_loss": {"loss_mode": "composer"}}, "rollout": {"n": 8}},
                "composer": {"clip_mode": "asymmetric", "clip_ratio": 0.2, "clip_ratio_low": 0.2, "clip_ratio_high": 0.28, "agg_mode": "difficulty_weighted", "regularizer": "none", "reg_coef": 0.0, "difficulty_bins": 8, "difficulty_weight_c": 1.0, "difficulty_weight_lr": 1e-3},
                "trainer": {"balance_batch": False},
            },
        },
        "h22_daro_multi_scale": {
            "title": "#22 DARO + Multi-Scale Advantage",
            "family": "E. Difficulty Curricula",
            "tournament": False,
            "hypothesis": "Pairs intra-prompt multi-scale subgroup contrast (MS-GRPO) with inter-prompt adaptive difficulty-bin reweighting (DARO).",
            "config": {
                "algorithm": {"adv_estimator": "multi_scale_grpo", "ms_tau_min": 2, "ms_num_scales": 4, "ms_samples_per_scale": 8, **_dapo_filter_block(True)},
                "actor_rollout_ref": {"actor": {"use_dynamic_bsz": False, "shuffle": False, "ppo_micro_batch_size_per_gpu": 8, "policy_loss": {"loss_mode": "composer"}}, "rollout": {"n": 8}},
                "composer": {"clip_mode": "asymmetric", "clip_ratio": 0.2, "clip_ratio_low": 0.2, "clip_ratio_high": 0.28, "agg_mode": "difficulty_weighted", "regularizer": "none", "reg_coef": 0.0, "difficulty_bins": 8, "difficulty_weight_c": 1.0, "difficulty_weight_lr": 1e-3},
                "trainer": {"balance_batch": False},
            },
        },
        "h23_daro_sharpness_tr": {
            "title": "#23 DARO + Sharpness Trust Region",
            "family": "E. Difficulty Curricula",
            "tournament": False,
            "hypothesis": "Combines prompt-level pass-rate curriculum weighting (DARO) with token-level confidence trust-region shaping & weighted Schulman KL (TR-GRPO).",
            "config": {
                "algorithm": {"adv_estimator": "grpo", **_dapo_filter_block(True)},
                "actor_rollout_ref": {"actor": {"use_dynamic_bsz": False, "shuffle": False, "ppo_micro_batch_size_per_gpu": 8, "policy_loss": {"loss_mode": "composer"}}, "rollout": {"n": 8}},
                "composer": {"clip_mode": "weighted_trust", "clip_ratio": 0.2, "clip_ratio_low": 0.2, "clip_ratio_high": 0.28, "agg_mode": "difficulty_weighted", "regularizer": "weighted_kl", "reg_coef": 0.001, "tr_alpha": 2.0, "tr_tau": 9.0, "tr_mu": 0.25, "tr_l": 1.0, "tr_u": 1.4, "difficulty_bins": 8, "difficulty_weight_c": 1.0, "difficulty_weight_lr": 1e-3},
                "trainer": {"balance_batch": False},
            },
        },
        # ── Family F: Trajectory-Level Importance Hybrids (TIC-GRPO) ──────────
        "h24_tic_dapo": {
            "title": "#24 TIC-DAPO (Filtered Trajectory-IS)",
            "family": "F. Trajectory-Level IS (TIC)",
            "tournament": True,
            "hypothesis": "Pairs TIC-GRPO's stop-gradient up-only capped sequence ratio sg[min(rho_{0:T}, 1.28)] with DAPO dynamic zero-variance prompt filtering.",
            "config": {
                "algorithm": {"adv_estimator": "unbiased_grpo", "norm_adv_by_std_in_grpo": False, **_dapo_filter_block(True)},
                "actor_rollout_ref": {"actor": {"policy_loss": {"loss_mode": "composer"}}, "rollout": {"n": 8}},
                "composer": {"clip_mode": "trajectory", "clip_ratio": 0.2, "clip_ratio_high": 1.28, "agg_mode": "trajectory_level", "regularizer": "none", "reg_coef": 0.0},
                "trainer": {"balance_batch": False},
            },
        },
        "h25_tic_dra": {
            "title": "#25 TIC-DRA (Diverse Trajectory-IS)",
            "family": "F. Trajectory-Level IS (TIC)",
            "tournament": False,
            "hypothesis": "100% sequence-consistent RL: pairs sequence-level semantic SMI diversity reward (DRA) with sequence-level Radon-Nikodym importance weighting (TIC).",
            "config": {
                "algorithm": {"adv_estimator": "unbiased_grpo", "norm_adv_by_std_in_grpo": False, **_dapo_filter_block(True)},
                "actor_rollout_ref": {"actor": {"policy_loss": {"loss_mode": "composer"}}, "rollout": {"n": 8}},
                "composer": {"clip_mode": "trajectory", "clip_ratio": 0.2, "clip_ratio_high": 1.28, "agg_mode": "trajectory_level", "regularizer": "none", "reg_coef": 0.0, "reward_pipeline": ["diversity_adjusted"], "diversity_reward_source": "correctness", "diversity_embedding_source": "actor_hidden"},
                "trainer": {"balance_batch": False},
            },
        },
        "h26_tic_lead": {
            "title": "#26 TIC-LEAD (Difficulty-Aware Trajectory-IS)",
            "family": "F. Trajectory-Level IS (TIC)",
            "tournament": False,
            "hypothesis": "Pairs GRPO-LEAD's per-prompt brevity reward & logistic difficulty advantage with TIC-GRPO's sequence-level ratio + straight-through k3+ KL.",
            "config": {
                "algorithm": {"adv_estimator": "difficulty_aware_grpo", **_dapo_filter_block(True)},
                "actor_rollout_ref": {"actor": {"policy_loss": {"loss_mode": "composer"}}, "rollout": {"n": 8}},
                "composer": {"clip_mode": "trajectory", "clip_ratio": 0.2, "clip_ratio_high": 1.28, "agg_mode": "trajectory_level", "regularizer": "kl", "kl_type": "k3+", "reg_coef": 0.005, "difficulty_A": 0.4, "difficulty_B": 1.5, "difficulty_k": 10.0, "difficulty_rho_0": 0.75, "composer_reward_pipeline": ["length_dependent"]},
                "trainer": {"balance_batch": False},
            },
        },
    }

    # Discover runnable paper baselines on disk
    _stale_papers = {"gapo", "rank_grpo", "spo", "stratified_grpo"}
    PAPER_BASELINES: dict[str, dict] = {}
    _base_yaml = resolved_repo_root / "configs" / "base_grpo.yaml"
    if _base_yaml.exists():
        PAPER_BASELINES["paper_base_grpo"] = {
            "title": "Paper Baseline: Base GRPO (DeepSeekMath)",
            "family": "0. Published Baselines",
            "tournament": True,
            "hypothesis": "Canonical GRPO with symmetric clip (0.2), per-sequence token_mean aggregation, and Schulman k3 KL.",
            "yaml_path": str(_base_yaml),
            "config": yaml.safe_load(_base_yaml.read_text(encoding="utf-8")) or {},
        }
    _papers_dir = resolved_repo_root / "configs" / "papers"
    if _papers_dir.is_dir():
        for _p in sorted(_papers_dir.glob("*.yaml")):
            if _p.stem in _stale_papers:
                continue
            PAPER_BASELINES[f"paper_{_p.stem}"] = {
                "title": f"Paper Baseline: {_p.stem.upper()}",
                "family": "0. Published Baselines",
                "tournament": _p.stem == "dapo",
                "hypothesis": f"Published recipe from configs/papers/{_p.name}.",
                "yaml_path": str(_p),
                "config": yaml.safe_load(_p.read_text(encoding="utf-8")) or {},
            }

    ALL_RECIPES: dict[str, dict] = {**PAPER_BASELINES, **HYBRID_VARIANTS}
    return ALL_RECIPES, HYBRID_VARIANTS, PAPER_BASELINES


@app.cell
def _(ALL_RECIPES, hw_info, mo):
    _recipe_options = {f"[{v['family']}] {v['title']}": k for k, v in ALL_RECIPES.items()}
    _default_single_label = next(
        (lbl for lbl, key in _recipe_options.items() if key == "h01_kalman_dapo"),
        next(iter(_recipe_options.keys())),
    )
    _default_tournament_labels = [lbl for lbl, key in _recipe_options.items() if ALL_RECIPES[key].get("tournament")]

    run_mode = mo.ui.radio(
        options={
            "🎯 Single Variant Run": "single",
            "📚 Track I-A Queue: 12 Controlled Original Papers (Sequential, Auto-Skips Finished HF Runs)": "track1_papers",
            "🏆 Track II Queue: Custom / Top-10 Hybrids Tournament (Sequential)": "tournament",
            "🎛️ Custom Mix Switchboard (Design Your Own)": "custom",
        },
        value="🎯 Single Variant Run",
        label="Experiment Mode",
    )

    single_variant_picker = mo.ui.dropdown(
        options=_recipe_options,
        value=_default_single_label,
        label="Select Variant / Paper Recipe",
        full_width=True,
    )

    tournament_picker = mo.ui.multiselect(
        options=_recipe_options,
        value=_default_tournament_labels,
        label="Select Variants for Sequential Tournament (pre-loaded with Top 10 Benchmark)",
        full_width=True,
    )

    # Custom Mix Switchboard controls
    sw_adv = mo.ui.dropdown(
        options=["grpo", "unbiased_grpo", "kalman_grpo", "difficulty_aware_grpo", "multi_scale_grpo", "novelty_sharp_grpo"],
        value="kalman_grpo",
        label="1. Advantage Estimator",
    )
    sw_clip = mo.ui.dropdown(
        options=["symmetric", "asymmetric", "weighted_trust", "trajectory"],
        value="asymmetric",
        label="2. Clip Mode",
    )
    sw_agg = mo.ui.dropdown(
        options=["token_mean", "global_token", "token_sum", "group_learnable", "difficulty_weighted", "weighted_token"],
        value="global_token",
        label="3. Aggregation Mode",
    )
    sw_reg = mo.ui.dropdown(
        options=["none", "kl", "weighted_kl", "preference", "mutual_info"],
        value="none",
        label="4. Regularizer",
    )
    sw_rewards = mo.ui.multiselect(
        options=["unlikeliness", "diversity_adjusted", "length_dependent"],
        value=[],
        label="5. Reward Transforms (ordered)",
    )
    sw_filter = mo.ui.switch(value=True, label="6. DAPO Zero-Variance Group Filtering")

    # Shared Model / Dataset / Compute Hyperparameters (tuned for 1x 96GB Molab GPU by default)
    model_picker = mo.ui.dropdown(
        options=[
            "Qwen/Qwen2.5-0.5B-Instruct",
            "Qwen/Qwen2.5-1.5B",
            "Qwen/Qwen2.5-1.5B-Instruct",
            "Qwen/Qwen2.5-Math-1.5B",
            "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
            "Qwen/Qwen2.5-3B",
            "Qwen/Qwen2.5-3B-Instruct",
            "Qwen/Qwen2.5-7B-Instruct",
        ],
        value="Qwen/Qwen2.5-1.5B-Instruct",
        label="Base Model",
        full_width=True,
    )
    custom_model_input = mo.ui.text(
        value="",
        placeholder="Optional custom HF model ID (overrides dropdown if non-empty)",
        label="Custom Model Override",
        full_width=True,
    )
    dataset_picker = mo.ui.dropdown(
        options=[
            "gsm8k",
            "math",
            "dapo_math_17k",
            "gpqa",
            "aime",
            "amc",
            "amir_gsm8k",
            "amir_math",
            "amir_dapo_math_17k",
            "posterior_math",
            "mbpp",
            "humaneval",
            "livecodebench",
            "code_contests",
        ],
        value="gsm8k",
        label="Dataset Preset",
    )
    rollout_n_slider = mo.ui.dropdown(
        options={"4": 4, "8 (Recommended)": 8, "16": 16},
        value="8 (Recommended)",
        label="Group Size (rollout.n)",
    )
    train_bsz_input = mo.ui.number(value=64, start=8, step=8, label="Prompt Batch Size (train_batch_size)")
    mini_bsz_input = mo.ui.number(value=32, start=8, step=8, label="PPO Mini-Batch Size")
    micro_bsz_input = mo.ui.number(value=8, start=2, step=2, label="Micro-Batch Size / GPU")
    max_resp_len_input = mo.ui.number(value=1024, start=256, step=256, label="Max Response Length")
    epochs_input = mo.ui.number(value=1, start=1, step=1, label="Total Epochs")
    max_steps_input = mo.ui.number(
        value=0,
        start=0,
        step=10,
        label="Max Training Steps (0 = full epoch; set e.g. 50 for fast tournament)",
    )
    n_gpus_input = mo.ui.number(
        value=max(1, int(hw_info.get("gpu_count", 1) or 1)),
        start=1,
        step=1,
        label="GPUs per Node",
    )
    vllm_mem_slider = mo.ui.slider(
        start=0.30, stop=0.80, step=0.05, value=0.40, label="vLLM GPU Memory Utilization"
    )
    save_freq_input = mo.ui.number(value=20, start=-1, step=4, label="Checkpoint Save & HF Sync Freq (steps)")
    test_freq_input = mo.ui.number(value=12, start=-1, step=4, label="Validation Eval Freq (steps)")
    hf_sync_switch = mo.ui.switch(value=True, label="☁️ Auto-Sync & Auto-Resume on Hugging Face Hub")
    hf_private_switch = mo.ui.switch(value=False, label="🔒 Private HF Repo")
    hf_force_retrain_switch = mo.ui.switch(value=False, label="♻️ Force Fresh Start (Ignore Saved HF Checkpoint)")
    hf_custom_repo_input = mo.ui.text(
        value="",
        placeholder="Leave blank for auto: <hf-user>/grpo-<variant>-<model>-<dataset>",
        label="Custom HF Checkpoint Repo Override (optional)",
        full_width=True,
    )
    fast_vllm_switch = mo.ui.switch(
        value=True,
        label="⚡ Fast vLLM (CUDA Graphs + Prefix Cache + Step-0 Eval + Tight GSM8K Prompt Pad)",
    )
    debug_switch = mo.ui.switch(value=False, label="Verbose Composer + DAPO Debug Logs")
    extra_hydra_input = mo.ui.text(
        value="",
        placeholder="Optional extra Hydra overrides, e.g. ++actor_rollout_ref.actor.optim.lr=1e-6",
        label="Extra Hydra Overrides",
        full_width=True,
    )

    _designer_ui = mo.vstack(
        [
            mo.md("## 🎛️ Step 2: Configure Experiment or Multi-Variant Tournament"),
            run_mode,
            mo.ui.tabs(
                {
                    "Variant / Tournament Selection": mo.vstack([single_variant_picker, tournament_picker]),
                    "Custom Mix Switchboard (used when Custom Mode selected)": mo.vstack(
                        [
                            mo.hstack([sw_adv, sw_clip, sw_agg], widths="equal"),
                            mo.hstack([sw_reg, sw_rewards, sw_filter], widths="equal"),
                        ]
                    ),
                }
            ),
            mo.md("### Compute, Data & Rollout Knobs"),
            mo.hstack([model_picker, custom_model_input, dataset_picker, rollout_n_slider, n_gpus_input], widths=[2, 2, 1, 1, 1]),
            mo.hstack([train_bsz_input, mini_bsz_input, micro_bsz_input, max_resp_len_input], widths="equal"),
            mo.hstack([epochs_input, max_steps_input, save_freq_input, test_freq_input, vllm_mem_slider], widths="equal"),
            mo.md("### ☁️ Automatic Hugging Face Checkpoint Sync, Resume & Speedups"),
            mo.hstack([hf_sync_switch, hf_private_switch, hf_force_retrain_switch, fast_vllm_switch], widths="equal"),
            mo.hstack([hf_custom_repo_input, extra_hydra_input, debug_switch], widths=[2, 2, 1]),
        ]
    )
    _designer_ui
    return (
        custom_model_input,
        dataset_picker,
        debug_switch,
        epochs_input,
        extra_hydra_input,
        fast_vllm_switch,
        hf_custom_repo_input,
        hf_force_retrain_switch,
        hf_private_switch,
        hf_sync_switch,
        max_resp_len_input,
        max_steps_input,
        micro_bsz_input,
        mini_bsz_input,
        model_picker,
        n_gpus_input,
        rollout_n_slider,
        run_mode,
        save_freq_input,
        single_variant_picker,
        sw_adv,
        sw_agg,
        sw_clip,
        sw_filter,
        sw_reg,
        sw_rewards,
        test_freq_input,
        tournament_picker,
        train_bsz_input,
        vllm_mem_slider,
    )


@app.cell(hide_code=True)
def _(
    ALL_RECIPES,
    Path,
    copy,
    custom_model_input,
    dataset_picker,
    debug_switch,
    epochs_input,
    extra_hydra_input,
    fast_vllm_switch,
    hf_custom_repo_input,
    hf_force_retrain_switch,
    hf_private_switch,
    hf_sync_switch,
    max_resp_len_input,
    max_steps_input,
    micro_bsz_input,
    mini_bsz_input,
    mo,
    model_picker,
    n_gpus_input,
    rollout_n_slider,
    run_mode,
    save_freq_input,
    single_variant_picker,
    sw_adv,
    sw_agg,
    sw_clip,
    sw_filter,
    sw_reg,
    sw_rewards,
    test_freq_input,
    tournament_picker,
    train_bsz_input,
    vllm_mem_slider,
    yaml,
):
    def build_normalized_plan() -> tuple[list[dict], list[str]]:
        warnings_list: list[str] = []
        rollout_n = int(rollout_n_slider.value)
        micro_bsz = int(micro_bsz_input.value)
        mini_bsz = int(mini_bsz_input.value)
        train_bsz = int(train_bsz_input.value)

        selected_entries: list[tuple[str, dict]] = []
        if run_mode.value == "single":
            _key = single_variant_picker.value
            selected_entries.append((_key, copy.deepcopy(ALL_RECIPES[_key])))
        elif run_mode.value == "track1_papers":
            _track1_order = [
                "paper_base_grpo",
                "paper_dr_grpo",
                "paper_dapo",
                "paper_tr_grpo",
                "paper_krpo",
                "paper_ms_grpo",
                "paper_lambda_grpo",
                "paper_daro",
                "paper_tic_grpo",
                "paper_grpo_lead",
                "paper_rewarding_unlikely",
                "paper_info_grpo",
            ]
            for _key in _track1_order:
                if _key in ALL_RECIPES:
                    selected_entries.append((_key, copy.deepcopy(ALL_RECIPES[_key])))
        elif run_mode.value == "tournament":
            for _key in tournament_picker.value:
                selected_entries.append((_key, copy.deepcopy(ALL_RECIPES[_key])))
        else:
            # Build custom mix dynamically from switchboard
            _clip_mode = sw_clip.value
            _agg_mode = sw_agg.value
            if _clip_mode == "weighted_trust" and _agg_mode == "weighted_token":
                _agg_mode = "global_token"
                warnings_list.append("Auto-switched agg_mode from `weighted_token` to `global_token` to avoid double-weighting TR-GRPO token weights alongside `clip_mode=weighted_trust`.")

            _custom_cfg: dict = {
                "algorithm": {"adv_estimator": sw_adv.value},
                "actor_rollout_ref": {"actor": {"policy_loss": {"loss_mode": "composer"}}, "rollout": {"n": rollout_n}},
                "composer": {
                    "clip_mode": _clip_mode,
                    "clip_ratio": 0.2,
                    "clip_ratio_low": 0.2,
                    "clip_ratio_high": 0.28 if _clip_mode in {"asymmetric", "weighted_trust"} else 1.28 if _clip_mode == "trajectory" else 0.2,
                    "agg_mode": _agg_mode,
                    "regularizer": sw_reg.value,
                    "reg_coef": 0.0 if sw_reg.value == "none" else (0.005 if sw_reg.value == "mutual_info" else 0.05 if sw_reg.value == "preference" else 0.01),
                },
                "trainer": {"balance_batch": False},
            }
            if sw_filter.value:
                _custom_cfg["algorithm"]["filter_groups"] = {"enable": True, "metric": "seq_reward", "max_num_gen_batches": 8}
            if sw_rewards.value:
                _custom_cfg["composer"]["composer_reward_pipeline"] = list(sw_rewards.value)
                if "diversity_adjusted" in sw_rewards.value:
                    _custom_cfg["composer"]["diversity_embedding_source"] = "actor_hidden"
                if sw_adv.value == "novelty_sharp_grpo" and any(r in sw_rewards.value for r in ("unlikeliness", "diversity_adjusted")):
                    _custom_cfg["composer"]["novelty_full_reward_threshold"] = 0.01
                    warnings_list.append("Lowered `novelty_full_reward_threshold=0.01` because upstream reward shaper scales correct rewards below 1.0.")
            if sw_reg.value == "mutual_info":
                _custom_cfg["composer"]["composer_flow"] = "info_grpo"
                _custom_cfg["composer"]["info_alpha"] = 0.5
                _custom_cfg["composer"]["info_detach_ori_entropy"] = False
            if _agg_mode == "group_learnable":
                _custom_cfg["composer"].update({"lambda_learnable": True, "lambda_init": 0.0, "lambda_r": 0.1111, "lambda_lr": 0.1})
            if _agg_mode == "difficulty_weighted":
                _custom_cfg["composer"].update({"difficulty_bins": rollout_n, "difficulty_weight_c": 1.0, "difficulty_weight_lr": 1e-3})

            selected_entries.append(
                (
                    "custom_switchboard_mix",
                    {
                        "title": "Custom Switchboard Mix",
                        "family": "Custom",
                        "hypothesis": "Interactive custom combination built from the 6-axis switchboard.",
                        "config": _custom_cfg,
                    },
                )
            )

        plans: list[dict] = []
        for _slug, _item in selected_entries:
            _cfg = copy.deepcopy(_item["config"])
            _cfg.setdefault("actor_rollout_ref", {}).setdefault("rollout", {})["n"] = rollout_n
            _actor = _cfg["actor_rollout_ref"].setdefault("actor", {})
            _comp = _cfg.setdefault("composer", {})

            _reg = str(_comp.get("regularizer", "none")).lower()
            _agg = str(_comp.get("agg_mode", "token_mean")).lower()
            _flow = str(_comp.get("composer_flow", _cfg.get("algorithm", {}).get("composer_flow", "default"))).lower()
            _needs_grouped = _reg in {"preference", "mutual_info"} or _agg in {"group_learnable", "difficulty_weighted"} or _flow == "info_grpo"

            _eff_n = rollout_n
            if _agg == "difficulty_weighted":
                _comp["difficulty_bins"] = _eff_n
            if (_reg == "mutual_info" or _flow == "info_grpo") and _eff_n % 2 != 0:
                _eff_n += 1
                _cfg["actor_rollout_ref"]["rollout"]["n"] = _eff_n
                warnings_list.append(f"[{_slug}] Bumped rollout.n to even {_eff_n} for Info-GRPOori/aug split.")

            _eff_micro = micro_bsz
            if _needs_grouped:
                _actor["use_dynamic_bsz"] = False
                _actor["shuffle"] = False
                if _eff_micro < _eff_n or _eff_micro % _eff_n != 0:
                    _eff_micro = max(_eff_n, ((_eff_micro + _eff_n - 1) // _eff_n) * _eff_n)
                    warnings_list.append(
                        f"[{_slug}] Auto-aligned ppo_micro_batch_size_per_gpu={_eff_micro} (multiple of rollout.n={_eff_n}) for grouped loss."
                    )
            _actor["ppo_micro_batch_size_per_gpu"] = _eff_micro
            _actor["ppo_mini_batch_size"] = max(int(_eff_micro), mini_bsz)

            _preset = _item.get("forced_preset") or _cfg.get("data", {}).get("preset") or dataset_picker.value
            _crf_path = str((_cfg.get("custom_reward_function") or {}).get("path", "") or "")
            if _crf_path.endswith("amir_xml.py"):
                _amir_preset_map = {
                    "gsm8k": "amir_gsm8k",
                    "math": "amir_math",
                    "dapo_math_17k": "amir_dapo_math_17k",
                }
                if _preset in _amir_preset_map:
                    _mapped = _amir_preset_map[_preset]
                    warnings_list.append(
                        f"[{_slug}] Auto-wrapped dataset `{_preset}` -> `{_mapped}` so prompts include AMIR's XML `<think>/<answer>` system prompt matching `amir_xml.py`."
                    )
                    _preset = _mapped
            _selected_model = custom_model_input.value.strip() or model_picker.value
            _model_short = Path(_selected_model.rstrip("/")).name.lower().replace(" ", "-")

            # Auto-enable FSDP2 pinned-CPU layer streaming on 1 GPU for >=7B models (7.6B FP32 weights+grads+AdamW = 113.6 GiB > 95 GiB)
            _is_large_single_gpu = int(n_gpus_input.value) == 1 and any(
                tag in _model_short for tag in ("7b", "8b", "9b", "13b", "14b", "32b")
            )
            if _is_large_single_gpu:
                _actor["strategy"] = "fsdp2"
                _actor.setdefault("fsdp_config", {})["offload_policy"] = True
                _ref_block = _cfg["actor_rollout_ref"].setdefault("ref", {})
                _ref_block["strategy"] = "fsdp2"
                _ref_block["log_prob_micro_batch_size_per_gpu"] = min(4, _eff_micro)
                _cfg["actor_rollout_ref"]["rollout"]["log_prob_micro_batch_size_per_gpu"] = min(4, _eff_micro)
                if not _needs_grouped and _eff_micro > 4:
                    _eff_micro = 4
                    _actor["ppo_micro_batch_size_per_gpu"] = 4
                warnings_list.append(
                    f"[{_slug}] >=7B model on 1 GPU: auto-enabled `strategy=fsdp2` + `offload_policy=true` (pinned-CPU FP32 AdamW + bf16 GPU layer streaming) and `micro_bsz={_eff_micro}` so vLLM + 7B training fit inside 96 GB."
                )

            # Auto-calibrate GDPO length limit if configured >= max_response_length (otherwise length channel is trivially all-1)
            if "gdpo_length_limit" in _comp:
                _resp_budget = int(max_resp_len_input.value)
                _cur_lim = int(_comp["gdpo_length_limit"])
                if _cur_lim >= _resp_budget:
                    _calibrated_lim = max(1, int(0.65 * _resp_budget))
                    _comp["gdpo_length_limit"] = _calibrated_lim
                    warnings_list.append(
                        f"[{_slug}] Scaled `gdpo_length_limit` from {_cur_lim} to {_calibrated_lim} tokens. Check `gdpo/length_exceed_ratio` and `gdpo/length_only_group_ratio` for length signal."
                    )

            # Wire automatic Hugging Face Hub checkpoint sync & resume settings into composer:
            if bool(hf_sync_switch.value):
                _comp["hf_auto_sync"] = True
                _comp["variant_slug"] = _slug
                _comp["hf_private"] = bool(hf_private_switch.value)
                _comp["hf_force_retrain"] = bool(hf_force_retrain_switch.value)
                _comp["hf_delete_local_after_upload"] = True
                if hf_custom_repo_input.value.strip():
                    _comp["hf_checkpoint_repo"] = hf_custom_repo_input.value.strip()
            else:
                _comp["hf_auto_sync"] = False

            _auto_hf_slug = (
                hf_custom_repo_input.value.strip()
                or f"<hf-user>/grpo-{_slug}-{_model_short}-{_preset}".lower()
            )
            plans.append(
                {
                    "slug": _slug,
                    "model_short": _model_short,
                    "title": _item["title"],
                    "hypothesis": _item.get("hypothesis", ""),
                    "dataset_preset": _preset,
                    "model": _selected_model,
                    "total_epochs": int(epochs_input.value),
                    "max_steps": int(max_steps_input.value),
                    "n_gpus": int(n_gpus_input.value),
                    "train_bsz": train_bsz,
                    "max_resp_len": int(max_resp_len_input.value),
                    "vllm_mem": float(vllm_mem_slider.value),
                    "save_freq": int(save_freq_input.value),
                    "test_freq": int(test_freq_input.value),
                    "hf_sync": bool(hf_sync_switch.value),
                    "hf_repo_preview": _auto_hf_slug if bool(hf_sync_switch.value) else "disabled",
                    "fast_vllm": bool(fast_vllm_switch.value),
                    "debug": bool(debug_switch.value),
                    "extra_overrides": extra_hydra_input.value.strip(),
                    "config": _cfg,
                    "yaml_str": yaml.safe_dump(_cfg, sort_keys=False),
                }
            )
        return plans, warnings_list

    execution_plans, plan_warnings = build_normalized_plan()

    launch_btn = mo.ui.run_button(
        label=f"🚀 Launch {len(execution_plans)} Experiment(s) Now",
        kind="success",
    )
    smoke_btn = mo.ui.run_button(
        label="🧪 Run Fast 2-Step Smoke Test (First Selected Variant)",
        kind="warn",
    )

    _warn_md = (
        "\n".join(f"- ⚠️ {w}" for w in plan_warnings)
        if plan_warnings
        else "- ✅ All grouped-rollout, microbatch, and composer invariants validated cleanly."
    )
    _hf_preview_md = (
        f"- ☁️ **HF Auto-Sync & Resume Target:** `{execution_plans[0]['hf_repo_preview']}` "
        f"(syncs every `{execution_plans[0]['save_freq']}` steps + final step; auto-resumes if interrupted!)"
        if execution_plans and execution_plans[0]["hf_sync"]
        else "- ☁️ **HF Auto-Sync:** disabled"
    )
    _preview_yaml = execution_plans[0]["yaml_str"] if execution_plans else "# No variant selected"
    _preview_title = execution_plans[0]["title"] if execution_plans else "None"
    _preview_hyp = execution_plans[0]["hypothesis"] if execution_plans else ""

    _plan_view = mo.vstack(
        [
            mo.md(f"## 🔎 Step 3: Preflight Check & Launch ({len(execution_plans)} queued)"),
            mo.md(_warn_md + "\n" + _hf_preview_md),
            mo.hstack([launch_btn, smoke_btn]),
            mo.accordion(
                {
                    f"📄 Preview Resolved YAML & Hypothesis — {_preview_title}": mo.vstack(
                        [
                            mo.md(f"**Hypothesis:** {_preview_hyp}"),
                            mo.md(f"```yaml\n{_preview_yaml}```"),
                        ]
                    )
                }
            ),
        ]
    )
    _plan_view
    return execution_plans, launch_btn, plan_warnings, smoke_btn


@app.cell(hide_code=True)
def _(
    Path,
    execution_plans,
    json,
    launch_btn,
    mo,
    os,
    resolved_repo_root,
    shlex,
    shutil,
    smoke_btn,
    subprocess,
    sys,
    time,
    train_python_exe,
):
    mo.stop(
        not (launch_btn.value or smoke_btn.value),
        mo.md("*Click **Launch Experiment(s)** or **Run Fast 2-Step Smoke Test** above to start training.*"),
    )

    if str(resolved_repo_root) not in sys.path:
        sys.path.insert(0, str(resolved_repo_root))

    from scripts.launcher_common import (
        build_launcher_env,
        build_training_overrides,
        composer_yaml_to_overrides,
    )

    _is_smoke = bool(smoke_btn.value and not launch_btn.value)
    _active_plans = execution_plans[:1] if _is_smoke else execution_plans
    _hybrids_dir = resolved_repo_root / "configs" / "hybrids"
    _hybrids_dir.mkdir(parents=True, exist_ok=True)
    _ckpt_root = resolved_repo_root / "checkpoints"
    _ckpt_root.mkdir(parents=True, exist_ok=True)

    _py_bin = Path(train_python_exe)
    # Auto-heal datasets<3.6 / fsspec '**' glob bug in-place if needed (~2s) so Step 1 doesn't need re-running
    _ds_ok = subprocess.run(
        [
            str(_py_bin),
            "-c",
            "from packaging.version import Version; import datasets, fsspec; assert Version(datasets.__version__) >= Version('3.6.0') and Version(fsspec.__version__) <= Version('2025.10.0')",
        ],
        capture_output=True,
        check=False,
    ).returncode == 0
    if not _ds_ok:
        mo.output.replace(mo.callout(mo.md("🔧 **Auto-fixing `datasets>=3.6.0` + `fsspec<=2025.9.0` in `/tmp/grpo-py311` (~2s)...**"), kind="info"))
        _uv_exe = shutil.which("uv") or "/usr/local/bin/uv"
        _fix_cmd = (
            [_uv_exe, "pip", "install", "--python", str(_py_bin), "--index-strategy", "unsafe-best-match", "--exclude-newer", "2025-12-01T00:00:00Z", "datasets>=3.6.0,<4.0.0", "fsspec>=2024.6.1,<=2025.9.0", "huggingface-hub>=0.34.0,<1.0.0", "pyarrow>=19.0.0,<21.0.0"]
            if Path(_uv_exe).exists()
            else [str(_py_bin), "-m", "pip", "install", "--no-cache-dir", "datasets>=3.6.0,<4.0.0", "fsspec>=2024.6.1,<=2025.9.0", "huggingface-hub>=0.34.0,<1.0.0", "pyarrow>=19.0.0,<21.0.0"]
        )
        subprocess.run(_fix_cmd, check=False)

    if any(p["dataset_preset"] in {"mbpp", "humaneval", "livecodebench", "code_contests"} for p in _active_plans):
        if subprocess.run([str(_py_bin), "-c", "import pyext"], capture_output=True, check=False).returncode != 0:
            _uv_exe = shutil.which("uv") or "/usr/local/bin/uv"
            subprocess.run(
                [_uv_exe, "pip", "install", "--python", str(_py_bin), "pyext"]
                if Path(_uv_exe).exists()
                else [str(_py_bin), "-m", "pip", "install", "--no-cache-dir", "pyext"],
                check=False,
            )

    run_summaries: list[dict] = []

    for _idx, _plan in enumerate(_active_plans, start=1):
        _slug = _plan["slug"]
        _m_short = _plan.get("model_short", Path(_plan["model"].rstrip("/")).name.lower())
        _run_tag = (
            f"{_slug}_smoke"
            if _is_smoke
            else f"{_slug}__{_m_short}__{_plan['dataset_preset']}"
        )
        _cfg_file = _hybrids_dir / f"{_run_tag}.yaml"
        _cfg_file.write_text(_plan["yaml_str"], encoding="utf-8")

        _amir_calib = bool(
            _plan["config"]
            .get("custom_reward_function", {})
            .get("reward_kwargs", {})
            .get("calibration", False)
        )

        _env = build_launcher_env(resolved_repo_root)
        if _py_bin.parent.name == "bin":
            _env["VIRTUAL_ENV"] = str(_py_bin.parent.parent)
            _env["PATH"] = f"{_py_bin.parent}:{_env.get('PATH', '')}"
            _env.pop("PYTHONHOME", None)

        # Prepare dataset inside the active Python 3.11 training env so HF cache & pyarrow match
        mo.output.replace(
            mo.callout(mo.md(f"📦 **[{_idx}/{len(_active_plans)}] Preparing dataset `{_plan['dataset_preset']}` via `{_py_bin}`...**"), kind="info")
        )
        _prep_proc = subprocess.run(
            [
                str(_py_bin),
                "-c",
                (
                    "import json, sys; from scripts.prepare_dataset import _prepare_dataset; "
                    f"res = _prepare_dataset('', '', {_plan['dataset_preset']!r}, amir_calibration={_amir_calib!r}); "
                    "print('__DATASET_PATHS__=' + json.dumps(list(res)))"
                ),
            ],
            cwd=str(resolved_repo_root),
            env=_env,
            capture_output=True,
            text=True,
            check=False,
        )
        if _prep_proc.returncode != 0:
            mo.stop(
                True,
                mo.callout(
                    mo.md(f"❌ **Dataset preparation failed (exit {_prep_proc.returncode}):**\n```text\n{_prep_proc.stdout}\n{_prep_proc.stderr}\n```"),
                    kind="danger",
                ),
            )
        _ds_marker = [ln.split("__DATASET_PATHS__=", 1)[1] for ln in _prep_proc.stdout.splitlines() if "__DATASET_PATHS__=" in ln]
        _train_pq, _val_pq = json.loads(_ds_marker[-1])

        _ckpt_dir = _ckpt_root / _run_tag
        _ckpt_dir.mkdir(parents=True, exist_ok=True)

        _extra_parts = [
            f"++data.train_batch_size={16 if _is_smoke else _plan['train_bsz']}",
            f"++data.max_response_length={512 if _is_smoke else _plan['max_resp_len']}",
            f"++actor_rollout_ref.rollout.gpu_memory_utilization={_plan['vllm_mem']}",
            f"++actor_rollout_ref.rollout.max_model_len={max(2048, (512 if _is_smoke else _plan['max_resp_len']) + 1152)}",
            f"++trainer.save_freq={-1 if _is_smoke else _plan['save_freq']}",
            f"++trainer.test_freq={-1 if _is_smoke else _plan['test_freq']}",
        ]
        if _is_smoke:
            _smoke_mini = min(
                16,
                int(
                    _plan["config"]
                    .get("actor_rollout_ref", {})
                    .get("actor", {})
                    .get("ppo_mini_batch_size", 16)
                ),
            )
            _extra_parts.append(f"++actor_rollout_ref.actor.ppo_mini_batch_size={_smoke_mini}")
            _extra_parts.append("++composer.hf_auto_sync=false")
            _extra_parts.append("++trainer.total_training_steps=2")
        elif _plan["max_steps"] > 0:
            _extra_parts.append(f"++trainer.total_training_steps={_plan['max_steps']}")
        if _plan.get("fast_vllm", True):
            _extra_parts.extend(
                [
                    "++actor_rollout_ref.rollout.enforce_eager=false",
                    "++actor_rollout_ref.rollout.enable_prefix_caching=true",
                    "++actor_rollout_ref.rollout.enable_chunked_prefill=true",
                ]
            )
            if not _is_smoke:
                _extra_parts.append("++trainer.val_before_train=true")
            if _plan["dataset_preset"] == "gsm8k":
                _extra_parts.append("++data.max_prompt_length=256")
            elif _plan["dataset_preset"] == "amir_gsm8k":
                _extra_parts.append("++data.max_prompt_length=512")
        if _plan["debug"]:
            _extra_parts.append("++algorithm.filter_groups.debug=true")
        if _plan["extra_overrides"]:
            _extra_parts.append(_plan["extra_overrides"])

        _default_loggers = ["console", "wandb"] if bool(os.environ.get("WANDB_API_KEY")) else ["console"]
        _overrides = build_training_overrides(
            config_path=_cfg_file,
            model=_plan["model"],
            train_files=_train_pq,
            val_files=_val_pq,
            run_name=_run_tag,
            total_epochs=1 if _is_smoke else _plan["total_epochs"],
            n_gpus_per_node=_plan["n_gpus"],
            checkpoint_dir=_ckpt_dir,
            project_name="grpo_composer_molab",
            default_logger=_default_loggers,
            extra_overrides=" ".join(_extra_parts),
        )

        _overlay_file = resolved_repo_root / "configs" / "data" / f"{_plan['dataset_preset']}.yaml"
        if not _overlay_file.exists() and str(_plan["dataset_preset"]).startswith("amir_"):
            _base_preset = str(_plan["dataset_preset"])[len("amir_"):]
            _overlay_file = resolved_repo_root / "configs" / "data" / f"{_base_preset}.yaml"
        if _overlay_file.exists():
            _overrides = composer_yaml_to_overrides(_overlay_file) + _overrides

        _cmd = [str(_py_bin), str(resolved_repo_root / "scripts" / "train_grpo.py"), *_overrides]
        if _plan["debug"]:
            _env["GRPO_COMPOSER_DEBUG"] = "1"
            _env["GRPO_COMPOSER_DAPO_DEBUG"] = "1"
            _env["GRPO_COMPOSER_STRICT_VALIDATION"] = "1"

        _log_file = _ckpt_dir / "stdout.log"
        _cmd_preview = "$ " + " ".join(shlex.quote(c) for c in _cmd)
        _run_lines: list[str] = [f"[{_idx}/{len(_active_plans)}] Launching {_plan['title']} -> {_ckpt_dir}\n{_cmd_preview}\n\n"]
        print(_run_lines[0], end="", flush=True)

        def _render_train_live(status_banner: str):
            _tail_txt = "".join(_run_lines[-80:])
            return mo.vstack(
                [
                    mo.callout(mo.md(status_banner), kind="info"),
                    mo.md(f"**Live Training Output (`{_log_file}` — {len(_run_lines)} lines):**\n```text\n{_tail_txt}\n```"),
                ]
            )

        mo.output.replace(_render_train_live(f"🚀 **[{_idx}/{len(_active_plans)}] Running `{_plan['title']}`** ..."))

        _t0 = time.time()
        _last_ui = time.time()
        with _log_file.open("w", encoding="utf-8") as _lf:
            _lf.write(_run_lines[0])
            _lf.flush()
            _proc = subprocess.Popen(
                _cmd,
                cwd=str(resolved_repo_root),
                env=_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert _proc.stdout is not None
            for _line in _proc.stdout:
                _lf.write(_line)
                _lf.flush()
                _run_lines.append(_line)
                print(_line, end="", flush=True)
                if time.time() - _last_ui >= 0.35:
                    _el = time.time() - _t0
                    mo.output.replace(
                        _render_train_live(
                            f"🚀 **[{_idx}/{len(_active_plans)}] Running `{_plan['title']}`** (`{_el:.1f}s` elapsed)"
                        )
                    )
                    _last_ui = time.time()
            _rc = _proc.wait()

        _elapsed = round(time.time() - _t0, 1)
        run_summaries.append(
            {
                "run_name": _run_tag,
                "variant": _plan["title"],
                "status": "✅ OK" if _rc == 0 else f"❌ Exit {_rc}",
                "duration_sec": _elapsed,
                "metrics_csv": str(_ckpt_dir / "metrics" / "training_metrics.csv"),
                "stdout_log": str(_log_file),
                "tail_log": "".join(_run_lines[-120:]),
            }
        )

    _summary_accordions = {
        f"{r['status']} {r['variant']} ({r['duration_sec']}s) — Last 120 Log Lines": mo.md(f"```text\n{r['tail_log']}\n```")
        for r in run_summaries
    }
    mo.vstack(
        [
            mo.md("### 🏁 Batch Execution Summary"),
            mo.ui.table([{k: v for k, v in r.items() if k != "tail_log"} for r in run_summaries]),
            mo.accordion(_summary_accordions),
        ]
    )
    return (run_summaries,)


@app.cell
def _(Path, mo, resolved_repo_root):
    refresh_metrics_btn = mo.ui.run_button(label="🔄 Refresh Leaderboard & Metric Curves")
    metric_selector = mo.ui.dropdown(
        options=[
            "critic/score/mean",
            "critic/rewards/mean",
            "actor/pg_loss",
            "actor/kl_loss",
            "actor/ppo_kl",
            "actor/entropy",
            "actor/pg_clipfrac",
            "actor/grad_norm",
            "actor/lambda_value",
            "train/num_gen_batches",
        ],
        value="critic/score/mean",
        label="Metric to Plot Across Runs",
    )
    ema_slider = mo.ui.slider(start=0.0, stop=0.95, step=0.05, value=0.60, label="EMA Smoothing")
    export_archive_btn = mo.ui.run_button(label="📦 Bundle All Results + Configs (.tar.gz)")

    _ckpt_dir_hint = resolved_repo_root / "checkpoints"
    mo.vstack(
        [
            mo.md(f"## 📊 Step 4: Live Leaderboard, Curves & Molab Artifact Export (`{_ckpt_dir_hint}`)"),
            mo.hstack([refresh_metrics_btn, metric_selector, ema_slider, export_archive_btn]),
        ]
    )
    return ema_slider, export_archive_btn, metric_selector, refresh_metrics_btn


@app.cell
def _(
    Path,
    ema_slider,
    export_archive_btn,
    metric_selector,
    mo,
    refresh_metrics_btn,
    resolved_repo_root,
    tarfile,
    time,
):
    import matplotlib.pyplot as _plt
    import pandas as _pd

    _ = refresh_metrics_btn.value
    _ckpt_root = resolved_repo_root / "checkpoints"
    _csv_files = sorted(_ckpt_root.glob("*/metrics/training_metrics.csv")) if _ckpt_root.is_dir() else []

    _archive_msg = ""
    if export_archive_btn.value and _ckpt_root.is_dir():
        _bundle_path = resolved_repo_root / f"grpo_molab_results_{int(time.time())}.tar.gz"
        with tarfile.open(_bundle_path, "w:gz") as _tf:
            for _csv in _csv_files:
                _tf.add(_csv, arcname=str(_csv.relative_to(resolved_repo_root)))
            _hyb = resolved_repo_root / "configs" / "hybrids"
            if _hyb.is_dir():
                for _yf in _hyb.glob("*.yaml"):
                    _tf.add(_yf, arcname=str(_yf.relative_to(resolved_repo_root)))
        _archive_msg = f"✅ Saved portable results archive: `{_bundle_path}` (download from the molab sidebar file tree!)"

    if not _csv_files:
        _dashboard = mo.md(
            f"*No `training_metrics.csv` files found under `{_ckpt_root}` yet. Launch a run above and click **Refresh**.*"
        )
    else:
        _leaderboard_rows = []
        _fig, _ax = _plt.subplots(figsize=(10, 4.5))
        _target_metric = metric_selector.value
        _alpha = float(ema_slider.value)
        _plotted_any = False

        for _csv_path in _csv_files:
            _run_id = _csv_path.parents[1].name
            try:
                _df = _pd.read_csv(_csv_path)
            except Exception:
                continue
            if _df.empty or not {"step", "metric", "value"}.issubset(_df.columns):
                continue

            _df["step"] = _pd.to_numeric(_df["step"], errors="coerce")
            _df["value"] = _pd.to_numeric(_df["value"], errors="coerce")
            _df = _df.dropna(subset=["step", "value"])

            def _last_metric(m_name: str) -> float | None:
                _sub = _df[_df["metric"] == m_name].sort_values("step")
                return round(float(_sub["value"].iloc[-1]), 4) if not _sub.empty else None

            _val_rows = _df[_df["metric"].astype(str).str.startswith("val")]
            _best_val = round(float(_val_rows["value"].max()), 4) if not _val_rows.empty else None

            _leaderboard_rows.append(
                {
                    "run": _run_id,
                    "steps": int(_df["step"].max()) if not _df.empty else 0,
                    "score_mean": _last_metric("critic/score/mean"),
                    "best_val": _best_val,
                    "entropy": _last_metric("actor/entropy"),
                    "kl_loss": _last_metric("actor/kl_loss"),
                    "clipfrac": _last_metric("actor/pg_clipfrac"),
                    "lambda": _last_metric("actor/lambda_value"),
                }
            )

            _m_df = _df[_df["metric"] == _target_metric].sort_values("step")
            if not _m_df.empty:
                _vals = _m_df["value"].to_numpy(dtype=float)
                if _alpha > 0.0 and len(_vals) > 1:
                    _ema = [_vals[0]]
                    for _v in _vals[1:]:
                        _ema.append(_alpha * _ema[-1] + (1.0 - _alpha) * _v)
                    _vals = _ema
                _ax.plot(_m_df["step"].to_numpy(), _vals, marker="o", markersize=3, linewidth=1.8, label=_run_id)
                _plotted_any = True

        _ax.set_title(f"{_target_metric} Across Runs (EMA={_alpha:.2f})")
        _ax.set_xlabel("Training Step")
        _ax.set_ylabel(_target_metric)
        _ax.grid(True, alpha=0.25)
        if _plotted_any:
            _ax.legend(loc="best", fontsize=8)
        _fig.tight_layout()

        _parts = []
        if _archive_msg:
            _parts.append(mo.md(_archive_msg))
        _parts.append(mo.ui.table(_leaderboard_rows, label="Cross-Variant Leaderboard"))
        _parts.append(_fig)
        _dashboard = mo.vstack(_parts)

    _dashboard
    return


if __name__ == "__main__":
    app.run()
