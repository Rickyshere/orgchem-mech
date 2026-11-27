"""Build a clean, self-contained Windows distributable release package for orgchem-mech.

Outputs under `dist_release/`:
  - `orgchem-mech-v1.2.0-win64/`      (ready-to-run staged directory)
  - `orgchem-mech-v1.2.0-win64.zip`   (compressed distributable archive)

Excludes `.venv`, `node_modules`, raw training datasets, `.pt` checkpoints,
LLVM/clang compilers inside `vendor/xtb`, `__pycache__`, and `.env` secrets.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
VERSION = "1.3.0"
PKG_NAME = f"orgchem-mech-v{VERSION}-win64"
DIST_ROOT = ROOT / "dist_release"
STAGE_DIR = DIST_ROOT / PKG_NAME
ZIP_PATH = DIST_ROOT / f"{PKG_NAME}.zip"


RUNTIME_REQUIREMENTS = """# orgchem-mech pure-local runtime dependencies (NO PyTorch / NO Node.js required)
rdkit>=2024.3.1
pydantic>=2.7
numpy>=2.0
networkx>=3.3
fastapi>=0.115
uvicorn>=0.32
onnxruntime>=1.19
synkit>=1.6.2
"""

INSTALL_BAT = r"""@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo ==================================================
echo   有机反应机理与合成平台 - 运行环境一键安装
echo ==================================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [错误] 未检测到 Python，请先安装 Python 3.11 或 3.12 并勾选 Add to PATH。
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] 正在创建独立虚拟环境 .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo [错误] 创建虚拟环境失败。
        pause
        exit /b 1
    )
)

echo [2/3] 正在升级 pip ...
".venv\Scripts\python.exe" -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple

echo [3/3] 正在安装纯本地运行依赖（含 RDKit、FastAPI、ONNX Runtime，无需安装 PyTorch/Node.js）...
".venv\Scripts\pip.exe" install -r requirements-runtime.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
if errorlevel 1 (
    echo [错误] 依赖安装失败，请检查网络后重试。
    pause
    exit /b 1
)

echo.
echo [完成] 安装成功！双击 start_server.bat 即可启动本地服务。
pause
"""

START_BAT = r"""@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [提示] 尚未安装运行环境，请先双击运行 install_env.bat
    pause
    exit /b 1
)

set ORGCHEM_LLM_MODE=local
set OPENBLAS_NUM_THREADS=1
set PYTHONPATH=%~dp0src

echo ==================================================
echo   有机反应机理与合成平台（纯本地引擎 · 零大模型依赖）
echo   访问地址：http://127.0.0.1:8000
echo   按 Ctrl+C 停止服务
echo ==================================================
echo.

start "" http://127.0.0.1:8000
".venv\Scripts\python.exe" -m orgchem_mech.cli serve --host 127.0.0.1 --port 8000
pause
"""

RELEASE_README = f"""# 有机反应机理与合成平台（{PKG_NAME}）

纯本地运行的有机反应机理预测、弯箭头渲染与合成规划平台。本分发包已内置编译好的极简前端、GFN2-xTB v6.8.0 半经验量子化学二进制程序以及本地 ONNX 神经网络模型，**无需安装 Node.js、PyTorch，也无需联网调用外部大语言模型**。

## 快速开始（Windows 64 位）

1. 确保系统已安装 **Python 3.11 或 3.12**（安装时勾选 `Add Python to PATH`）。
2. 双击运行 `install_env.bat`，自动创建 `.venv` 并安装纯本地运行依赖（默认使用清华 PyPI 镜像）。
3. 双击运行 `start_server.bat`，自动打开浏览器访问 `http://127.0.0.1:8000`。

## 两种预测模式说明

- **手工维护库（默认）**：基于陆涛《有机化学》（第 9 版）核心机理库、药化/通用算子、L1 位点级量子重排与 L3 本地 GFN2-xTB 计算，适合常规有机化学反应查询与学习。
- **纯预测（实验性）**：完全禁用手工宏 SMARTS 规则，仅由 L2 极性基元多步束搜索 + L4a 物理有机 MLP + L4b 键电子流 ONNX 图神经网络（5,241 万参数显式活性氢 + FiLM 条件调制）自底向上推演，并经 MechGate 电子守恒校验。**受当前技术限制，纯预测模式正确率较低，不建议用于考试以及作业。**

## 目录结构

- `src/orgchem_mech/`：后端引擎、GFN2-xTB 驱动、L1–L4 推理与 FastAPI 服务
- `frontend/dist/`：已构建的前端静态资源（含 Ketcher 分子结构画板）
- `models/`：本地推理权重（L4a MLP、L4b v3 11.57M ONNX、L4b v4 52.41M 显式氢 ONNX）
- `vendor/xtb/`：精简版 GFN2-xTB v6.8.0 可执行文件与运行库
- `install_env.bat` / `start_server.bat`：Windows 一键安装与启动脚本

## 可选：接入外部兼容大语言模型

默认以纯本地模式运行（`ORGCHEM_LLM_MODE=local`）。如需扩展大模型混合模式，可点击页面右上角齿轮图标（扩展设置），或在根目录复制 `.env.example` 为 `.env` 后填写自定义接口。
"""


def _ignore_pycache(_dir: str, names: list[str]) -> set[str]:
    return {n for n in names if n == "__pycache__" or n.endswith((".pyc", ".pyo"))}


def main() -> None:
    t0 = time.perf_counter()
    if STAGE_DIR.exists():
        shutil.rmtree(STAGE_DIR)
    STAGE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Copy src/
    print("[1/6] Copying src/orgchem_mech ...")
    shutil.copytree(ROOT / "src" / "orgchem_mech", STAGE_DIR / "src" / "orgchem_mech", ignore=_ignore_pycache)

    # 2. Copy built frontend/dist/
    print("[2/6] Copying frontend/dist ...")
    shutil.copytree(ROOT / "frontend" / "dist", STAGE_DIR / "frontend" / "dist")

    # 3. Copy ONLY active production inference models (NO .pt checkpoints, NO backups)
    print("[3/6] Copying active inference models ...")
    m_dst = STAGE_DIR / "models"
    m_dst.mkdir(parents=True, exist_ok=True)
    for fname in ("l4a_polar_reranker.json", "l4c_pathway_reranker.json", "l4b_bond_flow_gnn.onnx", "l4b_v4_explicit_h.onnx", "l4b_v6_graph_transformer.onnx"):
        src_f = ROOT / "models" / fname
        if src_f.exists():
            shutil.copy2(src_f, m_dst / fname)
            print(f"   + models/{fname} ({src_f.stat().st_size / (1024*1024):.2f} MB)")

    # 4. Copy minimal GFN2-xTB runtime (xtb.exe + DLLs + share/, excluding ~2.5 GB LLVM/clang/lib)
    print("[4/6] Copying minimal GFN2-xTB v6.8.0 runtime ...")
    xtb_bin_src = ROOT / "vendor" / "xtb" / "Library" / "bin"
    xtb_bin_dst = STAGE_DIR / "vendor" / "xtb" / "Library" / "bin"
    xtb_bin_dst.mkdir(parents=True, exist_ok=True)
    # Copy xtb.exe and all runtime DLLs (skip huge LLVM/clang/flang exes and unused icu* DLLs)
    copied_xtb_mb = 0.0
    for f in xtb_bin_src.iterdir():
        if not f.is_file():
            continue
        low = f.name.lower()
        if low == "xtb.exe" or (low.endswith(".dll") and not low.startswith(("icu", "clang", "llvm", "flang", "mlir"))):
            shutil.copy2(f, xtb_bin_dst / f.name)
            copied_xtb_mb += f.stat().st_size / (1024 * 1024)
    if (ROOT / "vendor" / "xtb" / "Library" / "share").exists():
        shutil.copytree(ROOT / "vendor" / "xtb" / "Library" / "share", STAGE_DIR / "vendor" / "xtb" / "Library" / "share")
    print(f"   + minimal vendor/xtb runtime ({copied_xtb_mb:.1f} MB, down from 2,607 MB!)")

    # Verify staged xtb.exe runs cleanly with zero missing DLLs!
    xtb_check = subprocess.run(
        [str(xtb_bin_dst / "xtb.exe"), "--version"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert xtb_check.returncode == 0, f"Staged xtb.exe failed: {xtb_check.stderr}"
    print("   + Verified staged xtb.exe --version OK!")

    # 5. Copy metadata & write one-click scripts + README
    print("[5/6] Writing launcher scripts, requirements, and README ...")
    shutil.copy2(ROOT / "pyproject.toml", STAGE_DIR / "pyproject.toml")
    if (ROOT / ".env.example").exists():
        shutil.copy2(ROOT / ".env.example", STAGE_DIR / ".env.example")
    (STAGE_DIR / "requirements-runtime.txt").write_text(RUNTIME_REQUIREMENTS, encoding="utf-8")
    (STAGE_DIR / "install_env.bat").write_text(INSTALL_BAT, encoding="utf-8")
    (STAGE_DIR / "start_server.bat").write_text(START_BAT, encoding="utf-8")
    (STAGE_DIR / "README.md").write_text(RELEASE_README, encoding="utf-8")

    # Calculate staged folder size
    stage_bytes = sum(f.stat().st_size for f in STAGE_DIR.rglob("*") if f.is_file())
    print(f"   + Staged release folder size: {stage_bytes / (1024*1024):.1f} MB")

    # 6. Compress to ZIP
    print(f"[6/6] Compressing to {ZIP_PATH.name} ...")
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for f in sorted(STAGE_DIR.rglob("*")):
            if f.is_file():
                arcname = f.relative_to(DIST_ROOT)
                zf.write(f, arcname=str(arcname))

    zip_mb = ZIP_PATH.stat().st_size / (1024 * 1024)
    print(f"\nDONE in {time.perf_counter()-t0:.1f}s!")
    print(f"  Folder: {STAGE_DIR} ({stage_bytes / (1024*1024):.1f} MB)")
    print(f"  ZIP:    {ZIP_PATH} ({zip_mb:.1f} MB)")


if __name__ == "__main__":
    main()
