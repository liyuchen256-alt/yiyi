#!/usr/bin/env python3
"""钢盾智检 — 启动入口。自动找到能用的 Python 环境。"""
import sys, os, subprocess, shutil

PROJECT = os.path.dirname(os.path.abspath(__file__))

def python_can_import(py_path, modules):
    code = "; ".join(f"import {m}" for m in modules)
    r = subprocess.run([py_path, "-c", code], capture_output=True)
    return r.returncode == 0

def find_all_pythons():
    found = []
    found.append(sys.executable)
    venv_py = os.path.join(PROJECT, "venv310", "Scripts", "python.exe")
    if os.path.exists(venv_py):
        found.append(venv_py)
    for conda_root in [
        os.path.expandvars(r"%USERPROFILE%\Miniconda3"),
        os.path.expandvars(r"%USERPROFILE%\Anaconda3"),
        r"C:\ProgramData\Miniconda3",
    ]:
        py = os.path.join(conda_root, "python.exe")
        if os.path.exists(py) and py not in found:
            found.append(py)
    for name in ["python", "python3"]:
        p = shutil.which(name)
        if p and os.path.exists(p) and p not in found:
            found.append(p)
    return found

def main():
    # 找 torch + PyQt5 都 OK 的 Python
    for py in find_all_pythons():
        if python_can_import(py, ["torch", "PyQt5"]):
            if py != sys.executable:
                print(f"[run_gui] 找到可用 Python: {py}")
                print(f"[run_gui] 正在用该 Python 启动 GUI...")
                sys.stdout.flush()
                subprocess.run([py, os.path.join(PROJECT, "gui", "run_gui.py")])
                sys.exit(0)
            # 当前 Python 就有依赖
            sys.path.insert(0, PROJECT)
            from gui.run_gui import main as gui_main
            gui_main()
            return

    # 没找到 → 交给 gui/run_gui.py 自动安装
    print("[run_gui] 未找到完整环境，尝试自动安装...")
    sys.path.insert(0, PROJECT)
    from gui.run_gui import main as gui_main
    gui_main()

if __name__ == "__main__":
    main()
