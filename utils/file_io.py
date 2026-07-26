#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

 file_io.py — 文件与文件夹批量操作工具库

 功能：
   - create_folders()      批量创建文件夹
   - read_json() / write_json()   JSON批量读写
   - read_excel() / write_excel() Excel批量读写
   - scan_images()         递归扫描图像文件
   - copy_images()         批量复制/归档图像

 
   from utils.file_io import scan_images, write_json
   images = scan_images("./dataset/raw_data")
   write_json(data, "./output/result.json")

 numpy, pandas, openpyxl, PIL

"""

import os
import sys
import json
import shutil
from pathlib import Path
from typing import Union

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

_MISSING = []
try:
    import pandas as pd
    _HAS_PD = True
except ImportError:
    _HAS_PD = False
try:
    import openpyxl
    _HAS_OPENPYXL = True
except ImportError:
    _HAS_OPENPYXL = False
try:
    import numpy as np
except ImportError:
    _MISSING.append("numpy")

if _MISSING:
    print(f"[file_io] 缺失依赖: {', '.join(_MISSING)}")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
import cfg


def create_folders(*paths: str) -> bool:
    """批量创建文件夹"""
    for p in paths:
        os.makedirs(p, exist_ok=True)
    return True


def ensure_dir(path: str) -> str:
    """确保目录存在，返回路径"""
    os.makedirs(path, exist_ok=True)
    return path


def read_json(file_path: str, default=None) -> Union[dict, list]:
    """读取JSON文件，失败返回default"""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"[file_io] JSON读取失败: {file_path} — {e}")
        return default if default is not None else {}


def write_json(data, file_path: str, indent: int = 2) -> bool:
    """写入JSON文件（自动创建目录）"""
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=indent)
        return True
    except Exception as e:
        print(f"[file_io] JSON写入失败: {file_path} — {e}")
        return False


def read_json_batch(file_paths: list) -> list:
    """批量读取JSON文件"""
    results = []
    for p in file_paths:
        results.append(read_json(p))
    return results


def read_excel(file_path: str, sheet_name: str = 0) -> "pd.DataFrame":
    """读取Excel文件"""
    if not _HAS_PD:
        print("[file_io] pandas未安装，无法读取Excel")
        return None
    try:
        return pd.read_excel(file_path, sheet_name=sheet_name, engine="openpyxl")
    except Exception as e:
        print(f"[file_io] Excel读取失败: {file_path} — {e}")
        return None


def write_excel(data: Union[dict, "pd.DataFrame", list],
                file_path: str, sheet_name: str = "Sheet1") -> bool:
    """
    写入Excel文件（自动创建目录）。
    支持dict(列名→列数据)、DataFrame、list of dicts。
    """
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        if not _HAS_PD:
            print("[file_io] pandas未安装，无法写入Excel")
            return False

        if isinstance(data, pd.DataFrame):
            df = data
        elif isinstance(data, dict):
            df = pd.DataFrame(data)
        elif isinstance(data, list) and len(data) > 0 and isinstance(data[0], dict):
            df = pd.DataFrame(data)
        else:
            df = pd.DataFrame({"data": data})

        with pd.ExcelWriter(file_path, engine="openpyxl") as writer:
            df.to_excel(writer, sheet_name=sheet_name, index=False)
        return True
    except Exception as e:
        print(f"[file_io] Excel写入失败: {file_path} — {e}")
        return False


def write_excel_multi_sheet(sheets: dict, file_path: str) -> bool:
    """写入多Sheet Excel文件。sheets = {sheet_name: DataFrame}"""
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        if not _HAS_PD:
            return False
        with pd.ExcelWriter(file_path, engine="openpyxl") as writer:
            for name, df in sheets.items():
                df.to_excel(writer, sheet_name=name, index=False)
        return True
    except Exception as e:
        print(f"[file_io] Excel写入失败: {file_path} — {e}")
        return False


def scan_images(folder: str, recursive: bool = True,
                extensions: set = None) -> list:
    """
    扫描文件夹中所有图像文件。

    返回：
        图像文件绝对路径列表
    """
    if extensions is None:
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}

    if not os.path.isdir(folder):
        return []

    images = []
    if recursive:
        for f in Path(folder).rglob("*"):
            if f.suffix.lower() in extensions:
                images.append(str(f))
    else:
        for f in Path(folder).iterdir():
            if f.is_file() and f.suffix.lower() in extensions:
                images.append(str(f))

    return sorted(images)


def copy_images(src_paths: list, dst_dir: str,
                rename_pattern: str = None) -> list:
    """
    批量复制图像到目标目录。

    返回：
        新路径列表
    """
    os.makedirs(dst_dir, exist_ok=True)
    new_paths = []

    for i, src in enumerate(src_paths):
        if rename_pattern:
            new_name = rename_pattern.format(index=i, name=Path(src).stem,
                                              ext=Path(src).suffix)
        else:
            new_name = Path(src).name
        dst = os.path.join(dst_dir, new_name)
        shutil.copy2(src, dst)
        new_paths.append(dst)

    return new_paths


def get_file_size_mb(file_path: str) -> float:
    """获取文件大小（MB）"""
    return os.path.getsize(file_path) / (1024 * 1024) if os.path.exists(file_path) else 0.0


if __name__ == "__main__":
    print("=" * 50)
    print("  文件IO工具库测试")
    print("=" * 50)

    # 创建测试目录
    test_dir = os.path.join(cfg.PROJECT_ROOT, "test_io_temp")
    create_folders(test_dir, os.path.join(test_dir, "sub1"), os.path.join(test_dir, "sub2"))

    # 写入JSON
    test_data = {"test": "hello", "numbers": [1, 2, 3]}
    json_path = os.path.join(test_dir, "test.json")
    assert write_json(test_data, json_path), "JSON写入失败"
    loaded = read_json(json_path)
    assert loaded == test_data, "JSON读取不一致"
    print(f"  JSON读写: ✓ ({json_path})")

    # 写入Excel
    if _HAS_PD:
        df = pd.DataFrame({"A": [1, 2, 3], "B": ["x", "y", "z"]})
        xlsx_path = os.path.join(test_dir, "test.xlsx")
        assert write_excel(df, xlsx_path), "Excel写入失败"
        loaded_df = read_excel(xlsx_path)
        assert loaded_df is not None and len(loaded_df) == 3, "Excel读取失败"
        print(f"  Excel读写: ✓ ({xlsx_path})")

    # 扫描图像（当前项目目录下应该有的一些png/jpg）
    sample_files = scan_images(cfg.RAW_DATA_PATH, recursive=False)
    print(f"  raw_data图像: {len(sample_files)} 张")

    # 清理测试目录
    shutil.rmtree(test_dir, ignore_errors=True)
    print(f"\n  全部测试通过 ✓")
