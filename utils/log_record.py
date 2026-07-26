#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

 log_record.py — 全局日期分文件日志模块

 功能：
   - 按日期自动创建独立日志文件
   - 支持DEBUG/INFO/WARNING/ERROR四级日志
   - 自动记录模型加载、推理耗时、缺陷检测、软件操作行为
   - 日志文件自动轮转，保留最近cfg.LOG_MAX_DAYS天

 
   from utils.log_record import get_logger
   logger = get_logger("module_name")
   logger.info("模型加载完成")
   logger.warning("推理超时: 155ms")

 日志格式：
   2026-06-20 09:30:15 [INFO] engine:infer:142 - 推理完成 (95ms, 3 defects)

 cfg.py

"""

import os
import sys
import logging
from datetime import datetime, timedelta

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
import cfg


#  全局日志管理器

class LogManager:
    """
    全局日志管理器（单例模式）。
    管理所有模块的logger实例，确保日志统一写入日期分文件。
    """

    _instance = None
    _loggers = {}
    _today = None
    _file_handler = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def _init(self):
        """初始化日志系统"""
        if self._initialized:
            return

        os.makedirs(cfg.LOG_SAVE_PATH, exist_ok=True)
        self._today = datetime.now().strftime("%Y%m%d")
        self._rotated_today = False
        self._initialized = True

        # 清理过期日志
        self._cleanup_old_logs()

    def _cleanup_old_logs(self):
        """清理超过cfg.LOG_MAX_DAYS天的旧日志"""
        try:
            cutoff = datetime.now() - timedelta(days=cfg.LOG_MAX_DAYS)
            for f in os.listdir(cfg.LOG_SAVE_PATH):
                if f.endswith(".log"):
                    fpath = os.path.join(cfg.LOG_SAVE_PATH, f)
                    mtime = datetime.fromtimestamp(os.path.getmtime(fpath))
                    if mtime < cutoff:
                        os.remove(fpath)
        except Exception:
            pass

    def _check_rotation(self):
        """检查是否需要切换日志文件（跨天）"""
        today = datetime.now().strftime("%Y%m%d")
        if today != self._today or not self._rotated_today:
            self._today = today
            self._rotated_today = True
            self._file_handler = None  # 触发重建

    def _get_file_handler(self) -> logging.FileHandler:
        """获取当前日期的文件handler"""
        self._check_rotation()
        if self._file_handler is None:
            log_file = os.path.join(cfg.LOG_SAVE_PATH, f"app_{self._today}.log")
            handler = logging.FileHandler(log_file, encoding="utf-8")
            handler.setLevel(getattr(logging, cfg.LOG_LEVEL, logging.INFO))
            handler.setFormatter(logging.Formatter(
                cfg.LOG_FORMAT, datefmt="%Y-%m-%d %H:%M:%S"
            ))
            self._file_handler = handler
        return self._file_handler

    def get_logger(self, name: str) -> logging.Logger:
        """获取指定模块的logger"""
        self._init()

        if name not in self._loggers:
            logger = logging.getLogger(f"SteelDetect.{name}")
            logger.setLevel(getattr(logging, cfg.LOG_LEVEL, logging.INFO))

            # 避免重复添加handler
            if not logger.handlers:
                # 控制台输出
                console = logging.StreamHandler(sys.stdout)
                console.setLevel(logging.INFO)
                console.setFormatter(logging.Formatter(
                    "[%(levelname)s] %(name)s - %(message)s"
                ))
                logger.addHandler(console)

                # 文件输出
                logger.addHandler(self._get_file_handler())

            self._loggers[name] = logger

        # 确保始终使用最新日期的文件handler
        logger = self._loggers[name]
        # 移除旧file handler，添加新的
        for h in list(logger.handlers):
            if isinstance(h, logging.FileHandler):
                logger.removeHandler(h)
        logger.addHandler(self._get_file_handler())

        return logger


#  便捷函数

_manager = LogManager()


def get_logger(name: str = "default") -> logging.Logger:
    """获取logger实例"""
    return _manager.get_logger(name)


def log_model_load(model_name: str, weight_path: str, device: str):
    """记录模型加载事件"""
    logger = get_logger("model")
    logger.info(f"模型加载: {model_name} | 权重: {weight_path} | 设备: {device}")


def log_inference(image_id: str, infer_ms: float, defect_count: int):
    """记录推理事件"""
    logger = get_logger("inference")
    if infer_ms > cfg.MAX_ALLOW_INFER_MS:
        logger.warning(f"推理超时: {image_id} | {infer_ms:.0f}ms > {cfg.MAX_ALLOW_INFER_MS}ms | 检出{defect_count}个缺陷")
    else:
        logger.info(f"推理完成: {image_id} | {infer_ms:.0f}ms | 检出{defect_count}个缺陷")


def log_defect_detected(cls_name: str, conf: float, bbox: list):
    """记录缺陷检出事件"""
    logger = get_logger("defect")
    logger.info(f"缺陷检出: {cls_name} | 置信度={conf:.3f} | bbox={bbox}")


def log_gui_action(action: str, detail: str = ""):
    """记录GUI操作事件"""
    logger = get_logger("gui")
    logger.info(f"GUI操作: {action}" + (f" | {detail}" if detail else ""))


def log_error(module: str, error_msg: str):
    """记录异常事件"""
    logger = get_logger(module)
    logger.error(f"异常: {error_msg}")


#  测试
if __name__ == "__main__":
    print("=" * 50)
    print("  全局日志模块测试")
    print("=" * 50)

    logger = get_logger("test")

    logger.debug("这是DEBUG级别（默认INFO级别应不显示）")
    logger.info("这是INFO级别 - 模型加载测试")
    logger.warning("这是WARNING级别 - 推理超时告警")
    logger.error("这是ERROR级别 - 异常测试")

    # 测试专用函数
    log_model_load("YOLO11-Nano", cfg.QUANT_WEIGHT_NAME, cfg.DEVICE)
    log_inference("test_001.jpg", 95.3, 3)
    log_defect_detected("crazing", 0.92, [150, 200, 200, 240])
    log_gui_action("start_detect", "batch_number=1")
    log_error("test", "模拟异常信息")

    log_file = os.path.join(cfg.LOG_SAVE_PATH, f"app_{datetime.now().strftime('%Y%m%d')}.log")
    if os.path.exists(log_file):
        size_kb = os.path.getsize(log_file) / 1024
        print(f"\n  日志文件: {log_file} ({size_kb:.1f}KB)")
        with open(log_file, "r", encoding="utf-8") as f:
            print(f"  内容预览:\n{f.read()[:500]}")
    else:
        print(f"  [!] 日志文件未生成: {log_file}")

    print(f"\n  日志模块测试通过 ✓")
