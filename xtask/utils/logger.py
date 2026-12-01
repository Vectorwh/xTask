import os
import json
import logging
import datetime

from xtask.utils.config_parser import get_xtask_config_data

def init_logger():
    config_data = get_xtask_config_data()
    xtask_log_level = config_data.get("ENV_CONFIG").get("XTask_LOG_LEVEL", "INFO")
    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    logging.basicConfig(format=
                        '%(asctime)s - %(levelname)s - [xTASK](%(filename)s:%(lineno)d): %(message)s',
                        level=xtask_log_level)

    # 文件日志：写入 LOG_PATH 目录（时间戳文件名），确保 e2e 失败后可回溯。
    # 目录创建失败时静默回退到纯控制台输出，不阻断主流程。
    log_path = config_data.get("ENV_CONFIG").get("LOG_PATH", "logs")
    try:
        os.makedirs(log_path, exist_ok=True)
        log_file = os.path.join(
            log_path,
            f"xtask_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log",
        )
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(xtask_log_level)
        file_handler.setFormatter(logging.Formatter(
            '%(asctime)s - %(levelname)s - [xTASK](%(filename)s:%(lineno)d): %(message)s'
        ))
        root_logger.addHandler(file_handler)
        logging.info("Log file: %s", os.path.abspath(log_file))
    except OSError as exc:
        logging.warning("Failed to create log file in %s: %s", log_path, exc)

    logging.getLogger("paramiko").setLevel(logging.ERROR)
