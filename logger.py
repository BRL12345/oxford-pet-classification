# logger.py

import logging
import os


# =========================
# Create Logger
# =========================
def create_logger(
        log_dir,
        log_name="train.log"
):
    """
    创建日志记录器

    Args:
        log_dir : 日志保存目录
        log_name : 日志文件名

    Returns:
        logger
    """

    # =========================
    # Create Directory
    # =========================
    os.makedirs(
        log_dir,
        exist_ok=True
    )

    # =========================
    # Log Path
    # =========================
    log_path = os.path.join(
        log_dir,
        log_name
    )

    # =========================
    # Create Logger
    # =========================
    logger = logging.getLogger()

    logger.setLevel(
        logging.INFO
    )

    # =========================
    # Avoid Duplicate Handlers
    # =========================
    if logger.handlers:

        logger.handlers.clear()

    # =========================
    # Formatter
    # =========================
    formatter = logging.Formatter(
        "%(asctime)s - "
        "%(levelname)s - "
        "%(message)s"
    )

    # =========================
    # File Handler
    # =========================
    file_handler = logging.FileHandler(
        log_path,
        encoding="utf-8"
    )

    file_handler.setFormatter(
        formatter
    )

    logger.addHandler(
        file_handler
    )

    # =========================
    # Console Handler
    # =========================
    console_handler = logging.StreamHandler()

    console_handler.setFormatter(
        formatter
    )

    logger.addHandler(
        console_handler
    )

    return logger