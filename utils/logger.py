"""
Logger Module
==============
Cấu hình logging cho toàn bộ dự án.
"""

import logging
import os
from datetime import datetime


def setup_logger(name, log_dir=None, level=logging.INFO):
    """
    Tạo logger với output ra console và file.

    Args:
        name: Tên logger.
        log_dir: Thư mục lưu file log. None = chỉ console.
        level: Logging level.

    Returns:
        logging.Logger: Logger đã cấu hình.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Tránh duplicate handlers
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        '[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler
    if log_dir is not None:
        os.makedirs(log_dir, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_file = os.path.join(log_dir, f'{name}_{timestamp}.log')
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger
