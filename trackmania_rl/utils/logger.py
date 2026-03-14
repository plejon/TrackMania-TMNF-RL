import logging
import os


def setup_logger(name: str, log_dir: str) -> logging.Logger:
    """Create or retrieve a logger with stream and file handlers.

    If the logger already has handlers it is returned as-is so that
    repeated calls do not add duplicate handlers.
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    os.makedirs(log_dir, exist_ok=True)

    formatter = logging.Formatter("[%(name)s] %(message)s")

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(os.path.join(log_dir, f"{name}.log"))
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger
