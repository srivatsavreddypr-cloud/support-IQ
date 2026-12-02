import logging

def get_logger(log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"supportiq.training.{log_path.parent.name}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        handler = logging.FileHandler(log_path, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
    return logger
