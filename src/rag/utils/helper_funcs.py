import logging
import os


def get_logger(name: str = __name__) -> logging.Logger:
    """Get a logger with the given name, configured with a default format.

    Args:
        name (str): The name of the logger. Defaults to the module's name.

    Returns:
        logging.Logger: Configured logger instance.
    """
    logger_level = os.environ.get("LOG_LEVEL", "INFO").upper()
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(getattr(logging, logger_level))
    return logger
