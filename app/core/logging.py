import logging

LOGGER_NAME = "denden_store_agent"


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    # Prevent httpx from logging full signed URLs or query parameters.
    logging.getLogger("httpx").setLevel(logging.WARNING)


def get_logger() -> logging.Logger:
    return logging.getLogger(LOGGER_NAME)
