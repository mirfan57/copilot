"""
Logging configuration with coloredlogs for enhanced visual output and file handlers.
"""

import logging
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path
from typing import Optional

import coloredlogs

from app.core.config import get_settings


def setup_logging(
    logger_name: Optional[str] = None,
    log_level: Optional[str] = None,
    log_format: Optional[str] = None
) -> logging.Logger:
    """
    Setup coloredlogs for the application
    
    Args:
        logger_name: Name of the logger (defaults to root logger)
        log_level: Logging level (defaults to settings)
        log_format: Log format string (defaults to settings)
    
    Returns:
        Configured logger instance
    """
    settings = get_settings()
    
    # Use provided values or fall back to settings
    level = log_level or settings.log_level
    format_string = log_format or settings.log_format
    
    # Validate and clean log level
    valid_levels = ['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL']
    level = level.upper().strip()
    
    # Check if level contains invalid characters or is malformed
    if not level or not level.isalpha() or level not in valid_levels:
        print(f"Warning: Invalid log level '{log_level or settings.log_level}', defaulting to 'INFO'")
        level = 'INFO'
    
    # Create logger
    logger = logging.getLogger(logger_name)
    
    # Configure coloredlogs for this specific logger
    coloredlogs.install(
        level=level,
        logger=logger,
        fmt=format_string,
        datefmt='%Y-%m-%d %H:%M:%S',
        isatty=True,  # Force colors even in Docker/non-TTY environments
        level_styles={
            'debug': {'color': 'cyan'},
            'info': {'color': 'green'},
            'warning': {'color': 'yellow'},
            'error': {'color': 'red'},
            'critical': {'color': 'red', 'bold': True}
        },
        field_styles={
            'asctime': {'color': 'blue'},
            'hostname': {'color': 'magenta'},
            'levelname': {'color': 'white', 'bold': True},
            'name': {'color': 'cyan'},
            'programname': {'color': 'cyan'}
        }
    )
    
    return logger


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger with the specified name and ensure it has coloredlogs configured
    
    Args:
        name: Logger name
    
    Returns:
        Logger instance with coloredlogs configured
    """
    logger = logging.getLogger(name)
    
    # Check if this logger already has coloredlogs configured
    if not any(isinstance(handler, coloredlogs.StandardErrorHandler) for handler in logger.handlers):
        # Configure coloredlogs for this logger
        setup_logging(logger_name=name)
    
    return logger


def _ensure_log_dir() -> Path:
    """Create log directory if it does not exist. Returns path to log dir."""
    settings = get_settings()
    log_path = Path(settings.log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    return log_path


def _log_file_path(suffix: str, extension: str = "log") -> Path:
    """Return base path for a log file: log_dir/service_name[_suffix].extension.
    TimedRotatingFileHandler appends date suffixes to rotated files automatically.
    """
    settings = get_settings()
    log_dir = _ensure_log_dir()
    if suffix:
        return log_dir / f"{settings.service_name}_{suffix}.{extension}"
    return log_dir / f"{settings.service_name}.{extension}"


def _rate_limit_log_path() -> Path:
    """Return base path for rate-limits.log.
    TimedRotatingFileHandler appends date suffixes to rotated files automatically.
    """
    log_dir = _ensure_log_dir()
    return log_dir / "rate-limits.log"


def get_rate_limit_logger() -> logging.Logger:
    """
    Return the dedicated rate-limit logger. Logs to logs/rate-limits.log (daily rotating).
    """
    return logging.getLogger("app.rate_limit")


def configure_root_logger():
    """
    Configure the root logger with coloredlogs and daily rotating file handlers:
    - logs/<service_name>.log (all levels, rotates daily at midnight, 30 backups)
    - logs/<service_name>_errors.log (errors only, rotates daily at midnight, 30 backups)
    - logs/rate-limits.log (rate-limit logger, rotates daily at midnight, 30 backups)
    Idempotent: skips if already configured to avoid duplicate log lines.
    """
    root_logger = logging.getLogger()
    # Avoid duplicate handlers if this is called more than once (e.g. from main and on import)
    if getattr(configure_root_logger, "_configured", False):
        return
    configure_root_logger._configured = True

    settings = get_settings()
    _ensure_log_dir()

    # Validate and clean log level
    valid_levels = ['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL']
    log_level = settings.log_level.upper().strip()

    # Check if log_level contains invalid characters or is malformed
    if not log_level or not log_level.isalpha() or log_level not in valid_levels:
        print(f"Warning: Invalid log level '{settings.log_level}', defaulting to 'INFO'")
        log_level = 'INFO'

    # Configure root logger: setup_logging() adds coloredlogs console handler once (no second install)
    root_logger = setup_logging()

    # Set root logger level
    root_logger.setLevel(getattr(logging, log_level))

    file_fmt = logging.Formatter(settings.log_format, datefmt='%Y-%m-%d %H:%M:%S')

    # Daily rotating file handler: all logs  (rotates at midnight, keeps 30 days)
    main_log_path = _log_file_path("")
    file_handler = TimedRotatingFileHandler(
        main_log_path, when="midnight", backupCount=30, encoding="utf-8"
    )
    file_handler.suffix = "%Y-%m-%d"
    file_handler.setLevel(getattr(logging, log_level))
    file_handler.setFormatter(file_fmt)
    root_logger.addHandler(file_handler)

    # Daily rotating file handler: errors only
    errors_log_path = _log_file_path("errors")
    errors_handler = TimedRotatingFileHandler(
        errors_log_path, when="midnight", backupCount=30, encoding="utf-8"
    )
    errors_handler.suffix = "%Y-%m-%d"
    errors_handler.setLevel(logging.ERROR)
    errors_handler.setFormatter(file_fmt)
    root_logger.addHandler(errors_handler)

    # Rate-limit logger: daily rotating to logs/rate-limits.log
    rate_limit_logger = logging.getLogger("app.rate_limit")
    rate_limit_logger.setLevel(logging.DEBUG)
    rate_limit_logger.propagate = False
    rate_limit_path = _rate_limit_log_path()
    rate_limit_handler = TimedRotatingFileHandler(
        rate_limit_path, when="midnight", backupCount=30, encoding="utf-8"
    )
    rate_limit_handler.suffix = "%Y-%m-%d"
    rate_limit_handler.setFormatter(file_fmt)
    rate_limit_logger.addHandler(rate_limit_handler)

    # Console output is already configured by setup_logging() above; do not call
    # coloredlogs.install() again without logger= as that adds a second root handler and duplicates every line.

    # Also configure for uvicorn and other third-party loggers
    uvicorn_logger = logging.getLogger("uvicorn")
    uvicorn_access_logger = logging.getLogger("uvicorn.access")
    httpx_logger = logging.getLogger("httpx")

    # Reduce httpx logging to WARNING level to suppress health check HTTP requests
    httpx_logger.setLevel(logging.WARNING)

    # Create custom filter to suppress health check access logs
    class HealthCheckFilter(logging.Filter):
        def filter(self, record):
            # Suppress logs containing health check endpoints
            return not ("/health" in record.getMessage())

    # Apply filter to uvicorn access logger
    uvicorn_access_logger.addFilter(HealthCheckFilter())

    for logger in [uvicorn_logger, uvicorn_access_logger, httpx_logger]:
        if not any(isinstance(handler, coloredlogs.StandardErrorHandler) for handler in logger.handlers):
            coloredlogs.install(
                level=log_level,
                logger=logger,
                fmt=settings.log_format,
                datefmt='%Y-%m-%d %H:%M:%S',
                isatty=True,  # Force colors even in Docker/non-TTY environments
                level_styles={
                    'debug': {'color': 'cyan'},
                    'info': {'color': 'green'},
                    'warning': {'color': 'yellow'},
                    'error': {'color': 'red'},
                    'critical': {'color': 'red', 'bold': True}
                },
                field_styles={
                    'asctime': {'color': 'blue'},
                    'hostname': {'color': 'magenta'},
                    'levelname': {'color': 'white', 'bold': True},
                    'name': {'color': 'cyan'},
                    'programname': {'color': 'cyan'}
                }
            )


# Configure root logger and global coloredlogs on module import
configure_root_logger() 