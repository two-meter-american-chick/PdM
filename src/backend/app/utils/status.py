from enum import Enum


class RULStatus(str, Enum):
    healthy = "HEALTHY"
    warning = "WARNING"
    critical = "CRITICAL"

