from typing import Callable

from fastapi import FastAPI

from app.core.logging_config import configure_logging


def register_startup_handler(app: FastAPI, handler: Callable[[], None]) -> None:
    @app.on_event("startup")
    async def startup_event() -> None:
        configure_logging()
        handler()


def register_shutdown_handler(app: FastAPI, handler: Callable[[], None]) -> None:
    @app.on_event("shutdown")
    async def shutdown_event() -> None:
        handler()

