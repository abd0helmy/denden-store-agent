from fastapi import FastAPI

from app.api.lifespan import lifespan
from app.api.routes import health, respond
from app.core.logging import configure_logging


def create_app() -> FastAPI:
    configure_logging()
    application = FastAPI(
        title="DenDen Store AI Agent",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.include_router(health.router)
    application.include_router(respond.router)
    return application


app = create_app()
