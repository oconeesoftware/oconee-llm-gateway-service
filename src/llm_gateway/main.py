"""Application entry point.

create_app is a factory (rather than a module-level singleton) so tests can
build isolated app instances with their own settings and dependencies.
"""

from fastapi import FastAPI

from llm_gateway.api import router
from llm_gateway.config import Settings, get_settings


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(title=settings.app_name, version=settings.app_version)
    app.include_router(router)
    return app


app = create_app()
