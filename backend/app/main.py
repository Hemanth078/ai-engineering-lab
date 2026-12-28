"""AI Engineering Lab — FastAPI entry point."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.auth import router as auth_router
from app.api.health import router as health_router
from app.core.config import get_settings
from app.core.logging import get_logger, setup_logging
from app.database.session import init_db
from app.modules.cortex.router import router as cortex_router
from app.modules.sentinel.router import router as sentinel_router
from app.modules.trustlens.router import router as trustlens_router

setup_logging()
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    settings.ensure_directories()
    init_db()
    logger.info(
        "AI Engineering Lab backend started",
        extra={"extra_fields": {"env": settings.APP_ENV, "llm_provider": settings.LLM_PROVIDER}},
    )
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    application = FastAPI(
        title=settings.APP_NAME,
        description="Unified API for TrustLens AI, CortexAI, and AI Production Sentinel.",
        version="1.0.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        logger.exception(
            "Unhandled backend exception on %s %s",
            request.method,
            request.url.path,
        )
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error."},
        )

    application.include_router(health_router)
    application.include_router(auth_router)
    application.include_router(trustlens_router)
    application.include_router(cortex_router)
    application.include_router(sentinel_router)

    return application


app = create_app()
