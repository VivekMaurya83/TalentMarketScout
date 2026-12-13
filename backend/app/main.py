"""FastAPI entrypoint compiling the production LangGraph once at startup."""

from contextlib import asynccontextmanager
from typing import Any, Callable, Optional

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.graph import build_scout_graph
from app.api.routes import router as api_router
from app.config import Settings, get_settings
from app.services.adzuna import AdzunaPaginatedResponse, search_jobs_paginated
from app.services.llm_manager import GeminiClientManager, sanitize_secret_text
from app.services.run_manager import RunManager


def create_app(
    settings: Optional[Settings] = None,
    llm: Optional[Any] = None,
    llm_manager: Optional[GeminiClientManager] = None,
    adzuna_paginated_fn: Callable[..., AdzunaPaginatedResponse] = search_jobs_paginated,
) -> FastAPI:
    """Create the FastAPI application with single-worker lifespan initialization."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        # Compile the complete Scout graph and InMemorySaver ONCE per process.
        checkpointer = InMemorySaver()
        manager_llm = llm_manager or (
            GeminiClientManager(settings=cfg, injected_llm=llm)
            if llm is not None
            else GeminiClientManager(settings=cfg)
        )
        compiled_graph = build_scout_graph(
            llm=llm,
            checkpointer=checkpointer,
            settings=cfg,
            adzuna_paginated_fn=adzuna_paginated_fn,
            llm_manager=manager_llm,
        )
        run_manager = RunManager(
            graph=compiled_graph,
            settings=cfg,
            llm_manager=manager_llm,
            checkpointer=checkpointer,
        )

        fastapi_app.state.settings = cfg
        fastapi_app.state.compiled_graph = compiled_graph
        fastapi_app.state.run_manager = run_manager
        try:
            yield
        finally:
            run_manager.shutdown(wait=True)

    application = FastAPI(
        title="Talent Market Scout API",
        version=cfg.app_version,
        description=(
            "FastAPI orchestration layer for the Talent Market Scout LangGraph agent. "
            "Single-worker in-memory prototype without database persistence or authentication."
        ),
        lifespan=lifespan,
    )

    origins = cfg.get_frontend_origins()
    application.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
    )

    @application.exception_handler(Exception)
    async def sanitized_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        safe_msg = sanitize_secret_text(f"{type(exc).__name__}: {exc}", cfg)
        return JSONResponse(
            status_code=500,
            content={"detail": safe_msg, "error_code": "internal_error"},
        )

    application.include_router(api_router)
    return application


app = create_app()
