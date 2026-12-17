"""Top-level API router aggregating all feature routers."""

from fastapi import APIRouter

from backend.app.api import accounts, dataset, detection, graph, models, transactions

api_router = APIRouter(prefix="/api")
api_router.include_router(dataset.router)
api_router.include_router(transactions.router)
api_router.include_router(accounts.router)
api_router.include_router(detection.router)
api_router.include_router(models.router)
api_router.include_router(graph.router)
