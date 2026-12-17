"""Shared API response schemas."""

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    app_name: str
    environment: str
    database_connected: bool
    database_backend: str


class MilestoneStubResponse(BaseModel):
    status: str
    message: str
    endpoint: str
