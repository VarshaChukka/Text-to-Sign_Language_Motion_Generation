"""
signmotionai.api
================
FastAPI REST API for SignMotionAI (Phase 6).

Planned modules
---------------
app.py        — FastAPI application factory and lifespan handler
routes/
  animate.py  — POST /animate endpoint: text → animation data
  health.py   — GET /health endpoint: service health check
  models.py   — GET /models endpoint: list available checkpoints
middleware/
  cors.py     — CORS middleware configuration
  logging.py  — Request/response logging middleware
schemas/
  request.py  — Pydantic request schemas (AnimateRequest)
  response.py — Pydantic response schemas (AnimateResponse, HealthResponse)
dependencies.py — FastAPI dependency injection (pipeline loading, config)
"""
