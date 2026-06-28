"""
Celery Application — Async Ingestion Task Queue
=================================================
Source: https://docs.celeryq.dev/en/stable/getting-started/first-steps-with-celery.html

The ingestion pipeline is decoupled from the read path (OLAP/OLTP separation).
Documents are POSTed to the API, which enqueues a Celery task.
Workers process documents asynchronously without blocking the read path.
"""
from celery import Celery

from common.config import get_settings

settings = get_settings()

celery_app = Celery(
    "rag_ingestion",
    broker=settings.redis_url,
    backend=settings.redis_url,
    include=["ingestion.tasks"],  # fix: explicit include replaces redundant autodiscover_tasks
)

# Celery configuration
# Ref: https://docs.celeryq.dev/en/stable/userguide/configuration.html
celery_app.conf.update(
    # Serialisation — JSON is human-readable and safe
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],

    # Timezone
    timezone="UTC",
    enable_utc=True,

    # Task reliability — retry on worker crash
    task_acks_late=True,
    task_reject_on_worker_lost=True,

    # Prevent memory leaks by replacing workers after N tasks
    worker_max_tasks_per_child=50,

    # Result expiry — keep task results for 24h
    result_expires=86400,

    # Routing — separate queue for ingestion tasks
    task_routes={
        "ingestion.tasks.*": {"queue": "ingestion"},
    },

    # Beat schedule (optional periodic tasks)
    beat_schedule={},
)
