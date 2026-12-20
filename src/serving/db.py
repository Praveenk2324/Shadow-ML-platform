from __future__ import annotations

from json
import os
from typing import Any

from sqlalchemy import create_engine, text

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg2://shadow:shadowpass@127.0.0.1:5432/shadow_ml",
)

engine