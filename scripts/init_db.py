"""
Database initialisation script.

Run ONCE after setting up the environment:
    python scripts/init_db.py

What it does:
  1. Creates all PostgreSQL tables (molecules, pipeline_runs, users, refresh_tokens, ...)
  2. Creates the first Admin user (prompts for email + password)
  3. Verifies Neo4j connectivity
  4. Creates Neo4j constraints and indexes
  5. Prints a health summary

Safe to re-run — CREATE IF NOT EXISTS everywhere.
"""
from __future__ import annotations

import sys
import os

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.chdir(os.path.join(os.path.dirname(__file__), ".."))

from loguru import logger


def init_postgres() -> bool:
    logger.info("── PostgreSQL ──────────────────────────────────────────")
    try:
        from data_storage.postgres_manager import PostgresManager, Base
        from auth.models import User, RefreshToken  # registers models with Base
        db = PostgresManager()
        db.create_tables()
        logger.success("✓ All tables created / verified")

        # Check if any admin exists
        with db.session() as sess:
            from auth.models import Role
            admin_count = sess.query(User).filter_by(role=Role.ADMIN).count()
            total_users = sess.query(User).count()

        logger.info(f"  Users in DB: {total_users} (admins: {admin_count})")
        return True
    except Exception as exc:
        logger.error(f"✗ PostgreSQL init failed: {exc}")
        return False


def create_first_admin() -> bool:
    logger.info("── First Admin User ────────────────────────────────────")
    try:
        from data_storage.postgres_manager import PostgresManager
        from auth.models import User, Role
        from auth.jwt_handler import hash_password

        db = PostgresManager()
        with db.session() as sess:
            admin_exists = sess.query(User).filter_by(role=Role.ADMIN).count() > 0

        if admin_exists:
            logger.info("  Admin already exists — skipping")
            return True

        # Prompt for credentials
        print("\n  No admin user found. Create the first admin account:")
        email    = input("  Email:    ").strip()
        password = input("  Password: ").strip()
        name     = input("  Name:     ").strip() or "Admin"

        if not email or not password or len(password) < 8:
            logger.error("  Email required and password must be ≥ 8 chars")
            return False

        with db.session() as sess:
            user = User(
                email=email,
                hashed_password=hash_password(password),
                full_name=name,
                role=Role.ADMIN,
                is_active=True,
            )
            sess.add(user)

        logger.success(f"✓ Admin created: {email} [ADMIN]")
        return True
    except Exception as exc:
        logger.error(f"✗ Admin creation failed: {exc}")
        return False


def init_neo4j() -> bool:
    logger.info("── Neo4j ───────────────────────────────────────────────")
    try:
        from data_storage.neo4j_manager import Neo4jManager
        neo4j = Neo4jManager()
        neo4j.driver.verify_connectivity()

        # Create constraints (idempotent)
        with neo4j.driver.session() as sess:
            sess.run("CREATE CONSTRAINT IF NOT EXISTS FOR (d:Drug) REQUIRE d.name IS UNIQUE")
            sess.run("CREATE CONSTRAINT IF NOT EXISTS FOR (p:Protein) REQUIRE p.name IS UNIQUE")
            sess.run("CREATE CONSTRAINT IF NOT EXISTS FOR (dis:Disease) REQUIRE dis.name IS UNIQUE")
            sess.run("CREATE INDEX IF NOT EXISTS FOR (d:Drug) ON (d.chembl_id)")
            sess.run("CREATE INDEX IF NOT EXISTS FOR (p:Protein) ON (p.uniprot_id)")

        stats = neo4j.get_graph_stats()
        neo4j.close()
        logger.success(f"✓ Neo4j connected — {stats}")
        return True
    except Exception as exc:
        logger.warning(f"⚠ Neo4j unavailable (start with: docker compose up -d neo4j): {exc}")
        return False


def init_redis() -> bool:
    logger.info("── Redis ───────────────────────────────────────────────")
    try:
        import redis
        from config import settings
        r = redis.Redis(
            host=settings.REDIS_HOST,
            port=settings.REDIS_PORT,
            db=settings.REDIS_DB,
            socket_connect_timeout=3,
        )
        r.ping()
        logger.success("✓ Redis connected")
        return True
    except Exception as exc:
        logger.warning(f"⚠ Redis unavailable (start with: docker compose up -d redis): {exc}")
        return False


def init_directories() -> None:
    logger.info("── Directories ─────────────────────────────────────────")
    import os
    from config import settings
    for path in [settings.REPORT_OUTPUT_DIR, settings.MODEL_CHECKPOINT_DIR, "./mlruns"]:
        os.makedirs(path, exist_ok=True)
        logger.info(f"  ✓ {path}")


if __name__ == "__main__":
    logger.info("╔═══════════════════════════════════════════════════════╗")
    logger.info("║   Quantum Drug Discovery — Database Initialisation    ║")
    logger.info("╚═══════════════════════════════════════════════════════╝")

    init_directories()
    pg_ok    = init_postgres()
    admin_ok = create_first_admin() if pg_ok else False
    neo4j_ok = init_neo4j()
    redis_ok = init_redis()

    logger.info("── Summary ─────────────────────────────────────────────")
    logger.info(f"  PostgreSQL : {'✓' if pg_ok    else '✗'}")
    logger.info(f"  Admin user : {'✓' if admin_ok else '✗'}")
    logger.info(f"  Neo4j      : {'✓' if neo4j_ok else '⚠ (non-fatal)'}")
    logger.info(f"  Redis      : {'✓' if redis_ok else '⚠ (non-fatal)'}")

    if not pg_ok:
        logger.error("PostgreSQL failed — cannot continue. Check POSTGRES_* in .env")
        sys.exit(1)

    logger.success("\n✓ Init complete. Start the platform with:  docker compose up")
