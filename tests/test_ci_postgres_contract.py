"""Non-skippable PostgreSQL capabilities required by the CI database service."""

from __future__ import annotations

import os

import pytest

from memplex.storage.migrations import PostgresMigrationRunner
from memplex.storage.migrations.runner import VectorCapabilityRequest


def _psycopg2_for_real_postgres_contract():
    """Keep local pgserver-free runs optional, but fail a configured CI gate closed."""
    try:
        import psycopg2
    except ImportError:
        if os.environ.get("MEMPLEX_TEST_POSTGRES_DSN"):
            pytest.fail("MEMPLEX_TEST_POSTGRES_DSN requires psycopg2 to be installed")
        pytest.skip("psycopg2 not installed (install the pgtest extra)")
    return psycopg2


def _quote_pg_ident(ident: str) -> str:
    return '"' + ident.replace('"', '""') + '"'


def _vector_extension_schema(cursor) -> str:
    cursor.execute(
        """
        SELECT ns.nspname
        FROM pg_catalog.pg_extension AS ext
        JOIN pg_catalog.pg_namespace AS ns ON ns.oid = ext.extnamespace
        WHERE ext.extname = 'vector'
        """
    )
    row = cursor.fetchone()
    assert row is not None and row[0], "pgvector extension not installed"
    return str(row[0])


def test_ci_postgres_service_provides_a_working_pgvector_extension(pg_function_dsn: str) -> None:
    """CI must exercise the extension and cosine operator, not merely start PostgreSQL."""
    psycopg2 = _psycopg2_for_real_postgres_contract()
    connection = psycopg2.connect(pg_function_dsn)
    try:
        cursor = connection.cursor()
        try:
            cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cursor.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            assert cursor.fetchone() is not None
            ext_schema = _quote_pg_ident(_vector_extension_schema(cursor))
            cursor.execute(
                f"SELECT '[1,2,3]'::{ext_schema}.vector(3) "
                f"OPERATOR({ext_schema}.<=>) '[1,2,3]'::{ext_schema}.vector(3)"
            )
            assert cursor.fetchone() == (0.0,)
            connection.commit()
        finally:
            cursor.close()
    finally:
        connection.close()


def test_ci_postgres_migration_0010_mounts_all_three_low_dim_hnsw_indexes(
    pg_function_dsn: str,
) -> None:
    """Fresh v10 + ensure_vector_capability(dim<=2000) mounts HNSW on functions, facts, preferences."""
    psycopg2 = _psycopg2_for_real_postgres_contract()
    runner = PostgresMigrationRunner(pg_function_dsn)
    target = runner.inspect_target()
    applied = runner.apply(expected_target=target)
    assert applied.state == "ready"
    assert applied.current_version == 10

    request = VectorCapabilityRequest(dim=8, policy="required")
    status = runner.ensure_vector_capability(
        request,
        "production",
        expected_target=target,
    )
    assert status.state == "ready"

    verified = runner.verify_storage_readiness(
        request,
        "production",
        expected_target=target,
    )
    assert verified.state == "ready"

    connection = psycopg2.connect(pg_function_dsn)
    try:
        cursor = connection.cursor()
        try:
            for idx_name in (
                "memplex_functions_embedding_hnsw_idx",
                "memplex_facts_embedding_hnsw_idx",
                "memplex_preferences_embedding_hnsw_idx",
            ):
                cursor.execute("SELECT to_regclass(%s)", (idx_name,))
                assert cursor.fetchone()[0] is not None, f"missing low-dim HNSW index {idx_name}"
        finally:
            cursor.close()
    finally:
        connection.close()


def test_ci_postgres_service_provides_pgvector_halfvec_and_high_dim_hnsw(
    pg_function_dsn: str,
) -> None:
    """CI pgvector 0.8.6-pg16 must provide halfvec + 3 high-dim (2000<D<=4000) HNSW indexes."""
    psycopg2 = _psycopg2_for_real_postgres_contract()
    require_halfvec = os.environ.get("MEMPLEX_REQUIRE_PGVECTOR_HALFVEC") == "1"

    connection = psycopg2.connect(pg_function_dsn)
    try:
        cursor = connection.cursor()
        try:
            cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cursor.execute(
                """
                SELECT EXISTS (
                    SELECT 1
                    FROM pg_catalog.pg_extension AS ext
                    JOIN pg_catalog.pg_type AS typ
                      ON typ.typnamespace = ext.extnamespace
                     AND typ.typname = 'halfvec'
                    WHERE ext.extname = 'vector'
                )
                """
            )
            has_halfvec = bool(cursor.fetchone()[0])
            connection.commit()
        finally:
            cursor.close()
    finally:
        connection.close()

    if not has_halfvec:
        if require_halfvec:
            pytest.fail("MEMPLEX_REQUIRE_PGVECTOR_HALFVEC=1 requires pgvector >= 0.7 halfvec")
        pytest.skip("pgvector halfvec unavailable in local pgserver (< 0.7)")

    runner = PostgresMigrationRunner(pg_function_dsn)
    target = runner.inspect_target()
    assert runner.apply(expected_target=target).current_version == 10
    request = VectorCapabilityRequest(dim=2048, policy="required")
    status = runner.ensure_vector_capability(
        request,
        "production",
        expected_target=target,
    )
    assert status.state == "ready"
    verified = runner.verify_storage_readiness(
        request,
        "production",
        expected_target=target,
    )
    assert verified.state == "ready"

    connection = psycopg2.connect(pg_function_dsn)
    try:
        cursor = connection.cursor()
        try:
            ext_schema = _quote_pg_ident(_vector_extension_schema(cursor))
            cursor.execute(
                f"SELECT '[1,2,3]'::{ext_schema}.halfvec(3) "
                f"OPERATOR({ext_schema}.<=>) '[1,2,3]'::{ext_schema}.halfvec(3)"
            )
            assert cursor.fetchone() == (0.0,)
            for idx_name in (
                "memplex_functions_embedding_halfvec_hnsw_idx",
                "memplex_facts_embedding_halfvec_hnsw_idx",
                "memplex_preferences_embedding_halfvec_hnsw_idx",
            ):
                cursor.execute("SELECT to_regclass(%s)", (idx_name,))
                assert cursor.fetchone()[0] is not None, f"missing halfvec HNSW index {idx_name}"
        finally:
            cursor.close()
    finally:
        connection.close()


def test_ci_postgres_service_provides_pg_trgm_and_migration_0009_trgm_gin_indexes(
    pg_function_dsn: str,
) -> None:
    """CI pgvector/pg16 must provide pg_trgm and mount all 3 Migration 0009 trigram GIN indexes."""
    psycopg2 = _psycopg2_for_real_postgres_contract()
    require_trgm = os.environ.get("MEMPLEX_REQUIRE_PG_TRGM") == "1"

    connection = psycopg2.connect(pg_function_dsn)
    try:
        cursor = connection.cursor()
        try:
            try:
                cursor.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")
                connection.commit()
                has_trgm = True
            except Exception as exc:  # noqa: BLE001 - optional in minimal pgserver builds
                connection.rollback()
                if require_trgm:
                    pytest.fail(f"MEMPLEX_REQUIRE_PG_TRGM=1 failed to load pg_trgm: {exc}")
                has_trgm = False
        finally:
            cursor.close()
    finally:
        connection.close()

    if not has_trgm:
        pytest.skip("pg_trgm extension unavailable in local pgserver build")

    runner = PostgresMigrationRunner(pg_function_dsn)
    target = runner.inspect_target()
    applied = runner.apply(expected_target=target)
    assert applied.state == "ready"
    assert applied.current_version == 10

    request = VectorCapabilityRequest(dim=0, policy="disabled")
    verified = runner.verify_storage_readiness(
        request,
        "development",
        expected_target=target,
    )
    assert verified.state == "disabled"

    connection = psycopg2.connect(pg_function_dsn)
    try:
        cursor = connection.cursor()
        try:
            for idx_name in (
                "memplex_functions_trgm_idx",
                "memplex_facts_trgm_idx",
                "memplex_preferences_trgm_idx",
            ):
                cursor.execute("SELECT to_regclass(%s)", (idx_name,))
                assert cursor.fetchone()[0] is not None, f"missing pg_trgm GIN index {idx_name}"
        finally:
            cursor.close()
    finally:
        connection.close()
