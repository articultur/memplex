-- Migration 0010: Low-dimensional (D <= 2000) pgvector HNSW cosine index on
-- memplex_functions (matching memplex_facts and memplex_preferences from 0008
-- so all three vector-bearing tables share HNSW ANN search for D <= 2000).
--
-- Strictly schema-confined (uses current_schema() and existing pgvector
-- extension metadata; never issues database-wide CREATE EXTENSION).
-- Idempotent and a clean no-op when pgvector is not installed or D > 2000
-- (where Migration 0009's halfvec HNSW covers 2000 < D <= 4000).

DO $$
DECLARE
    current_schema_name TEXT := current_schema();
    ext_schema TEXT;
    vec_dim INTEGER;
BEGIN
    SELECT ns.nspname, a.atttypmod INTO ext_schema, vec_dim
    FROM pg_catalog.pg_extension AS ext
    JOIN pg_catalog.pg_namespace AS ns ON ns.oid = ext.extnamespace
    JOIN pg_catalog.pg_type AS typ
      ON typ.typnamespace = ext.extnamespace AND typ.typname = 'vector'
    JOIN pg_catalog.pg_attribute AS a
      ON a.attrelid = format('%I.memplex_functions', current_schema_name)::regclass
     AND a.attname = 'embedding'
     AND NOT a.attisdropped
     AND a.atttypid = typ.oid
    WHERE ext.extname = 'vector'
      AND a.atttypmod > 0;

    IF ext_schema IS NOT NULL AND vec_dim IS NOT NULL AND vec_dim > 0 AND vec_dim <= 2000 THEN
        EXECUTE format(
            'CREATE INDEX IF NOT EXISTS memplex_functions_embedding_hnsw_idx '
            'ON %I.memplex_functions USING hnsw (embedding %I.vector_cosine_ops)',
            current_schema_name, ext_schema
        );
    END IF;
END;
$$;
