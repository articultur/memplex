-- Migration 0009: Materialized lexical GIN indexes for memplex_facts and
-- memplex_preferences, optional pg_trgm CJK/substring GIN acceleration, and
-- pgvector >= 0.7 halfvec HNSW indexes for high-dimensional (2000 < D <= 4000)
-- embeddings.
--
-- 1. Replaces query-time LATERAL to_tsvector() full-table scans on
--    memplex_facts and memplex_preferences with stored generated search_tsv
--    columns backed by GIN indexes (matching memplex_functions' 0001 design).
-- 2. When pg_trgm is already installed in the database, mounts GIN trigram
--    expression indexes on Functions, Facts, and Preferences to accelerate
--    CJK/substring ILIKE fallbacks on large tenants; stays strictly
--    schema-confined (never issues database-wide CREATE EXTENSION) and
--    degrades cleanly when pg_trgm is not installed.
-- 3. When upgrading a pgvector-enabled schema whose embedding dimension sits
--    in (2000, 4000] and pgvector exposes the halfvec type (>= 0.7), creates
--    halfvec cosine HNSW expression indexes across Functions, Facts, and
--    Preferences; skips cleanly on older pgvector (< 0.7) or D > 4000.

ALTER TABLE memplex_facts
    ADD COLUMN search_tsv TSVECTOR GENERATED ALWAYS AS (
        to_tsvector('simple',
            coalesce(data->>'subject', '') || ' ' ||
            coalesce(data->>'predicate', '') || ' ' ||
            coalesce(data->>'object', data->>'object_', '') || ' ' ||
            coalesce(data->>'name', '')
        )
    ) STORED;

CREATE INDEX fts_facts_idx ON memplex_facts USING GIN (search_tsv);

ALTER TABLE memplex_preferences
    ADD COLUMN search_tsv TSVECTOR GENERATED ALWAYS AS (
        to_tsvector('simple',
            coalesce(data->>'name', '') || ' ' ||
            coalesce(data->>'aspect', '') || ' ' ||
            coalesce(data->>'preference', '')
        )
    ) STORED;

CREATE INDEX fts_preferences_idx ON memplex_preferences USING GIN (search_tsv);

DO $$
DECLARE
    current_schema_name TEXT := current_schema();
    ext_schema TEXT;
    ext_ns_oid OID;
    vec_dim INTEGER;
    has_halfvec BOOLEAN := FALSE;
    trgm_schema TEXT;
BEGIN
    -- Optional pg_trgm CJK/substring GIN acceleration when the extension is
    -- already installed in the database (strictly schema-confined; never
    -- performs database-wide CREATE EXTENSION from inside a schema migration).
    SELECT ns.nspname INTO trgm_schema
    FROM pg_catalog.pg_extension AS ext
    JOIN pg_catalog.pg_namespace AS ns ON ns.oid = ext.extnamespace
    WHERE ext.extname = 'pg_trgm';

    IF trgm_schema IS NOT NULL THEN
        EXECUTE format(
            'CREATE INDEX IF NOT EXISTS memplex_functions_trgm_idx ON %I.memplex_functions '
            'USING gin ((coalesce(data->>''name'', '''') || '' '' || coalesce(data->>''domain'', '''') || '' '' || '
            'coalesce(data->>''trigger_text'', '''') || '' '' || coalesce(data->>''action_text'', '''')) %I.gin_trgm_ops)',
            current_schema_name, trgm_schema
        );
        EXECUTE format(
            'CREATE INDEX IF NOT EXISTS memplex_facts_trgm_idx ON %I.memplex_facts '
            'USING gin ((coalesce(data->>''subject'', '''') || '' '' || coalesce(data->>''predicate'', '''') || '' '' || '
            'coalesce(data->>''object'', data->>''object_'', '''') || '' '' || coalesce(data->>''name'', '''')) %I.gin_trgm_ops)',
            current_schema_name, trgm_schema
        );
        EXECUTE format(
            'CREATE INDEX IF NOT EXISTS memplex_preferences_trgm_idx ON %I.memplex_preferences '
            'USING gin ((coalesce(data->>''name'', '''') || '' '' || coalesce(data->>''aspect'', '''') || '' '' || '
            'coalesce(data->>''preference'', '''')) %I.gin_trgm_ops)',
            current_schema_name, trgm_schema
        );
    END IF;

    -- High-dimensional halfvec HNSW indexes (2000 < D <= 4000) when upgrading
    -- an existing pgvector >= 0.7 deployment.
    SELECT ns.nspname, ns.oid, a.atttypmod INTO ext_schema, ext_ns_oid, vec_dim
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

    IF ext_schema IS NOT NULL AND vec_dim IS NOT NULL AND vec_dim > 2000 AND vec_dim <= 4000 THEN
        SELECT EXISTS (
            SELECT 1 FROM pg_catalog.pg_type
            WHERE typnamespace = ext_ns_oid AND typname = 'halfvec'
        ) INTO has_halfvec;
        IF has_halfvec THEN
            EXECUTE format(
                'CREATE INDEX IF NOT EXISTS memplex_functions_embedding_halfvec_hnsw_idx '
                'ON %I.memplex_functions USING hnsw ((embedding::%I.halfvec(%s)) %I.halfvec_cosine_ops)',
                current_schema_name, ext_schema, vec_dim, ext_schema
            );
            EXECUTE format(
                'CREATE INDEX IF NOT EXISTS memplex_facts_embedding_halfvec_hnsw_idx '
                'ON %I.memplex_facts USING hnsw ((embedding::%I.halfvec(%s)) %I.halfvec_cosine_ops)',
                current_schema_name, ext_schema, vec_dim, ext_schema
            );
            EXECUTE format(
                'CREATE INDEX IF NOT EXISTS memplex_preferences_embedding_halfvec_hnsw_idx '
                'ON %I.memplex_preferences USING hnsw ((embedding::%I.halfvec(%s)) %I.halfvec_cosine_ops)',
                current_schema_name, ext_schema, vec_dim, ext_schema
            );
        END IF;
    END IF;
END;
$$;
