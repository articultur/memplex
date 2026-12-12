-- Migration 0008: Phase-B paragraph outbound/inbound sync triggers and native
-- pgvector embedding columns/indexes for memplex_facts and memplex_preferences.
--
-- 1. Extends durable sync node_type constraints and memplex_sync_apply_inbound
--    to cover 'paragraph' alongside the original 5 node/edge kinds, and mounts
--    the Phase-B BEFORE/AFTER local capture triggers on memplex_paragraphs.
-- 2. When upgrading an existing pgvector-enabled schema whose memplex_functions
--    already carries embedding vector(D), mirrors embedding vector(D) onto
--    memplex_facts and memplex_preferences (plus HNSW cosine indexes for
--    D <= 2000). Fresh schemas receive all three columns and indexes atomically
--    when ensure_vector_capability runs.

ALTER TABLE memplex_sync_outbox
    DROP CONSTRAINT memplex_sync_outbox_node_type_check,
    ADD CONSTRAINT memplex_sync_outbox_node_type_check
        CHECK (node_type IN ('function','fact','preference','observation','edge','paragraph'));

ALTER TABLE memplex_sync_entity_versions
    DROP CONSTRAINT memplex_sync_entity_versions_node_type_check,
    ADD CONSTRAINT memplex_sync_entity_versions_node_type_check
        CHECK (node_type IN ('function','fact','preference','observation','edge','paragraph'));

ALTER TABLE memplex_sync_snapshot_items
    DROP CONSTRAINT memplex_sync_snapshot_items_node_type_check,
    ADD CONSTRAINT memplex_sync_snapshot_items_node_type_check
        CHECK (node_type IN ('function','fact','preference','observation','edge','paragraph'));

CREATE OR REPLACE FUNCTION memplex_sync_apply_inbound(batch_jcs BYTEA, request_sha256 TEXT)
RETURNS JSONB
LANGUAGE plpgsql
SECURITY DEFINER
AS $$
DECLARE
    batch JSONB;
    event JSONB;
    scope JSONB;
    event_count INTEGER;
    inbound_origin TEXT;
    tenant TEXT;
    event_tenant TEXT;
    event_uuid TEXT;
    node_kind TEXT;
    entity TEXT;
    operation TEXT;
    version_key TEXT;
    payload JSONB;
    stream BIGINT;
    prior_version TEXT;
    incoming_version JSONB;
    stored_version JSONB;
    fanout BIGINT;
    accepted INTEGER := 0;
    duplicate INTEGER := 0;
    conflict INTEGER := 0;
    receipts JSONB := '[]'::jsonb;
    node_id TEXT;
    edge_parts JSONB;
    edge_weight REAL;
    edge_evidence JSONB;
    edge_created_at TIMESTAMPTZ;
    relation_name TEXT;
BEGIN
    IF batch_jcs IS NULL OR octet_length(batch_jcs) = 0 OR octet_length(batch_jcs) > 4194304
       OR request_sha256 IS NULL OR request_sha256 !~ '^[0-9a-f]{64}$'
       OR encode(pg_catalog.sha256(batch_jcs), 'hex') IS DISTINCT FROM request_sha256 THEN
        RAISE EXCEPTION 'memplex sync inbound batch is invalid' USING ERRCODE = '22023';
    END IF;
    BEGIN
        batch := convert_from(batch_jcs, 'UTF8')::jsonb;
    EXCEPTION WHEN others THEN
        RAISE EXCEPTION 'memplex sync inbound batch is invalid' USING ERRCODE = '22023';
    END;
    IF jsonb_typeof(batch) <> 'object'
       OR (SELECT array_agg(key ORDER BY key) FROM jsonb_object_keys(batch) key)
          IS DISTINCT FROM ARRAY['batch_id','events','origin_node_id','protocol_version']
       OR batch->>'protocol_version' <> '1'
       OR batch->>'batch_id' !~ '^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$'
       OR NULLIF(batch->>'origin_node_id', '') IS NULL
       OR jsonb_typeof(batch->'events') <> 'array' THEN
        RAISE EXCEPTION 'memplex sync inbound batch is invalid' USING ERRCODE = '22023';
    END IF;
    event_count := jsonb_array_length(batch->'events');
    IF event_count < 1 OR event_count > 1000 THEN
        RAISE EXCEPTION 'memplex sync inbound batch is invalid' USING ERRCODE = '22023';
    END IF;
    inbound_origin := batch->>'origin_node_id';
    IF NOT EXISTS (
        SELECT 1 FROM memplex_sync_ingress_principals
        WHERE role_name = session_user AND remote_node_id = inbound_origin AND enabled
    ) THEN
        RAISE EXCEPTION 'memplex sync ingress origin is not authorised' USING ERRCODE = '42501';
    END IF;
    SELECT value->'scope'->>'tenant_id' INTO tenant
    FROM jsonb_array_elements(batch->'events') value LIMIT 1;
    IF NULLIF(tenant, '') IS NULL THEN
        RAISE EXCEPTION 'memplex sync inbound batch is invalid' USING ERRCODE = '22023';
    END IF;
    FOR event IN SELECT value FROM jsonb_array_elements(batch->'events') value LOOP
        IF jsonb_typeof(event) <> 'object'
           OR (SELECT array_agg(key ORDER BY key) FROM jsonb_object_keys(event) key)
              IS DISTINCT FROM ARRAY['entity_key','event_id','node_type','operation','origin_node_id','payload','protocol_version','scope','version']
           OR event->>'protocol_version' <> '1'
           OR event->>'origin_node_id' IS DISTINCT FROM inbound_origin
           OR event->>'event_id' !~ '^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$'
           OR event->>'node_type' NOT IN ('function','fact','preference','observation','edge','paragraph')
           OR event->>'operation' NOT IN ('upsert','tombstone')
           OR NULLIF(event->>'version','') IS NULL
           OR jsonb_typeof(event->'scope') <> 'object' THEN
            RAISE EXCEPTION 'memplex sync inbound event is invalid' USING ERRCODE = '22023';
        END IF;
        scope := event->'scope'; event_tenant := scope->>'tenant_id';
        IF event_tenant IS DISTINCT FROM tenant
           OR (SELECT array_agg(key ORDER BY key) FROM jsonb_object_keys(scope) key)
              IS DISTINCT FROM ARRAY['agent_id','owner_subject_id','session_id','tenant_id','visibility','workspace_id']
           OR NULLIF(scope->>'owner_subject_id','') IS NULL
           OR scope->>'visibility' NOT IN ('user','workspace','session')
           OR (scope->>'visibility' IN ('workspace','session') AND NULLIF(scope->>'workspace_id','') IS NULL)
           OR (scope->>'visibility' = 'session' AND (NULLIF(scope->>'agent_id','') IS NULL OR NULLIF(scope->>'session_id','') IS NULL))
           OR (event->>'node_type' = 'edge' AND event->>'entity_key' !~ '^edge:v1:[A-Za-z0-9_-]+$')
           OR (event->>'node_type' <> 'edge' AND event->>'entity_key' !~ '^node:v1:[A-Za-z0-9_-]+$')
           OR (event->>'operation' = 'upsert' AND jsonb_typeof(event->'payload') <> 'object')
           OR (event->>'operation' = 'tombstone' AND event->'payload' <> 'null'::jsonb) THEN
            RAISE EXCEPTION 'memplex sync inbound event is invalid' USING ERRCODE = '22023';
        END IF;
        IF event->>'node_type' = 'edge' AND event->>'operation' = 'upsert' THEN
            payload := event->'payload';
            IF (SELECT array_agg(key ORDER BY key) FROM jsonb_object_keys(payload) key)
                   IS DISTINCT FROM ARRAY['created_at','evidence','weight']
               OR jsonb_typeof(payload->'weight') <> 'number'
               OR jsonb_typeof(payload->'evidence') <> 'array'
               OR EXISTS (
                   SELECT 1 FROM jsonb_array_elements(payload->'evidence') AS evidence_item
                   WHERE jsonb_typeof(evidence_item) <> 'string'
               )
               OR jsonb_typeof(payload->'created_at') <> 'string'
               OR payload->>'created_at' !~ '^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z$' THEN
                RAISE EXCEPTION 'memplex sync inbound edge payload is invalid' USING ERRCODE = '22023';
            END IF;
            BEGIN
                edge_weight := (payload->>'weight')::DOUBLE PRECISION::REAL;
                edge_created_at := (payload->>'created_at')::TIMESTAMP AT TIME ZONE 'UTC';
            EXCEPTION WHEN others THEN
                RAISE EXCEPTION 'memplex sync inbound edge payload is invalid' USING ERRCODE = '22023';
            END;
            IF pg_catalog.to_char(edge_created_at AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS.US"Z"')
                    IS DISTINCT FROM payload->>'created_at' THEN
                RAISE EXCEPTION 'memplex sync inbound edge payload is invalid' USING ERRCODE = '22023';
            END IF;
        END IF;
        IF event->>'node_type' = 'paragraph' AND event->>'operation' = 'upsert' THEN
            payload := event->'payload';
            IF jsonb_typeof(payload->'raw_text') <> 'string'
               OR NULLIF(btrim(payload->>'raw_text'), '') IS NULL THEN
                RAISE EXCEPTION 'memplex sync inbound paragraph payload is invalid' USING ERRCODE = '22023';
            END IF;
        END IF;
        PERFORM memplex_sync_require_canonical_entity_key(
            event->>'entity_key', CASE WHEN event->>'node_type' = 'edge' THEN 'edge' ELSE 'node' END
        );
        PERFORM memplex_sync_require_canonical_version(event->>'version', inbound_origin, event->>'event_id');
        BEGIN
            incoming_version := convert_from(
                decode(replace(replace(split_part(event->>'version', ':', 2), '-', '+'), '_', '/')
                       || repeat('=', (4 - length(split_part(event->>'version', ':', 2)) % 4) % 4), 'base64'),
                'UTF8'
            )::jsonb;
        EXCEPTION WHEN others THEN
            RAISE EXCEPTION 'memplex sync inbound event is invalid' USING ERRCODE = '22023';
        END;
        IF event->>'version' !~ '^v1:[A-Za-z0-9_-]+$'
           OR jsonb_typeof(incoming_version) <> 'array'
           OR jsonb_array_length(incoming_version) <> 3
           OR jsonb_typeof(incoming_version->0) <> 'string'
           OR jsonb_typeof(incoming_version->1) <> 'string'
           OR jsonb_typeof(incoming_version->2) <> 'string'
           OR incoming_version->>0 !~ '^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z$'
           OR incoming_version->>1 IS DISTINCT FROM inbound_origin
           OR incoming_version->>2 IS DISTINCT FROM event->>'event_id' THEN
            RAISE EXCEPTION 'memplex sync inbound event is invalid' USING ERRCODE = '22023';
        END IF;
    END LOOP;
    IF EXISTS (
        SELECT 1 FROM memplex_sync_batches AS batch_row
        WHERE batch_row.tenant_id=tenant AND batch_row.origin_node_id=inbound_origin AND batch_row.batch_id=batch->>'batch_id'
          AND batch_row.request_sha256 IS DISTINCT FROM memplex_sync_apply_inbound.request_sha256
    ) THEN
        RAISE EXCEPTION 'memplex sync batch digest conflict' USING ERRCODE = '23505';
    END IF;
    IF EXISTS (
        SELECT 1 FROM memplex_sync_batches AS batch_row
        WHERE batch_row.tenant_id=tenant AND batch_row.origin_node_id=inbound_origin AND batch_row.batch_id=batch->>'batch_id'
          AND batch_row.request_sha256 = memplex_sync_apply_inbound.request_sha256
    ) THEN
        RETURN (SELECT batch_row.response FROM memplex_sync_batches AS batch_row
                WHERE batch_row.tenant_id=tenant AND batch_row.origin_node_id=inbound_origin AND batch_row.batch_id=batch->>'batch_id');
    END IF;
    SELECT count(*) INTO fanout FROM memplex_sync_targets AS quota_target
    WHERE quota_target.tenant_id = tenant AND quota_target.enabled;
    PERFORM memplex_sync_assert_delivery_quota(tenant, fanout * event_count);
    PERFORM set_config('memplex.sync_capture', 'required', true);
    PERFORM set_config('memplex.sync_apply_mode', 'inbound', true);
    FOR event IN SELECT value FROM jsonb_array_elements(batch->'events') value LOOP
        IF jsonb_typeof(event) <> 'object'
           OR (SELECT array_agg(key ORDER BY key) FROM jsonb_object_keys(event) key)
              IS DISTINCT FROM ARRAY['entity_key','event_id','node_type','operation','origin_node_id','payload','protocol_version','scope','version']
           OR event->>'protocol_version' <> '1'
           OR event->>'origin_node_id' IS DISTINCT FROM inbound_origin
           OR event->>'event_id' !~ '^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$'
           OR event->>'node_type' NOT IN ('function','fact','preference','observation','edge','paragraph')
           OR event->>'operation' NOT IN ('upsert','tombstone')
           OR NULLIF(event->>'version','') IS NULL
           OR jsonb_typeof(event->'scope') <> 'object' THEN
            RAISE EXCEPTION 'memplex sync inbound event is invalid' USING ERRCODE = '22023';
        END IF;
        scope := event->'scope'; event_tenant := scope->>'tenant_id';
        IF event_tenant IS DISTINCT FROM tenant
           OR NULLIF(scope->>'owner_subject_id','') IS NULL
           OR (SELECT array_agg(key ORDER BY key) FROM jsonb_object_keys(scope) key)
              IS DISTINCT FROM ARRAY['agent_id','owner_subject_id','session_id','tenant_id','visibility','workspace_id']
           OR scope->>'visibility' NOT IN ('user','workspace','session')
           OR (scope->>'visibility' IN ('workspace','session') AND NULLIF(scope->>'workspace_id','') IS NULL)
           OR (scope->>'visibility' = 'session' AND (NULLIF(scope->>'agent_id','') IS NULL OR NULLIF(scope->>'session_id','') IS NULL))
           OR (event->>'node_type' = 'edge' AND event->>'entity_key' !~ '^edge:v1:[A-Za-z0-9_-]+$')
           OR (event->>'node_type' <> 'edge' AND event->>'entity_key' !~ '^node:v1:[A-Za-z0-9_-]+$')
           OR (event->>'operation' = 'upsert' AND jsonb_typeof(event->'payload') <> 'object')
           OR (event->>'operation' = 'tombstone' AND event->'payload' <> 'null'::jsonb) THEN
           RAISE EXCEPTION 'memplex sync inbound event is invalid' USING ERRCODE = '22023';
        END IF;
        event_uuid := event->>'event_id'; node_kind := event->>'node_type'; entity := event->>'entity_key';
        operation := event->>'operation'; version_key := event->>'version'; payload := event->'payload';
        BEGIN
            incoming_version := convert_from(
                decode(replace(replace(split_part(version_key, ':', 2), '-', '+'), '_', '/')
                       || repeat('=', (4 - length(split_part(version_key, ':', 2)) % 4) % 4), 'base64'),
                'UTF8'
            )::jsonb;
        EXCEPTION WHEN others THEN
            RAISE EXCEPTION 'memplex sync inbound event is invalid' USING ERRCODE = '22023';
        END;
        IF version_key !~ '^v1:[A-Za-z0-9_-]+$'
           OR jsonb_typeof(incoming_version) <> 'array'
           OR jsonb_array_length(incoming_version) <> 3
           OR jsonb_typeof(incoming_version->0) <> 'string'
           OR jsonb_typeof(incoming_version->1) <> 'string'
           OR jsonb_typeof(incoming_version->2) <> 'string'
           OR incoming_version->>0 !~ '^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z$'
           OR incoming_version->>1 IS DISTINCT FROM inbound_origin
           OR incoming_version->>2 IS DISTINCT FROM event_uuid THEN
            RAISE EXCEPTION 'memplex sync inbound event is invalid' USING ERRCODE = '22023';
        END IF;
        PERFORM set_config('memplex.tenant_id', tenant, true);
        PERFORM set_config('memplex.subject_id', scope->>'owner_subject_id', true);
        PERFORM set_config('memplex.workspace_id', COALESCE(scope->>'workspace_id', ''), true);
        PERFORM set_config('memplex.agent_id', COALESCE(scope->>'agent_id', ''), true);
        PERFORM set_config('memplex.session_id', COALESCE(scope->>'session_id', ''), true);
        SELECT version_row.version_key INTO prior_version FROM memplex_sync_entity_versions AS version_row
        WHERE version_row.tenant_id=tenant AND version_row.node_type=node_kind AND version_row.entity_key=entity FOR UPDATE;
        IF EXISTS (SELECT 1 FROM memplex_sync_inbox AS inbox_row WHERE inbox_row.tenant_id=tenant AND inbox_row.origin_node_id=inbound_origin AND inbox_row.event_id=event_uuid) THEN
            duplicate := duplicate + 1;
            receipts := receipts || jsonb_build_array(jsonb_build_object('event_id',event_uuid,'outcome','duplicate'));
            CONTINUE;
        END IF;
        IF prior_version IS NOT NULL THEN
            BEGIN
                stored_version := convert_from(
                    decode(replace(replace(split_part(prior_version, ':', 2), '-', '+'), '_', '/')
                           || repeat('=', (4 - length(split_part(prior_version, ':', 2)) % 4) % 4), 'base64'),
                    'UTF8'
                )::jsonb;
            EXCEPTION WHEN others THEN
                RAISE EXCEPTION 'memplex stored sync version is invalid' USING ERRCODE = 'XX000';
            END;
        END IF;
        IF prior_version IS NOT NULL AND (
            (stored_version->>0)::timestamptz,
            stored_version->>1,
            stored_version->>2
        ) >= (
            (incoming_version->>0)::timestamptz,
            incoming_version->>1,
            incoming_version->>2
        ) THEN
            INSERT INTO memplex_sync_inbox (tenant_id,origin_node_id,event_id,outcome) VALUES (tenant,inbound_origin,event_uuid,'rejected_conflict');
            conflict := conflict + 1;
            receipts := receipts || jsonb_build_array(jsonb_build_object('event_id',event_uuid,'outcome','rejected_conflict'));
            CONTINUE;
        END IF;
        IF node_kind = 'edge' THEN
            BEGIN
                edge_parts := convert_from(decode(replace(replace(split_part(entity, ':', 3), '-', '+'), '_', '/') || repeat('=', (4 - length(split_part(entity, ':', 3)) % 4) % 4), 'base64'), 'UTF8')::jsonb;
            EXCEPTION WHEN others THEN
                RAISE EXCEPTION 'memplex sync inbound event is invalid' USING ERRCODE = '22023';
            END;
            IF jsonb_typeof(edge_parts) <> 'array' OR jsonb_array_length(edge_parts) <> 3
               OR jsonb_typeof(edge_parts->0) <> 'string' OR jsonb_typeof(edge_parts->1) <> 'string' OR jsonb_typeof(edge_parts->2) <> 'string' THEN
                RAISE EXCEPTION 'memplex sync inbound event is invalid' USING ERRCODE = '22023';
            END IF;
            IF operation = 'tombstone' THEN
                DELETE FROM memplex_edges WHERE tenant_id=tenant AND source=edge_parts->>0 AND target=edge_parts->>1 AND edge_type=edge_parts->>2;
            ELSE
                edge_weight := (payload->>'weight')::DOUBLE PRECISION::REAL;
                edge_evidence := payload->'evidence';
                edge_created_at := (payload->>'created_at')::TIMESTAMP AT TIME ZONE 'UTC';
                INSERT INTO memplex_edges (tenant_id,source,target,edge_type,weight,evidence,created_at,owner_subject,workspace,visibility,source_agent,source_session)
                VALUES (tenant,edge_parts->>0,edge_parts->>1,edge_parts->>2,edge_weight,edge_evidence,edge_created_at,scope->>'owner_subject_id',COALESCE(scope->>'workspace_id',''),scope->>'visibility',COALESCE(scope->>'agent_id',''),COALESCE(scope->>'session_id',''))
                ON CONFLICT (tenant_id,source,target,edge_type) DO UPDATE SET weight=EXCLUDED.weight,evidence=EXCLUDED.evidence,created_at=EXCLUDED.created_at,owner_subject=EXCLUDED.owner_subject,workspace=EXCLUDED.workspace,visibility=EXCLUDED.visibility,source_agent=EXCLUDED.source_agent,source_session=EXCLUDED.source_session;
            END IF;
        ELSE
            node_id := convert_from(decode(replace(replace(split_part(entity, ':', 3), '-', '+'), '_', '/') || repeat('=', (4 - length(split_part(entity, ':', 3)) % 4) % 4), 'base64'), 'UTF8');
            relation_name := 'memplex_' || CASE node_kind WHEN 'function' THEN 'functions' WHEN 'fact' THEN 'facts' WHEN 'preference' THEN 'preferences' WHEN 'observation' THEN 'observations' WHEN 'paragraph' THEN 'paragraphs' END;
            IF operation = 'tombstone' THEN
                IF node_kind = 'function' AND EXISTS (
                    SELECT 1 FROM memplex_edges AS dependent_edge
                    WHERE dependent_edge.tenant_id=tenant
                      AND (dependent_edge.source=node_id OR dependent_edge.target=node_id)
                ) THEN
                    RAISE EXCEPTION 'memplex function tombstone requires explicit edge tombstones' USING ERRCODE = '23503';
                END IF;
                EXECUTE format('DELETE FROM %I WHERE tenant_id=$1 AND id=$2', relation_name) USING tenant, node_id;
            ELSE
                IF node_kind IN ('function','fact','preference') AND EXISTS (
                    SELECT 1 FROM pg_catalog.pg_attribute
                    WHERE attrelid = format('%I', relation_name)::regclass
                      AND attname = 'embedding'
                      AND attnum > 0
                      AND NOT attisdropped
                ) THEN
                    EXECUTE format('INSERT INTO %I (tenant_id,id,data,owner_subject,workspace,visibility,source_agent,source_session) VALUES ($1,$2,$3,$4,$5,$6,$7,$8) ON CONFLICT (tenant_id,id) DO UPDATE SET data=EXCLUDED.data,owner_subject=EXCLUDED.owner_subject,workspace=EXCLUDED.workspace,visibility=EXCLUDED.visibility,source_agent=EXCLUDED.source_agent,source_session=EXCLUDED.source_session,embedding=CASE WHEN %I.data IS DISTINCT FROM EXCLUDED.data THEN NULL ELSE %I.embedding END', relation_name, relation_name, relation_name)
                    USING tenant,node_id,payload,scope->>'owner_subject_id',COALESCE(scope->>'workspace_id',''),scope->>'visibility',COALESCE(scope->>'agent_id',''),COALESCE(scope->>'session_id','');
                ELSE
                    EXECUTE format('INSERT INTO %I (tenant_id,id,data,owner_subject,workspace,visibility,source_agent,source_session) VALUES ($1,$2,$3,$4,$5,$6,$7,$8) ON CONFLICT (tenant_id,id) DO UPDATE SET data=EXCLUDED.data,owner_subject=EXCLUDED.owner_subject,workspace=EXCLUDED.workspace,visibility=EXCLUDED.visibility,source_agent=EXCLUDED.source_agent,source_session=EXCLUDED.source_session', relation_name)
                    USING tenant,node_id,payload,scope->>'owner_subject_id',COALESCE(scope->>'workspace_id',''),scope->>'visibility',COALESCE(scope->>'agent_id',''),COALESCE(scope->>'session_id','');
                END IF;
            END IF;
        END IF;
        INSERT INTO memplex_sync_outbox (tenant_id,event_id,origin_node_id,node_type,entity_key,operation,version_key,payload,visibility,owner_subject_id,workspace_id,agent_id,session_id)
        VALUES (tenant,event_uuid,inbound_origin,node_kind,entity,operation,version_key,CASE WHEN operation='upsert' THEN payload ELSE NULL END,scope->>'visibility',scope->>'owner_subject_id',scope->>'workspace_id',scope->>'agent_id',scope->>'session_id') RETURNING stream_seq INTO stream;
        INSERT INTO memplex_sync_entity_versions (tenant_id,node_type,entity_key,version_key,deleted,event_id,last_stream_seq)
        VALUES (tenant,node_kind,entity,version_key,operation='tombstone',event_uuid,stream)
        ON CONFLICT (tenant_id,node_type,entity_key) DO UPDATE SET version_key=EXCLUDED.version_key,deleted=EXCLUDED.deleted,event_id=EXCLUDED.event_id,last_stream_seq=EXCLUDED.last_stream_seq;
        INSERT INTO memplex_sync_inbox (tenant_id,origin_node_id,event_id,outcome,applied_stream_seq) VALUES (tenant,inbound_origin,event_uuid,'accepted',stream);
        INSERT INTO memplex_sync_deliveries (tenant_id,target_id,stream_seq,state)
        SELECT tenant,target.target_id,stream,'pending' FROM memplex_sync_targets AS target
        WHERE target.tenant_id=tenant AND target.enabled AND target.remote_node_id IS DISTINCT FROM inbound_origin;
        accepted := accepted + 1;
        receipts := receipts || jsonb_build_array(jsonb_build_object('event_id',event_uuid,'outcome','accepted','stream_seq',stream));
    END LOOP;
    INSERT INTO memplex_sync_batches (tenant_id,origin_node_id,batch_id,request_sha256,response)
    VALUES (tenant,inbound_origin,batch->>'batch_id',request_sha256,jsonb_build_object('accepted',accepted,'duplicate',duplicate,'conflict',conflict,'receipts',receipts))
    ON CONFLICT (tenant_id,origin_node_id,batch_id) DO NOTHING;
    RETURN (SELECT batch_row.response FROM memplex_sync_batches AS batch_row WHERE batch_row.tenant_id=tenant AND batch_row.origin_node_id=inbound_origin AND batch_row.batch_id=batch->>'batch_id');
END;
$$;

REVOKE ALL ON FUNCTION memplex_sync_apply_inbound(BYTEA, TEXT) FROM PUBLIC;

DO $$
DECLARE
    current_schema_name TEXT := current_schema();
    ext_schema TEXT;
    vec_dim INTEGER;
BEGIN
    EXECUTE format(
        'ALTER FUNCTION %I.memplex_sync_apply_inbound(BYTEA, TEXT) SET search_path TO pg_catalog, %I',
        current_schema_name, current_schema_name
    );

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

    IF ext_schema IS NOT NULL AND vec_dim IS NOT NULL THEN
        IF NOT EXISTS (
            SELECT 1 FROM pg_catalog.pg_attribute
            WHERE attrelid = format('%I.memplex_facts', current_schema_name)::regclass
              AND attname = 'embedding' AND NOT attisdropped
        ) THEN
            EXECUTE format(
                'ALTER TABLE %I.memplex_facts ADD COLUMN embedding %I.vector(%s)',
                current_schema_name, ext_schema, vec_dim
            );
        END IF;
        IF NOT EXISTS (
            SELECT 1 FROM pg_catalog.pg_attribute
            WHERE attrelid = format('%I.memplex_preferences', current_schema_name)::regclass
              AND attname = 'embedding' AND NOT attisdropped
        ) THEN
            EXECUTE format(
                'ALTER TABLE %I.memplex_preferences ADD COLUMN embedding %I.vector(%s)',
                current_schema_name, ext_schema, vec_dim
            );
        END IF;
        IF vec_dim <= 2000 THEN
            EXECUTE format(
                'CREATE INDEX IF NOT EXISTS memplex_facts_embedding_hnsw_idx ON %I.memplex_facts USING hnsw (embedding %I.vector_cosine_ops)',
                current_schema_name, ext_schema
            );
            EXECUTE format(
                'CREATE INDEX IF NOT EXISTS memplex_preferences_embedding_hnsw_idx ON %I.memplex_preferences USING hnsw (embedding %I.vector_cosine_ops)',
                current_schema_name, ext_schema
            );
        END IF;
    END IF;
END;
$$;

CREATE TRIGGER memplex_sync_paragraphs_before
BEFORE INSERT OR UPDATE OR DELETE ON memplex_paragraphs
FOR EACH ROW EXECUTE FUNCTION memplex_sync_capture_before('paragraph');

CREATE TRIGGER memplex_sync_paragraphs_after
AFTER INSERT OR UPDATE OR DELETE ON memplex_paragraphs
FOR EACH ROW EXECUTE FUNCTION memplex_sync_capture_local_change('paragraph');
