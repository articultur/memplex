-- Scope filtering can leave a global HNSW scan with too few visible rows.
-- Index each mutually exclusive visibility branch for exact rechecks and
-- for installs without pgvector. Hash keys keep long identifiers bounded.
-- Tenant and all remaining authorization predicates still apply in SQL.
-- These statements run in the runner's schema-confined migration transaction.

CREATE INDEX memplex_functions_user_scope_idx
    ON memplex_functions USING hash (owner_subject) WHERE visibility = 'user';
CREATE INDEX memplex_functions_workspace_scope_idx
    ON memplex_functions USING hash (workspace) WHERE visibility = 'workspace';
CREATE INDEX memplex_functions_session_scope_idx
    ON memplex_functions USING hash (workspace) WHERE visibility = 'session';

CREATE INDEX memplex_facts_user_scope_idx
    ON memplex_facts USING hash (owner_subject) WHERE visibility = 'user';
CREATE INDEX memplex_facts_workspace_scope_idx
    ON memplex_facts USING hash (workspace) WHERE visibility = 'workspace';
CREATE INDEX memplex_facts_session_scope_idx
    ON memplex_facts USING hash (workspace) WHERE visibility = 'session';

CREATE INDEX memplex_preferences_user_scope_idx
    ON memplex_preferences USING hash (owner_subject) WHERE visibility = 'user';
CREATE INDEX memplex_preferences_workspace_scope_idx
    ON memplex_preferences USING hash (workspace) WHERE visibility = 'workspace';
CREATE INDEX memplex_preferences_session_scope_idx
    ON memplex_preferences USING hash (workspace) WHERE visibility = 'session';
