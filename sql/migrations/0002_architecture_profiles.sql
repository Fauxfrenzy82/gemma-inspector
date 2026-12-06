CREATE TABLE IF NOT EXISTS architecture_profiles (
    id SERIAL PRIMARY KEY,
    model_id INTEGER NOT NULL UNIQUE REFERENCES models(id) ON DELETE CASCADE,
    source_file_id INTEGER REFERENCES model_files(id) ON DELETE SET NULL,
    model_type VARCHAR(120),
    architectures_json TEXT NOT NULL DEFAULT '[]',
    config_json TEXT NOT NULL DEFAULT '{}',
    hidden_size INTEGER,
    num_hidden_layers INTEGER,
    intermediate_size INTEGER,
    num_attention_heads INTEGER,
    num_key_value_heads INTEGER,
    head_dim INTEGER,
    vocab_size INTEGER,
    max_position_embeddings INTEGER,
    sliding_window INTEGER,
    rope_theta DOUBLE PRECISION,
    hidden_activation VARCHAR(80),
    norm_epsilon DOUBLE PRECISION,
    num_experts INTEGER,
    experts_per_token INTEGER,
    tie_word_embeddings BOOLEAN,
    vision_config_json TEXT,
    audio_config_json TEXT,
    estimated_total_parameters BIGINT,
    estimated_active_parameters BIGINT,
    parsed_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_architecture_profiles_model_id
    ON architecture_profiles(model_id);
