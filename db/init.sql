CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS users (
    user_id VARCHAR(64) PRIMARY KEY,
    username VARCHAR(64) NOT NULL,
    vip_level VARCHAR(16) NOT NULL DEFAULT 'NORMAL',
    phone VARCHAR(32),
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS orders (
    order_id VARCHAR(64) PRIMARY KEY,
    user_id VARCHAR(64) NOT NULL REFERENCES users(user_id),
    product_name VARCHAR(255) NOT NULL,
    category VARCHAR(64) NOT NULL,
    amount NUMERIC(10, 2) NOT NULL,
    status VARCHAR(32) NOT NULL,
    logistics_no VARCHAR(64),
    logistics_status VARCHAR(255),
    shipping_address TEXT NOT NULL,
    shipped_at TIMESTAMPTZ,
    delivered_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_orders_user_id ON orders(user_id);

CREATE TABLE IF NOT EXISTS after_sales_tickets (
    ticket_id VARCHAR(64) PRIMARY KEY,
    order_id VARCHAR(64) NOT NULL REFERENCES orders(order_id),
    user_id VARCHAR(64) NOT NULL REFERENCES users(user_id),
    ticket_type VARCHAR(32) NOT NULL,
    reason TEXT NOT NULL,
    calculated_refund_amount NUMERIC(10, 2) DEFAULT 0.00,
    shipping_fee_covered BOOLEAN DEFAULT FALSE,
    status VARCHAR(32) NOT NULL DEFAULT 'PENDING_CONFIRM',
    audit_note TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS chat_sessions (
    session_id VARCHAR(64) PRIMARY KEY,
    user_id VARCHAR(64) NOT NULL REFERENCES users(user_id),
    mode VARCHAR(32) NOT NULL DEFAULT 'AI_AUTO',
    assigned_agent_id VARCHAR(64),
    sentiment_score DOUBLE PRECISION DEFAULT 0.0,
    low_confidence_count INTEGER DEFAULT 0,
    handoff_summary TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS chat_messages (
    id BIGSERIAL PRIMARY KEY,
    session_id VARCHAR(64) NOT NULL REFERENCES chat_sessions(session_id),
    sender_role VARCHAR(32) NOT NULL,
    content TEXT NOT NULL,
    tool_calls JSONB,
    citations JSONB,
    latency_ms INTEGER DEFAULT 0,
    created_at TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_chat_messages_session ON chat_messages(session_id, created_at);

CREATE TABLE IF NOT EXISTS knowledge_chunks (
    id BIGSERIAL PRIMARY KEY,
    doc_id VARCHAR(64) NOT NULL,
    doc_title VARCHAR(255) NOT NULL,
    section_title VARCHAR(255),
    parent_content TEXT NOT NULL,
    child_content TEXT NOT NULL,
    embedding VECTOR(1024),
    metadata JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_knowledge_embedding ON knowledge_chunks USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS semantic_cache (
    id BIGSERIAL PRIMARY KEY,
    question_text TEXT NOT NULL,
    answer_text TEXT NOT NULL,
    embedding VECTOR(1024),
    hit_count INTEGER DEFAULT 0,
    created_at TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_semantic_cache_embedding ON semantic_cache USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS qa_evaluations (
    id BIGSERIAL PRIMARY KEY,
    session_id VARCHAR(64) NOT NULL REFERENCES chat_sessions(session_id),
    is_resolved BOOLEAN NOT NULL,
    compliance_pass BOOLEAN NOT NULL,
    hallucination_detected BOOLEAN NOT NULL,
    qa_score INTEGER NOT NULL,
    eval_reason TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

INSERT INTO users (user_id, username, vip_level, phone) VALUES
('u_1001', '张普通', 'NORMAL', '13800001001'),
('u_1002', '李尊享', 'SVIP',   '13800001002'),
('u_1003', '王羊毛', 'NORMAL', '13800001003')
ON CONFLICT (user_id) DO NOTHING;

INSERT INTO orders (order_id, user_id, product_name, category, amount, status, logistics_no, logistics_status, shipping_address, shipped_at, delivered_at) VALUES
('ORD20260001', 'u_1001', '降噪蓝牙耳机 Pro', 'ELECTRONICS', 899.00, 'DELIVERED', 'SF100020001', '已签收，签收人：本人', '北京市朝阳区建国路88号', NOW() - INTERVAL '4 days', NOW() - INTERVAL '2 days'),
('ORD20260002', 'u_1001', '纯棉商务衬衫', 'CLOTHING', 259.00, 'PENDING_SHIPMENT', NULL, '仓库打包中，暂未揽收', '北京市朝阳区建国路88号', NULL, NULL),
('ORD20260003', 'u_1001', '机械键盘 K8', 'ELECTRONICS', 499.00, 'DELIVERED', 'JD200030002', '已签收', '北京市朝阳区建国路88号', NOW() - INTERVAL '12 days', NOW() - INTERVAL '10 days'),
('ORD20260004', 'u_1002', '智能空气净化器', 'ELECTRONICS', 1999.00, 'DELIVERED', 'SF100020099', '已签收', '上海市浦东新区世纪大道1号', NOW() - INTERVAL '12 days', NOW() - INTERVAL '10 days'),
('ORD20260005', 'u_1003', '智利车厘子 5斤装', 'FRESH_FOOD', 298.00, 'DELIVERED', 'SF999888777', '已签收', '深圳市南山区科技园', NOW() - INTERVAL '4 days', NOW() - INTERVAL '3 days')
ON CONFLICT (order_id) DO NOTHING;
