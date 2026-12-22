# 部署与运维指南

本文档覆盖 **interview-memory** 从本机零运维运行到 PostgreSQL / 云托管与反向代理的常见部署方式。

> **安全默认值约定**
> - 应用端口默认仅绑定回环地址 `127.0.0.1:8000`（不直接监听公网 `0.0.0.0`）。
> - 公网部署请始终经由带 HTTPS/TLS 的反向代理访问，并配置 `APP_AUTH_USER` / `APP_AUTH_PASSWORD`。
> - 单服务同源访问保持 `CORS_ALLOW_ORIGINS` 留空即可；切勿放开任意来源或关闭同源保护。

---

## 1. 本地 SQLite（clone 即跑）

适合个人本机使用与贡献开发，零数据库运维（默认开启 SQLite WAL 模式）。

```bash
git clone https://github.com/code-player-x/interview-memory.git
cd interview-memory

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 可选：按需配置邮件、LLM/Agent 判题等
cp .env.example .env

# 首次导入内置精选题库（可重复执行）
python scripts/import_questions_v2.py

# 启动服务（开发时可加 --reload）
uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

启动后访问 `http://127.0.0.1:8000`。数据库与本地配图默认存放在 `data/interview_memory.db` 和 `data/images/`。

---

## 2. Docker Compose + SQLite

适合单机容器化部署，数据持久化在宿主机 `./data` 目录。

```bash
cp .env.example .env
docker compose up -d --build

# 首次导入内置精选题库
docker compose exec app python scripts/import_questions_v2.py
```

- 宿主机仅映射 `127.0.0.1:8000:8000`。
- 镜像内置非 root 用户（UID/GID `10001`）；`docker-compose.yml` 为兼容已有 root 卷默认使用 `0:0`，确认 `./data` 可写后可在 `.env` 中设置 `APP_UID=10001`、`APP_GID=10001`。

---

## 3. Docker Compose + PostgreSQL（自托管推荐）

通过覆盖编排文件 [`docker-compose.postgres.yml`](../docker-compose.postgres.yml) 启用独立的 `postgres:16-alpine` 容器，适合正式长期使用或多端访问。

1. 在 `.env` 中配置数据库凭据（务必替换默认密码）及应用鉴权：

```dotenv
POSTGRES_DB=interview_memory
POSTGRES_USER=interview
POSTGRES_PASSWORD=replace_with_a_strong_random_password

TZ=Asia/Shanghai
APP_AUTH_USER=admin
APP_AUTH_PASSWORD=replace_with_a_strong_password
```

2. 组合启动并导入题库：

```bash
docker compose -f docker-compose.yml -f docker-compose.postgres.yml up -d --build

# 首次导入精选题库
docker compose -f docker-compose.yml -f docker-compose.postgres.yml exec app \
  python scripts/import_questions_v2.py
```

说明：
- `db` 服务通过 healthcheck 就绪后才启动 `app`，数据保存在具名卷 `pgdata`。
- PostgreSQL 端口默认仅在 Compose 内部网络可见，不暴露到公网；`app` 仍继承 `127.0.0.1:8000:8000` 绑定。

---

## 4. 云托管 PostgreSQL（Supabase / Neon / Railway）

若使用托管 PostgreSQL，无需启动本地 `db` 容器，只需在 `.env` 中配置 `DATABASE_URL`（使用 `postgresql+psycopg2://` 驱动前缀并开启 `sslmode=require`），再用标准 `docker compose up -d --build` 或 `uvicorn` 启动即可。应用启动时会自动幂等建表。

### 连接串示例

- **Supabase**（推荐直连或 Session Pooler）：
  ```dotenv
  DATABASE_URL=postgresql+psycopg2://postgres:<PASSWORD>@db.<PROJECT_REF>.supabase.co:5432/postgres?sslmode=require
  ```
- **Neon**：
  ```dotenv
  DATABASE_URL=postgresql+psycopg2://<USER>:<PASSWORD>@<ENDPOINT>.neon.tech/<DBNAME>?sslmode=require
  ```
- **Railway**：将平台生成的 `postgresql://...` 改为 `postgresql+psycopg2://...` 并附带 `?sslmode=require`：
  ```dotenv
  DATABASE_URL=postgresql+psycopg2://postgres:<PASSWORD>@<HOST>:<PORT>/railway?sslmode=require
  ```

### 云端部署推荐配套变量

```dotenv
# 无状态容器或多实例部署建议启用对象存储（兼容 S3 / R2 / OSS / COS / MinIO）
STORAGE_BACKEND=s3
S3_ENDPOINT=https://<account-id>.r2.cloudflarestorage.com
S3_REGION=auto
S3_BUCKET=interview-memory-images
S3_ACCESS_KEY=<ACCESS_KEY>
S3_SECRET_KEY=<SECRET_KEY>
S3_PUBLIC_URL=https://img.example.com

# 定时复习邮件时区与邮件内跳转地址
TZ=Asia/Shanghai
APP_BASE_URL=https://study.example.com

# 公网访问务必开启整站 HTTP Basic 鉴权（配合反向代理 HTTPS）
APP_AUTH_USER=admin
APP_AUTH_PASSWORD=replace_with_a_strong_password

# 同源部署保持留空；仅在独立域名跨域访问时显式填写白名单（逗号分隔）
CORS_ALLOW_ORIGINS=
```

---

## 5. 反向代理与 HTTPS 示例

将域名解析到服务器后，保持应用仅监听 `127.0.0.1:8000`，由反向代理负责 HTTPS 证书与请求转发。

### Caddy（自动申请与续期 TLS 证书）

```caddyfile
study.example.com {
    reverse_proxy 127.0.0.1:8000
}
```

### Nginx

```nginx
server {
    listen 443 ssl http2;
    server_name study.example.com;

    ssl_certificate     /etc/letsencrypt/live/study.example.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/study.example.com/privkey.pem;

    # 允许上传题目配图或批量导入 JSON
    client_max_body_size 20m;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 120s;
    }
}
```

---

## 6. 运维监控、备份与题库同步

### 后台任务状态检查

应用内置运维观测接口 `GET /api/admin/jobs`，可用于排查定时邮件调度、判题失败重试队列与近期任务执行情况（启用了 HTTP Basic 鉴权时需提供账号密码）：

```bash
curl -u "$APP_AUTH_USER:$APP_AUTH_PASSWORD" http://127.0.0.1:8000/api/admin/jobs
```

### 备份与恢复

- **SQLite（含本地配图）**：切勿直接复制正在运行的 `.db` 文件（WAL 模式下易产生不一致）。请先停止应用，再使用 `scripts/backup_data.py` 生成带 SHA-256 清单的快照：

  ```bash
  # 1. 停止应用后备份到新目录
  python scripts/backup_data.py backup --stopped --output backups/snap-20260101

  # 2. 校验快照完整性
  python scripts/backup_data.py verify --snapshot backups/snap-20260101

  # 3. 恢复到全新目录（绝不覆盖现有活跃数据）
  python scripts/backup_data.py restore \
    --snapshot backups/snap-20260101 \
    --output restored-data/snap-20260101
  ```

- **PostgreSQL**：定期执行 `pg_dump` 逻辑备份（云托管库可结合平台自动快照 / PITR）；若 `STORAGE_BACKEND=local`，需一并备份 `./data/images/`：

  ```bash
  docker compose -f docker-compose.yml -f docker-compose.postgres.yml exec -T db \
    pg_dump -U "${POSTGRES_USER:-interview}" "${POSTGRES_DB:-interview_memory}" \
    > backups/pg-$(date +%F).sql
  ```

### `questions_v2` 精选题库原位同步（本地 SQLite）

当仓库更新 `crawler/questions_v2/authored/` 题库内容时，使用 `scripts/sync_questions_v2.py` 增量更新本地 SQLite，**不改动你的做题、复习与错题记录**。**务必先执行默认只读预览，确认变更后再加 `--write`**：

```bash
# 1. 只读预览变更计划（不修改任何数据）
python scripts/sync_questions_v2.py --database data/interview_memory.db

# 2. 确认无误后原位同步（写入前会自动生成完整 SQLite 备份）
python scripts/sync_questions_v2.py --database data/interview_memory.db --write

# 3. 如需同时移除源题库已下线、且没有任何学习记录引用的旧题
python scripts/sync_questions_v2.py --database data/interview_memory.db --write --prune
```
