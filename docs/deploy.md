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

1. 在 `.env` 中配置数据库凭据及应用鉴权（`POSTGRES_PASSWORD` 为**必填项**，未设置时 Compose 会直接报错拒绝启动，不存在默认弱密码）：

```dotenv
POSTGRES_DB=interview_memory
POSTGRES_USER=interview
POSTGRES_PASSWORD=replace_with_a_strong_random_password

TZ=Asia/Shanghai
APP_AUTH_USER=admin
APP_AUTH_PASSWORD=replace_with_a_strong_password
```

> 密码中可直接使用 `@`、`:`、`/`、`#`、`%`、`?` 等特殊字符：`docker-compose.postgres.yml` 会将结构化变量（`POSTGRES_HOST`、`POSTGRES_PORT`、`POSTGRES_DB`、`POSTGRES_USER`、`POSTGRES_PASSWORD`）传入应用，由后端 `SQLAlchemy URL.create()` 自动安全转义，无需手工拼接或百分号编码连接串。

2. 组合启动并导入题库：

```bash
docker compose -f docker-compose.yml -f docker-compose.postgres.yml up -d --build

# 首次导入精选题库
docker compose -f docker-compose.yml -f docker-compose.postgres.yml exec app \
  python scripts/import_questions_v2.py
```

3. **已有持久卷（`pgdata`）修改数据库密码**：

PostgreSQL 官方镜像只在首次初始化空卷 `pgdata` 时使用 `POSTGRES_PASSWORD` 设置角色密码；之后仅修改 `.env` 中的 `POSTGRES_PASSWORD` 不会更新已有数据库角色密码，会导致 `app` 启动鉴权失败。轮换密码请按以下顺序操作：

```bash
# 1. 在运行中的 db 容器内更新数据库角色密码（请把 <新密码> 替换为实际值，单引号需双写转义）
docker compose -f docker-compose.yml -f docker-compose.postgres.yml exec -T db \
  sh -c 'psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "ALTER USER \"'"$POSTGRES_USER"'\" WITH PASSWORD '\''<新密码>'\'';"'

# 2. 同步更新 .env 中的 POSTGRES_PASSWORD=<新密码>

# 3. 重建应用与数据库容器使新环境变量生效
docker compose -f docker-compose.yml -f docker-compose.postgres.yml up -d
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

### 必读：HTTPS 反代下的同源保护（避免 `GET 200` / `POST 403`）

应用内置的 `WebBoundary` 中间件会对所有写请求（`POST` / `PUT` / `DELETE`）执行同源校验：将浏览器携带的 `Origin`（如 `https://study.example.com`）与后端看到的 `scope["scheme"] + "://" + Host` 进行比对。

如果反向代理终结 TLS 后以明文 HTTP 转发给 Uvicorn，但 Uvicorn **未启用** `--proxy-headers` 或未将反代 IP 加入 `--forwarded-allow-ips`，Uvicorn 会忽略 `X-Forwarded-Proto: https`，导致 `scope["scheme"]` 仍为 `http`（`http://study.example.com != https://study.example.com`）。典型现象是：**页面与 `GET` 接口全部 `200`，但所有 `POST/PUT/DELETE` 写操作返回 `403`（`不允许此来源的写请求`）**。

请按你的部署方式为 Uvicorn 显式开启 `--proxy-headers` 并限定可信反代来源 IP：

- **宿主机直接运行 Uvicorn**（本机 Caddy / Nginx 通过回环转发）：
  ```bash
  uvicorn backend.app:app --host 127.0.0.1 --port 8000 \
    --proxy-headers --forwarded-allow-ips=127.0.0.1
  ```
- **Docker Compose 容器部署**（宿主机 Caddy / Nginx 经 Docker 网桥访问容器，或同网段反代容器转发）：先确认实际可信反代 IP / Docker 网桥网关 IP（例如 `docker network inspect <compose网络名> --format '{{(index .IPAM.Config 0).Gateway}}'`），再创建 `docker-compose.override.yml` 覆盖 `app` 启动命令：
  ```yaml
  services:
    app:
      command:
        [
          "uvicorn", "backend.app:app",
          "--host", "0.0.0.0", "--port", "8000",
          "--proxy-headers",
          "--forwarded-allow-ips=<实际可信反代IP或Docker网桥网关IP>"
        ]
  ```
  > **重要（Compose 多文件合并规则）**：只有不带 `-f` 运行 `docker compose up -d --build`（SQLite 默认部署）时，Compose 才会自动加载 `docker-compose.override.yml`。一旦显式使用 `-f`（例如 PostgreSQL 组合部署），**必须**把 `-f docker-compose.override.yml` 一并列入命令，并先用 `config` 核对最终生效参数：
  ```bash
  # 1. SQLite 默认部署（自动合并 docker-compose.override.yml）
  docker compose config | grep -A 8 "command:"
  docker compose up -d --build

  # 2. PostgreSQL 组合部署（显式包含 override，否则反代配置不会生效）
  docker compose \
    -f docker-compose.yml \
    -f docker-compose.postgres.yml \
    -f docker-compose.override.yml \
    config

  docker compose \
    -f docker-compose.yml \
    -f docker-compose.postgres.yml \
    -f docker-compose.override.yml \
    up -d --build
  ```

> **安全警告**：切勿在不可信网络中使用 `--forwarded-allow-ips=*`（允许任意来源伪造 `X-Forwarded-Proto` / `X-Forwarded-For`）。请始终只填写实际反向代理 IP 或对应的 Docker 网桥网关 IP。

### Caddy（自动申请与续期 TLS 证书）

Caddy 默认会透传 `X-Forwarded-Proto`，也可显式声明以确保清晰可审计：

```caddyfile
study.example.com {
    reverse_proxy 127.0.0.1:8000 {
        header_up X-Forwarded-Proto {scheme}
    }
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
        # 必须透传协议头，并配合 Uvicorn --proxy-headers --forwarded-allow-ips=<可信反代IP>
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 120s;
    }
}
```

### 上线验证（同源 HTTPS 写请求放行、跨源写请求仍拦截）

```bash
# 1. 同源 HTTPS POST 应成功（返回 200，而非 403）
curl -i -u "$APP_AUTH_USER:$APP_AUTH_PASSWORD" \
  -X POST "https://study.example.com/api/practice/next" \
  -H "Origin: https://study.example.com" \
  -H "Content-Type: application/json" \
  -d '{"seen_ids": []}'

# 2. 跨源 POST 仍必须返回 403（不允许此来源的写请求）
curl -i -u "$APP_AUTH_USER:$APP_AUTH_PASSWORD" \
  -X POST "https://study.example.com/api/practice/next" \
  -H "Origin: https://evil.example" \
  -H "Content-Type: application/json" \
  -d '{"seen_ids": []}'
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

- **PostgreSQL**：定期执行 `pg_dump` 原子逻辑备份（云托管库可结合平台自动快照 / PITR）；若 `STORAGE_BACKEND=local`，需一并备份 `./data/images/`。请**切勿**直接重定向覆盖已有 `.sql` 文件（否则命令失败时会把当天已有有效备份截断为 0 字节），应先写入带时间戳的 `.tmp` 文件并校验非空后再原子替换：

  ```bash
  set -euo pipefail
  mkdir -p backups
  ts="$(date +%F-%H%M%S)"
  tmp="backups/pg-${ts}-$$.sql.tmp"
  out="backups/pg-${ts}-$$.sql"
  trap 'rm -f "$tmp"' EXIT

  docker compose -f docker-compose.yml -f docker-compose.postgres.yml exec -T db \
    sh -c 'pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB"' > "$tmp"

  test -s "$tmp"
  mv "$tmp" "$out"
  trap - EXIT
  echo "PostgreSQL backup written to $out"
  ```

  > 说明：命令在 `db` 容器内读取真实的 `$POSTGRES_USER` 与 `$POSTGRES_DB`；文件名包含秒级时间戳与 PID（`$$`），同一天甚至同一秒多次执行也不会覆盖或截断已有备份；一旦 `pg_dump` 返回非零或产出为空，`trap` 仅删除本次临时文件 `$tmp`。

  **备份安全性验证步骤**（建议上线前演练一次）：
  1. **同日重复备份**：连续运行上述备份脚本两次，确认 `ls -la backups/pg-*.sql` 中保留两份独立的非空 `.sql` 文件，首份文件大小与校验和未变。
  2. **错误用户名演练**：临时将命令中的 `-U "$POSTGRES_USER"` 改为 `-U invalid_user` 执行，确认脚本以非零状态退出、`backups/` 下无残留 `.tmp` 文件，且前序有效 `.sql` 备份完好无损。
  3. **数据库不可用演练**：在维护窗口停止 `db` 容器（`docker compose -f docker-compose.yml -f docker-compose.postgres.yml stop db`）后运行备份脚本，确认脚本报错退出、不生成 0 字节 `.sql` 文件且已有备份不被破坏，演练后重新启动 `db`。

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
