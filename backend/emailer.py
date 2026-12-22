"""每日复习邮件的固定模板与 SMTP 发送。

模板只接受题目数据和链接，不依赖模型生成，保证通知内容稳定可控。
"""
import os
import smtplib
from datetime import date, datetime, timezone, tzinfo
from email.mime.text import MIMEText
from typing import Iterable, Mapping, Optional


def _target_tz(tz: Optional[tzinfo]) -> tzinfo:
    return tz if tz is not None else datetime.now().astimezone().tzinfo


def _format_date(value, tz: Optional[tzinfo] = None) -> str:
    target_tz = _target_tz(tz)
    if isinstance(value, datetime):
        aware = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return aware.astimezone(target_tz).date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return "未知"
        # Pure YYYY-MM-DD date string is preserved; ISO datetime strings convert to target_tz.
        if len(text) == 10:
            try:
                return date.fromisoformat(text).isoformat()
            except ValueError:
                return text
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
            aware = parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)
            return aware.astimezone(target_tz).date().isoformat()
        except ValueError:
            return text
    return str(value or "未知")


def render_review_email(
    items: Iterable[Mapping],
    heatmap_link: str,
    review_date: Optional[date] = None,
    tz: Optional[tzinfo] = None,
) -> str:
    """用固定纯文本模板渲染当天的待复习题目（绝不经由 Agent 生成）。"""
    rows = list(items)
    target_tz = _target_tz(tz)
    today = (review_date or datetime.now(target_tz).date()).isoformat()
    lines = [
        f"早上好 👋 根据你的复习计划，今天有 {len(rows)} 道题到了复习时间（{today}）：",
        "",
    ]
    for number, item in enumerate(rows, 1):
        category = item.get("category") or "未分类"
        question = item.get("question_text") or "（题目内容缺失）"
        answer = item.get("reference_answer") or "（暂无参考答案）"
        last_answer = item.get("last_user_answer") or "（未记录）"
        lines.extend([
            f"{number}. [{category}] {question}",
            f"   · 你曾答错：{last_answer}",
            f"   · 参考答案：{answer}",
            f"   · 首次错误：{_format_date(item.get('first_wrong_at'), tz=target_tz)} · 已错 {item.get('wrong_count') or 1} 次",
            "",
        ])
    lines.extend([
        "────────────────────────",
        "💡 先凭记忆作答，再打开应用对照参考答案。",
        f"📊 查看你的热力图：{heatmap_link}",
    ])
    return "\n".join(lines)


def send_review_email(
    to_email: str,
    items: Iterable[Mapping],
    heatmap_link: Optional[str] = None,
    review_date: Optional[date] = None,
    tz: Optional[tzinfo] = None,
) -> bool:
    """发送固定复习邮件；缺少 SMTP 配置或发送失败时安全返回 False。"""
    host = os.getenv("SMTP_HOST")
    user = os.getenv("SMTP_USER")
    # SMTP_PASS 是历史配置名，保留兼容；文档统一使用 SMTP_PASSWORD。
    password = os.getenv("SMTP_PASSWORD") or os.getenv("SMTP_PASS")
    if not (to_email and host and user and password):
        return False

    try:
        port = int(os.getenv("SMTP_PORT", "465"))
    except ValueError:
        return False
    use_ssl = os.getenv("SMTP_USE_SSL", "1").strip().lower() not in {"0", "false", "no"}
    rows = list(items)
    base_url = (heatmap_link or os.getenv("APP_BASE_URL", "http://localhost:8000")).rstrip("/")
    target_tz = _target_tz(tz)
    day_label = (review_date or datetime.now(target_tz).date()).isoformat()
    message = MIMEText(
        render_review_email(rows, base_url, review_date=review_date, tz=target_tz),
        "plain",
        "utf-8",
    )
    message["Subject"] = f"【八股文复习】今天有 {len(rows)} 道错题待巩固（{day_label}）"
    message["From"] = user
    message["To"] = to_email

    try:
        if use_ssl:
            with smtplib.SMTP_SSL(host, port, timeout=30) as client:
                client.login(user, password)
                client.sendmail(user, [to_email], message.as_string())
        else:
            with smtplib.SMTP(host, port, timeout=30) as client:
                client.starttls()
                client.login(user, password)
                client.sendmail(user, [to_email], message.as_string())
    except (OSError, smtplib.SMTPException):
        return False
    return True
