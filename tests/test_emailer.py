"""固定复习邮件的模板与无配置降级测试。"""
from backend import emailer
import pytest


def test_render_review_email_contains_question_and_reference_answer():
    body = emailer.render_review_email(
        [{
            "category": "并发",
            "question_text": "volatile 的作用？",
            "reference_answer": "保证可见性与有序性",
            "last_user_answer": "不会",
            "first_wrong_at": "2026-09-19",
            "wrong_count": 2,
        }],
        "http://localhost:8000/",
    )
    assert "volatile" in body
    assert "保证可见性与有序性" in body
    assert "http://localhost:8000/" in body


def test_send_review_email_without_smtp_configuration_is_safe(monkeypatch):
    for key in ("SMTP_HOST", "SMTP_USER", "SMTP_PASSWORD", "SMTP_PASS"):
        monkeypatch.delenv(key, raising=False)
    assert emailer.send_review_email("reader@example.com", []) is False


@pytest.mark.parametrize("use_ssl", ["1", "0"])
def test_smtp_uses_bounded_network_timeout(monkeypatch, use_ssl):
    monkeypatch.setenv("SMTP_HOST", "smtp.invalid")
    monkeypatch.setenv("SMTP_USER", "test@example.com")
    monkeypatch.setenv("SMTP_PASSWORD", "test-only-placeholder")
    monkeypatch.setenv("SMTP_USE_SSL", use_ssl)
    opened = []

    class FakeSMTP:
        def __init__(self, host, port, *, timeout):
            opened.append((host, timeout))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def login(self, *args):
            pass

        def starttls(self):
            pass

        def sendmail(self, *args):
            pass

    monkeypatch.setattr(emailer.smtplib, "SMTP_SSL", FakeSMTP)
    monkeypatch.setattr(emailer.smtplib, "SMTP", FakeSMTP)
    assert emailer.send_review_email("reader@example.com", []) is True
    assert opened == [("smtp.invalid", 30)]


def test_review_email_uses_explicit_review_date_and_converts_utc_wrong_time(monkeypatch):
    from datetime import date, datetime, timezone

    review_day = date(2026, 11, 18)
    utc_wrong = datetime(2026, 11, 17, 16, 30, 0)  # naive UTC
    expected_local_day = utc_wrong.replace(tzinfo=timezone.utc).astimezone().date().isoformat()
    body = emailer.render_review_email(
        [{
            "category": "网络",
            "question_text": "TCP 三次握手？",
            "reference_answer": "SYN, SYN-ACK, ACK",
            "last_user_answer": "两次",
            "first_wrong_at": utc_wrong,
            "wrong_count": 3,
        }],
        "http://localhost:8000/",
        review_date=review_day,
    )
    assert "2026-11-18" in body
    assert "根据你的复习计划" in body
    assert f"首次错误：{expected_local_day}" in body

    captured = []

    class CaptureSMTP:
        def __init__(self, host, port, *, timeout):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def login(self, *args):
            pass

        def sendmail(self, sender, recipients, msg):
            captured.append(msg)

    monkeypatch.setenv("SMTP_HOST", "smtp.invalid")
    monkeypatch.setenv("SMTP_USER", "test@example.com")
    monkeypatch.setenv("SMTP_PASSWORD", "test-only-placeholder")
    monkeypatch.setenv("SMTP_USE_SSL", "1")
    monkeypatch.setattr(emailer.smtplib, "SMTP_SSL", CaptureSMTP)
    assert emailer.send_review_email("reader@example.com", [{"question_text": "Q"}], "http://localhost:8000", review_day)
    from email import message_from_string
    from email.header import decode_header
    parsed = message_from_string(captured[0])
    decoded_subject = "".join(
        part.decode(enc or "utf-8") if isinstance(part, bytes) else part
        for part, enc in decode_header(parsed["Subject"])
    )
    assert "2026-11-18" in decoded_subject


def test_review_email_uses_consistent_explicit_timezone_across_midnight():
    from datetime import date, datetime, timedelta, timezone

    # 2026-11-17 16:10 UTC is 2026-11-17 in UTC, but 2026-11-18 00:10 in Asia/Shanghai (+08:00).
    utc_wrong = datetime(2026, 11, 17, 16, 10, 0)
    shanghai = timezone(timedelta(hours=8))

    utc_body = emailer.render_review_email(
        [{"question_text": "Q", "first_wrong_at": utc_wrong, "wrong_count": 1}],
        "http://localhost:8000",
        review_date=date(2026, 11, 17),
        tz=timezone.utc,
    )
    assert "（2026-11-17）" in utc_body
    assert "首次错误：2026-11-17" in utc_body

    sh_body = emailer.render_review_email(
        [{"question_text": "Q", "first_wrong_at": "2026-11-17T16:10:00+00:00", "wrong_count": 1}],
        "http://localhost:8000",
        review_date=date(2026, 11, 18),
        tz=shanghai,
    )
    assert "（2026-11-18）" in sh_body
    assert "首次错误：2026-11-18" in sh_body
