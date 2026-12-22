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


def test_review_email_and_timeutil_use_zoneinfo_for_historical_dst_dates(monkeypatch):
    """P2-03: ZoneInfo preserves historical DST offsets across summer/winter and 23h/25h transitions."""
    from datetime import date, datetime, timedelta
    from zoneinfo import ZoneInfo
    from backend import timeutil

    ny = ZoneInfo("America/New_York")
    # 2026-05-11 04:30 UTC is 2026-05-11 00:30 EDT (UTC-4).
    # A frozen winter offset (EST, UTC-5) would misclassify it as 2026-05-10 23:30.
    summer_utc = datetime(2026, 5, 11, 4, 30, 0)
    body = emailer.render_review_email(
        [{"question_text": "DST 题", "first_wrong_at": summer_utc, "wrong_count": 1}],
        "http://localhost:8000",
        review_date=date(2026, 1, 15),
        tz=ny,
    )
    assert "（2026-01-15）" in body
    assert "首次错误：2026-05-11" in body

    # Env TZ=America/New_York without explicit tz arg must also resolve ZoneInfo (not fixed offset).
    monkeypatch.setenv("TZ", "America/New_York")
    monkeypatch.delenv("APP_TIMEZONE", raising=False)
    env_body = emailer.render_review_email(
        [{"question_text": "DST 题", "first_wrong_at": "2026-05-11T04:30:00Z", "wrong_count": 1}],
        "http://localhost:8000",
        review_date=date(2026, 1, 15),
    )
    assert "首次错误：2026-05-11" in env_body

    # 2026-03-08 (US spring forward) is a 23-hour local day; 2026-11-01 (US fall back) is 25 hours.
    spring_start, spring_end = timeutil.local_day_utc_bounds(date(2026, 3, 8), tz=ny)
    assert (spring_start, spring_end) == (datetime(2026, 3, 8, 5, 0), datetime(2026, 3, 9, 4, 0))
    assert spring_end - spring_start == timedelta(hours=23)

    fall_start, fall_end = timeutil.local_day_utc_bounds(date(2026, 11, 1), tz=ny)
    assert (fall_start, fall_end) == (datetime(2026, 11, 1, 4, 0), datetime(2026, 11, 2, 5, 0))
    assert fall_end - fall_start == timedelta(hours=25)

    may_start, may_end = timeutil.local_day_utc_bounds(date(2026, 5, 11), tz=ny)
    assert may_start <= summer_utc < may_end


def test_scheduler_and_email_share_consistent_timezone_for_custom_now(tmp_path, monkeypatch):
    """P2-06: Custom aware now in UTC vs Asia/Shanghai keeps delivery_day and rendered email dates consistent."""
    from datetime import datetime, timezone
    from zoneinfo import ZoneInfo
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from backend import models, scheduler
    from backend.db import Base
    from backend.scheduler_models import DailyReviewDelivery

    shanghai = ZoneInfo("Asia/Shanghai")
    # 2026-11-17 16:30 UTC == 2026-11-18 00:30 Asia/Shanghai
    utc_instant = datetime(2026, 11, 17, 16, 30, 0, tzinfo=timezone.utc)
    shanghai_instant = utc_instant.astimezone(shanghai)
    naive_utc_wrong = datetime(2026, 11, 17, 16, 30, 0)

    monkeypatch.setenv("TZ", "Asia/Shanghai")
    monkeypatch.delenv("APP_TIMEZONE", raising=False)

    # Pure YYYY-MM-DD stays verbatim; ISO datetime converts to target timezone.
    assert emailer._format_date("2026-11-17", tz=shanghai) == "2026-11-17"
    assert emailer._format_date("2026-11-17T16:30:00Z", tz=timezone.utc) == "2026-11-17"
    assert emailer._format_date("2026-11-17T16:30:00Z", tz=shanghai) == "2026-11-18"

    for label, now_arg, expected_day in [
        ("utc", utc_instant, "2026-11-17"),
        ("shanghai", shanghai_instant, "2026-11-18"),
    ]:
        engine = create_engine("sqlite:///" + (tmp_path / f"tz_{label}.db").as_posix())
        Base.metadata.create_all(engine)
        sessions = sessionmaker(bind=engine)
        try:
            with sessions() as db:
                db.add(models.Settings(id=1, email="reader@example.com", push_time="00:00", app_base_url="http://localhost:8000"))
                q = models.Question(category="网络", question_text="跨时区题", reference_answer="答案")
                db.add(q)
                db.flush()
                db.add(models.WrongBook(
                    question_id=q.id, first_wrong_at=naive_utc_wrong,
                    wrong_count=1, last_user_answer="错答", mastery="learning",
                ))
                db.add(models.ReviewSchedule(
                    question_id=q.id, stage=1, status="pending",
                    next_review_at=datetime(2026, 11, 17, 0, 0, 0), review_count=0,
                ))
                db.commit()

            rendered_bodies = []

            def fake_send(_to, items, base_url, review_date, tz):
                rendered_bodies.append(
                    emailer.render_review_email(items, base_url, review_date=review_date, tz=tz)
                )
                return True

            monkeypatch.setattr(scheduler, "SessionLocal", sessions)
            monkeypatch.setattr(scheduler, "_smtp_configured", lambda: True)
            monkeypatch.setattr(scheduler, "send_review_email", fake_send)

            assert scheduler.run_daily_review(respect_schedule=False, now=now_arg) == 1
            assert len(rendered_bodies) == 1
            assert f"（{expected_day}）" in rendered_bodies[0]
            assert f"首次错误：{expected_day}" in rendered_bodies[0]
            with sessions() as db:
                delivery = db.query(DailyReviewDelivery).one()
                assert delivery.delivery_day.isoformat() == expected_day
        finally:
            engine.dispose()


@pytest.mark.parametrize("mode", ["app_timezone_env", "explicit_tz_param"])
def test_same_utc_instant_with_different_offsets_deduplicates_under_business_timezone(
    cross_backend_db, monkeypatch, mode
):
    """P2-05: Same UTC instant passed with UTC vs +08:00 deduplicates under configured business timezone."""
    from datetime import datetime, timedelta, timezone
    from zoneinfo import ZoneInfo
    from backend import models, scheduler
    from backend.scheduler_models import DailyReviewDelivery

    _engine, sessions = cross_backend_db
    shanghai = ZoneInfo("Asia/Shanghai")
    utc_now = datetime(2026, 11, 17, 16, 30, tzinfo=timezone.utc)
    offset_now = datetime(2026, 11, 18, 0, 30, tzinfo=timezone(timedelta(hours=8)))
    assert utc_now == offset_now

    if mode == "app_timezone_env":
        monkeypatch.setenv("APP_TIMEZONE", "Asia/Shanghai")
        monkeypatch.setenv("TZ", "UTC")
        tz_kwargs = {}
    else:
        monkeypatch.delenv("APP_TIMEZONE", raising=False)
        monkeypatch.setenv("TZ", "UTC")
        tz_kwargs = {"tz": shanghai}

    with sessions() as db:
        db.add(models.Settings(
            id=1,
            email="reader@example.com",
            push_time="00:00",
            app_base_url="http://localhost:8000",
        ))
        q = models.Question(category="网络", question_text="业务时区去重题", reference_answer="答案")
        db.add(q)
        db.flush()
        db.add(models.WrongBook(
            question_id=q.id,
            first_wrong_at=datetime(2026, 11, 17, 16, 30, 0),
            wrong_count=1,
            last_user_answer="错答",
            mastery="learning",
        ))
        db.add(models.ReviewSchedule(
            question_id=q.id,
            stage=1,
            status="pending",
            next_review_at=datetime(2026, 11, 17, 0, 0, 0),
            review_count=0,
        ))
        db.commit()

    rendered_bodies = []

    def fake_send(_to, items, base_url, review_date, tz):
        rendered_bodies.append(
            emailer.render_review_email(items, base_url, review_date=review_date, tz=tz)
        )
        return True

    monkeypatch.setattr(scheduler, "SessionLocal", sessions)
    monkeypatch.setattr(scheduler, "_smtp_configured", lambda: True)
    monkeypatch.setattr(scheduler, "send_review_email", fake_send)

    assert scheduler.run_daily_review(respect_schedule=False, now=utc_now, **tz_kwargs) == 1
    assert scheduler.run_daily_review(respect_schedule=False, now=offset_now, **tz_kwargs) == 0

    assert len(rendered_bodies) == 1
    assert "（2026-11-18）" in rendered_bodies[0]
    assert "首次错误：2026-11-18" in rendered_bodies[0]

    with sessions() as db:
        deliveries = db.query(DailyReviewDelivery).all()
        assert len(deliveries) == 1
        assert deliveries[0].delivery_day.isoformat() == "2026-11-18"

