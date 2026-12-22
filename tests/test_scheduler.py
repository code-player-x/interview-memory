from backend import models, scheduler


def test_scheduler_recovers_persisted_push_time_after_restart(cross_backend_db, monkeypatch):
    _engine, sessions = cross_backend_db
    monkeypatch.setattr(scheduler, "SessionLocal", sessions)

    # 未写入设置时安全回退到 09:00。
    assert scheduler._configured_push_time() == (9, 0)

    with sessions() as db:
        db.add(models.Settings(
            id=1,
            email="",
            push_time="08:30",
            ebbinghaus_steps="1,2,4,7,15,30,60",
        ))
        db.commit()
    assert scheduler._configured_push_time() == (8, 30)

    with sessions() as db:
        setting = db.query(models.Settings).one()
        setting.push_time = "not-a-time"
        db.commit()
    assert scheduler._configured_push_time() == (9, 0)
