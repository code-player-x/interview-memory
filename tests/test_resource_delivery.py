"""Isolated resource rendering with synthetic HTML and a local SDK stub."""
import sys
from types import SimpleNamespace

import pytest

from backend import article_navigation, storage


@pytest.mark.parametrize("region,endpoint,requested,base", [
    ("", "", None, "https://demo.s3.us-east-2.amazonaws.com"),
    ("auto", "", None, "https://demo.s3.us-east-2.amazonaws.com"),
    ("eu-west-1", "", "eu-west-1", "https://demo.s3.eu-west-1.amazonaws.com"),
    ("", "https://store.example/", "auto", "https://store.example/demo"),
])
def test_image_url_uses_resolved_client_region(monkeypatch, region, endpoint, requested, base):
    def client(service, **options):
        assert service == "s3"
        assert options["region_name"] == requested
        return SimpleNamespace(meta=SimpleNamespace(region_name=requested or "us-east-2"))

    monkeypatch.setitem(sys.modules, "boto3", SimpleNamespace(client=client))
    monkeypatch.setenv("S3_REGION", region)
    monkeypatch.setenv("S3_ENDPOINT", endpoint)
    monkeypatch.setenv("S3_BUCKET", "demo")
    monkeypatch.setenv("S3_ACCESS_KEY", "fake")
    monkeypatch.setenv("S3_SECRET_KEY", "fake")
    monkeypatch.delenv("S3_PUBLIC_URL", raising=False)
    assert storage.S3StorageBackend().url_for("demo.png") == base + "/demo.png"


def test_navigation_uses_only_sidebar_links_and_skips_long_body(monkeypatch):
    page = """<div id='nav' class='book-sidebar expanded'>
      <div><a class='menu-item' id='first' href='/articles/first?a=1&amp;b=2'>One</a></div>
      <a class='menu-item' id='last.md' href='/articles/last'>Two</a>
    </div><h1 id='title' data-id='last'>Two</h1>
    <a class='menu-item' id='other' href='/articles/other'>Other</a>"""
    body = "<p>body</p>" * 5000
    page += body + """<div class="nav" id='prePage'> </div><div id="nextPage"></div>"""
    chunks = []
    feed = article_navigation.BookMenu.feed

    def record_feed(parser, data):
        chunks.append(len(data))
        feed(parser, data)

    monkeypatch.setattr(article_navigation.BookMenu, "feed", record_feed)
    result = article_navigation.restore_navigation(page)
    assert sum(chunks) < len(body)
    assert body in result
    assert '<a href="/articles/first?a=1&amp;b=2">上一页</a>' in result
    assert '<div id="nextPage"></div>' in result
    assert article_navigation.restore_navigation(result) == result


def test_navigation_accepts_split_tags_and_keeps_existing_page_links():
    page = "<div class=\"book-sidebar\">" + " " * 4050 + """
      <a class="menu-item" id="a" href="/articles/a">A</a>
      <a class="menu-item" id="b" href="/articles/b">B</a>
      <a class="menu-item" id="c" href="/articles/c">C</a>
    </div><h1 id="title" data-id="b">B</h1>
    <div id="prePage"><a href="/articles/manual">Manual</a></div>
    <div id="nextPage"></div>"""
    result = article_navigation.restore_navigation(page)
    assert '<a href="/articles/manual">Manual</a>' in result
    assert '<a href="/articles/c">下一页</a>' in result
    assert result.count('id="archive-menu-switch"') == 1
