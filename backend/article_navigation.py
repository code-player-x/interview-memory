"""Provide script-free navigation for the archived book template."""
from html import escape
from html.parser import HTMLParser
import re


class BookMenu(HTMLParser):
    def __init__(self):
        super().__init__()
        self.title = ""
        self.entries = []
        self.sidebar = None
        self.sidebar_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag == "div":
            if self.sidebar_depth:
                self.sidebar_depth += 1
            elif self.sidebar is None and "book-sidebar" in (dict(attrs).get("class") or "").split():
                self.sidebar = self.get_starttag_text()
                self.sidebar_depth = 1
        elif tag == "h1":
            attrs = dict(attrs)
            if attrs.get("id") == "title":
                self.title = attrs.get("data-id") or ""
        elif tag == "a" and self.sidebar_depth:
            attrs = dict(attrs)
            href = attrs.get("href") or ""
            if ("menu-item" in (attrs.get("class") or "").split()
                    and href.startswith("/articles/") and attrs.get("id")):
                self.entries.append((attrs["id"], href))

    def handle_endtag(self, tag):
        if tag == "div" and self.sidebar_depth:
            self.sidebar_depth -= 1


NAV_STYLE = """<style>
#archive-menu-switch,#archive-menu-switch + label {position:fixed;bottom:.5rem;left:.5rem;z-index:1000}
#archive-menu-switch {width:1px;height:1px;clip-path:inset(50%)}
#archive-menu-switch + label {cursor:pointer;background:white;color:#222;border:1px solid;padding:.25rem .6rem}
#archive-menu-switch:focus-visible + label {outline:2px solid currentColor}
#archive-menu-switch ~ .sidebar-toggle,#archive-menu-switch ~ .off-canvas-content .book-navbar {display:none}
@media(min-width:821px){
#archive-menu-switch:checked ~ .book-sidebar {display:none!important}
html body #archive-menu-switch:checked ~ .off-canvas-content {margin-left:0!important}
}
@media(max-width:820px){
#archive-menu-switch ~ .book-sidebar {display:none!important}
#archive-menu-switch:checked ~ .book-sidebar {display:block!important;transform:none!important}
}
</style>"""


def restore_navigation(text):
    if "book-sidebar" not in text or 'id="archive-menu-switch"' in text:
        return text
    menu = BookMenu()
    # The book template puts the sidebar and title before the full article.
    # Stop parsing once both are known, even when the body is very large.
    for offset in range(0, len(text), 4096):
        menu.feed(text[offset:offset + 4096])
        if menu.sidebar and not menu.sidebar_depth and menu.title:
            break
    if not menu.entries:
        return text
    toggle = ('<input type="checkbox" id="archive-menu-switch">'
              '<label for="archive-menu-switch">切换目录</label>')
    text = text.replace(menu.sidebar, NAV_STYLE + toggle + menu.sidebar, 1)
    names = {menu.title, menu.title + ".md", menu.title + ".html"}
    for index, (name, _) in enumerate(menu.entries):
        if menu.title and name in names:
            for slot, position, label in (("prePage", index - 1, "上一页"),
                                          ("nextPage", index + 1, "下一页")):
                if 0 <= position < len(menu.entries):
                    href = escape(menu.entries[position][1], quote=True)
                    pattern = rf"""(<div\b[^>]*\sid\s*=\s*["']{slot}["'][^>]*>)\s*(</div>)"""
                    text = re.sub(pattern,
                                  lambda m: f'{m[1]}<a href="{href}">{label}</a>{m[2]}',
                                  text, count=1, flags=re.IGNORECASE)
            break
    return text
