"""A browser check of the review screen. It runs when Playwright and its Chromium are installed."""

import os
import threading

import pytest

from sleepcopilot.server import serve

from .test_review import make_session

sync_api = pytest.importorskip("playwright.sync_api")


@pytest.fixture
def page(night, tmp_path):
    s = make_session(night, tmp_path)
    srv = serve(s, "tok")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    with sync_api.sync_playwright() as p:
        try:
            browser = p.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH"))
        except Exception as e:  # no browser installed here
            pytest.skip(f"Chromium is not available: {e}")
        pg = browser.new_page(viewport={"width": 1280, "height": 800})
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto(f"http://127.0.0.1:{srv.server_address[1]}/?t=tok")
        pg.wait_for_selector("#epoch-title:has-text('Epoch 6')")
        yield pg, s
        assert not errors
        browser.close()
    srv.shutdown()


def test_keyboard_review_then_sign_and_export(page):
    pg, s = page
    assert "0 of 3 flagged epochs reviewed" in pg.inner_text("#progress")
    pg.keyboard.press("1")  # epoch 6 is N1, then the screen moves to the next open epoch
    pg.wait_for_selector("#epoch-title:has-text('Epoch 7')")
    pg.keyboard.press("Enter")  # accept the consensus
    pg.wait_for_selector("#epoch-title:has-text('Epoch 8')")
    pg.click("#stages [data-stage='N2']")
    pg.wait_for_selector("#sign:not([hidden])")
    assert s.decisions[5]["stage"] == "N1" and set(s.decisions) == {5, 6, 7}
    pg.fill("#reviewer", "AB")
    pg.click("#sign-form button")
    pg.wait_for_selector("#done:not([hidden])")
    assert s.signed and "Signed by AB" in pg.inner_text("#done")


def test_overview_click_moves_to_that_epoch(page):
    pg, _ = page
    box = pg.locator("#night").bounding_box()
    gutter = 104
    x = box["x"] + gutter + (box["width"] - gutter) * (15.5 / 20)
    pg.mouse.click(x, box["y"] + 20)
    pg.wait_for_selector("#epoch-title:has-text('Epoch 16')")
    pg.keyboard.press("ArrowRight")
    pg.wait_for_selector("#epoch-title:has-text('Epoch 17')")
    pg.keyboard.press("j")  # wraps to the first flagged epoch
    pg.wait_for_selector("#epoch-title:has-text('Epoch 6')")
