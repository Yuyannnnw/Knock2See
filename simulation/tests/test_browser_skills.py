"""Opt-in browser test against a running server; needs Playwright and Chrome."""
import os
import unittest
from urllib.parse import urljoin


@unittest.skipUnless(os.environ.get("KNOCK2SEE_BROWSER_TEST") == "1", "requires live server and Chrome")
class BrowserSkillsTest(unittest.TestCase):
    def test_buttons_and_results(self):
        from playwright.sync_api import sync_playwright, expect
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=os.environ.get("CHROME_PATH", "/usr/bin/google-chrome"),
                                        headless=True, args=["--no-sandbox", "--disable-dev-shm-usage"])
            page = browser.new_page(viewport={"width": 1400, "height": 1100})
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(os.environ.get("KNOCK2SEE_TEST_URL", "http://127.0.0.1:8765"))
            expect(page.locator('[data-skill="pick"]')).to_be_enabled(timeout=90000)
            self.assertEqual(page.locator('[data-axis]').count(), 0)
            self.assertGreaterEqual(page.locator('#cup option').count(), 12)
            page.locator('#cup').select_option('browser:cup_0004')
            page.wait_for_function("state.selected_cup === 'browser:cup_0004' && state.status === 'running'")
            self.assertIn('cup_0004', page.evaluate('state.object'))
            for name in ("pick", "knock", "sort_glass"):
                page.locator(f'[data-skill="{name}"]').click()
                expect(page.locator('#skill-status')).to_contain_text(f"{name}: Succeeded", timeout=90000)
                result = page.locator('#skill-result').inner_text()
                self.assertIn('"success": true', result)
                if name == 'knock':
                    self.assertIn('"already_held": true', result)
                    expect(page.locator('#audio-status')).to_contain_text('Audio prediction:')
                    audio = page.evaluate('state.audio')
                    self.assertEqual(audio['status'], 'ok')
                    self.assertTrue(audio['clip_id'].startswith('glass/'))
                    self.assertEqual(len(audio['probabilities']), 4)
                    response = page.request.get(urljoin(page.url, '/api/audio/' + audio['audio_id']))
                    self.assertEqual(response.status, 200)
                    self.assertTrue(response.body().startswith(b'RIFF'))
                    self.assertEqual(page.request.get(urljoin(page.url, '/api/audio/unknown')).status, 404)
                    page.wait_for_function("document.getElementById('knock-audio').readyState >= 2")
            page.locator('#reset').click()
            page.wait_for_function("state.sim_time < 1 && state.gripper === 'open'")
            self.assertEqual(page.evaluate("state.selected_cup"), "browser:cup_0004")
            page.locator('[data-skill="knock"]').click()
            expect(page.locator('#skill-status')).to_contain_text('Running knock')
            expect(page.locator('[data-skill="pick"]')).to_be_disabled()
            expect(page.locator('#cup')).to_be_disabled()
            page.locator('#stop').click()
            expect(page.locator('#skill-status')).to_contain_text('Cancelled by stop')
            page.locator('#pause').click()
            page.wait_for_function("state.status === 'paused'")
            for cup_id in ('browser:cup_0007', 'browser:cup_0010', 'browser:cup_0001'):
                page.locator('#cup').select_option(cup_id)
                page.wait_for_function("id => state.selected_cup === id && state.status === 'paused'", arg=cup_id)
                self.assertIsNone(page.evaluate('state.skill_result'))
                self.assertIsNone(page.evaluate('state.audio'))
                self.assertEqual(page.evaluate('state.gripper'), 'open')
            page.locator('#pause').click()
            expect(page.locator('[data-skill="pick"]')).to_be_enabled()
            page.screenshot(path='/tmp/knock2see-browser-skills.png', full_page=True)
            self.assertEqual(errors, [])
            browser.close()
