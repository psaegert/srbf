// The /dev copy of the site (tools/build_dev_site.py): every page loads without errors, reads only its own release's
// payload, says it is a development copy with a link to the main page, asks search engines not to index it, and carries
// no word the public pages may not carry and no fact of the release the site is built for.
import { test, expect } from '@playwright/test';
import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';

const SITE = process.env.DEV_SITE;
const PAGES = readdirSync(SITE).filter((f) => f.endsWith('.html')).sort();
const RELEASES = readdirSync(join(SITE, 'data'), { withFileTypes: true }).filter((d) => d.isDirectory() && /^\d{4}-\d{2}[a-z]?$/.test(d.name)).map((d) => d.name);

const FACTS = JSON.parse(readFileSync(join(SITE, 'data', RELEASES[0], 'facts.json'), 'utf8'));
// what the release the site is built for says and this one does not: its counts, its name, its runs and budget steps
const BANNED = [/6,660|Release 2026-09|29 problem sets|29 published problem sets/]
  .concat(FACTS.repeats === 1 ? [/\brun twice\b|\bsecond runs?\b/] : [])
  .concat(FACTS.budget_step !== 2 ? [/twice the one before/] : []);

test('the copy holds one release, without its keyed files', () => {
  expect(RELEASES.length).toBe(1);
  const files = readdirSync(join(SITE, 'data', RELEASES[0]));
  expect(files).toContain('results.js');
  expect(files.filter((f) => /^sealed/.test(f))).toEqual([]);
});

for (const name of PAGES) {
  test(`${name}: loads without errors, marked as the development copy`, async ({ page }) => {
    const errors = [], data = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => { if (m.type() === 'error') { errors.push(m.text()); } });
    page.on('request', (r) => { const u = new URL(r.url()); if (u.host === 'localhost:8124' && u.pathname.startsWith('/data/')) { data.push(u.pathname); } });
    await page.goto(name);
    await page.waitForLoadState('networkidle');
    expect(errors).toEqual([]);
    expect(data.filter((p) => !p.startsWith('/data/' + RELEASES[0] + '/') && /^\/data\/\d{4}-\d{2}[a-z]?\//.test(p))).toEqual([]);
    await expect(page.locator('meta[name="robots"]')).toHaveAttribute('content', /noindex/);
    await expect(page.locator('.dev-notice a[href="../"]')).toBeVisible();
    expect(await page.content()).not.toMatch(/private|sealed|decrypt|password/i);
    if (name === 'explorer.html') { expect(data).toContain('/data/' + RELEASES[0] + '/results.js'); }   // the filter above sees requests
    const text = await page.locator('body').innerText();
    for (const re of BANNED) { expect(text).not.toMatch(re); }
  });
}
