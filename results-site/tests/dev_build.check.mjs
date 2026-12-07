// The /dev copy of the site (tools/build_dev_site.py): every page loads without errors, reads only its own release's
// payload, says it is a development copy with a link to the main page, asks search engines not to index it, and carries
// no word the public pages may not carry and no fact of the release the site is built for. Every result is keyed: the
// public payload holds no method, and the explorer asks the keyed host for nothing but the release's keyed files.
//
// Two checks run only where their inputs are (the maintainer's refresh, never CI): DEV_PRIVATE_PATTERNS names a JSON
// file of patterns that no built file may match (names kept out of this repository, as in copy_lint), and DEV_KEY holds
// a key that must open methods from the real keyed host.
import { test, expect } from '@playwright/test';
import { readdirSync, readFileSync } from 'node:fs';
import { join, relative } from 'node:path';

const SITE = process.env.DEV_SITE;
const PAGES = readdirSync(SITE).filter((f) => f.endsWith('.html')).sort();
const RELEASES = readdirSync(join(SITE, 'data'), { withFileTypes: true }).filter((d) => d.isDirectory() && /^\d{4}-\d{2}[a-z]?$/.test(d.name)).map((d) => d.name);
const REL = RELEASES[0];

const FACTS = JSON.parse(readFileSync(join(SITE, 'data', REL, 'facts.json'), 'utf8'));
// what the release the site is built for says and this one does not: its counts, its name, its runs and budget steps
const BANNED = [/6,660|Release 2026-09|29 problem sets|29 published problem sets/]
  .concat(FACTS.repeats === 1 ? [/\brun twice\b|\bsecond runs?\b/] : [])
  .concat(FACTS.budget_step !== 2 ? [/twice the one before/] : []);
// a release is named by its year and month alone until it is published
const RELEASE_NUMBER = /Protocol\s+\d{4}-\d{2}|\b\d{4}-\d{2}\.\d+\b/;

// where the pages read the keyed files from, and the only files they may ask for there
const KEYED_BASE = readFileSync(join(SITE, 'explorer.html'), 'utf8').match(/window\.SRBF_KEYED_BASE = "([^"]+)"/)[1].replace(/\/?$/, '/');
const KEYED_HOST = new URL(KEYED_BASE).host;
const KEYED_FILE = (u) => u.startsWith(KEYED_BASE + REL + '/') && /^(sealed\.js|sealed\/[0-9a-f]{32}\.js)$/.test(u.slice((KEYED_BASE + REL + '/').length));
const V2 = '#results-explorer-v2';

function textFiles(dir) {
  return readdirSync(dir, { withFileTypes: true }).flatMap((d) => d.isDirectory() ? textFiles(join(dir, d.name))
    : /\.(html|js|json|ya?ml|css|svg|txt|md)$/.test(d.name) ? [join(dir, d.name)] : []);
}

function payload(file, name) {
  const m = readFileSync(join(SITE, 'data', REL, file), 'utf8').match(new RegExp('^window\\.' + name + ' = (.*);\\s*$', 's'));
  return JSON.parse(m[1]);
}

test('the copy holds one release, without its keyed files', () => {
  expect(RELEASES.length).toBe(1);
  const files = readdirSync(join(SITE, 'data', REL));
  expect(files).toContain('results.js');
  expect(files.filter((f) => /^sealed/.test(f))).toEqual([]);
  const dot = (dir) => readdirSync(dir, { withFileTypes: true }).flatMap((d) => d.name.startsWith('.') ? [relative(SITE, join(dir, d.name))] : d.isDirectory() ? dot(join(dir, d.name)) : []);
  expect(dot(SITE), 'no dotfile ships (a .gitignore names the keyed files)').toEqual([]);
});

test('the public payload holds no method: every result opens with a key', () => {
  const D = payload('results.js', 'RESULTS_V2');
  expect(D.methods).toEqual([]);
  expect(Object.keys(D.cells)).toEqual([]);
  expect(D.rungs).toEqual([]);
});

test('no built file names a release by its number', () => {
  const files = textFiles(SITE);
  expect(files.length).toBeGreaterThan(20);
  expect(files.filter((f) => RELEASE_NUMBER.test(readFileSync(f, 'utf8'))).map((f) => relative(SITE, f))).toEqual([]);
});

test('no built file matches a pattern kept out of this repository', () => {
  test.skip(!process.env.DEV_PRIVATE_PATTERNS, 'DEV_PRIVATE_PATTERNS: the maintainer\'s refresh only');
  const pats = Object.keys(JSON.parse(readFileSync(process.env.DEV_PRIVATE_PATTERNS, 'utf8')))
    .map((p) => p.startsWith('(?i)') ? new RegExp(p.slice(4), 'i') : new RegExp(p));
  expect(pats.length).toBeGreaterThan(0);
  const hits = textFiles(SITE).flatMap((f) => pats.filter((re) => re.test(readFileSync(f, 'utf8'))).map((re) => relative(SITE, f) + ' ' + re));
  expect(hits).toEqual([]);
});

test('the explorer asks the keyed host for nothing on load, and for the keyring alone when a key is entered', async ({ page }) => {
  const asked = [];
  await page.route((u) => u.host === KEYED_HOST, (route) => { asked.push(route.request().url()); return route.fulfill({ status: 404, body: '' }); });
  await page.goto('explorer.html?v=curves');
  await page.waitForLoadState('networkidle');
  expect(asked, 'a page load reads nothing keyed').toEqual([]);
  await page.locator(V2 + ' .v2addmopen').click();
  await page.locator(V2 + ' .v2addmkey').fill('not-the-key-at-all');
  await page.locator(V2 + ' [data-act="add-method-go"]').click();
  await expect(page.locator(V2 + ' .v2addmmsg')).toHaveText(/No method found/, { timeout: 20000 });
  expect(asked).toEqual([KEYED_BASE + REL + '/sealed.js']);
});

test('the key opens methods from the keyed host, which serves only the release\'s keyed files', async ({ page }) => {
  test.skip(!process.env.DEV_KEY, 'DEV_KEY: the maintainer\'s refresh only');
  test.setTimeout(180000);
  const asked = [];
  // what the page asks for (a redirect the host answers with is the host's, not the page's)
  page.on('request', (r) => { if (new URL(r.url()).host === KEYED_HOST && !r.redirectedFrom()) { asked.push(r.url()); } });
  // the key reaches the page from a stubbed address, so it is never an argument of a test call (or of its error log)
  await page.route('http://key.invalid/', (route) => route.fulfill({ status: 200, body: process.env.DEV_KEY, headers: { 'access-control-allow-origin': '*' } }));
  await page.goto('explorer.html?v=dist');   // the distributions of a keyed method come from its keyed files
  const methods = page.locator(V2 + ' .v2methods .v2meth');
  const before = await methods.count();
  await page.locator(V2 + ' .v2addmopen').click();
  await page.evaluate((sel) => fetch('http://key.invalid/').then((r) => r.text()).then((k) => {
    const el = document.querySelector(sel); el.value = k.trim(); el.dispatchEvent(new Event('input', { bubbles: true }));
  }), V2 + ' .v2addmkey');
  await page.locator(V2 + ' [data-act="add-method-go"]').click();
  // and leaves the page at once, so that no snapshot of a failure (error-context.md) can hold it
  await page.evaluate((sel) => { document.querySelector(sel).value = ''; }, V2 + ' .v2addmkey');
  await expect.poll(() => methods.count(), { timeout: 150000 }).toBeGreaterThan(before);
  await expect.poll(() => asked.filter((u) => /\/sealed\//.test(u)).length, { message: 'a keyed method\'s files are read', timeout: 60000 }).toBeGreaterThan(0);
  await page.waitForLoadState('networkidle');
  expect(asked[0]).toBe(KEYED_BASE + REL + '/sealed.js');
  expect(asked.filter((u) => !KEYED_FILE(u))).toEqual([]);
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
