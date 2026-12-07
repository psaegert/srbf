// The 2026-09 release explorer (explorer_v2.js) and the release switch. Same philosophy as site.spec.mjs:
// content renders, transitions land, no console errors, no horizontal overflow. Every view, the metric registry,
// the lazily loaded histograms and paired contrasts, deep links, popovers, colours.
import { test, expect } from '@playwright/test';
import { readFileSync } from 'node:fs';
import { createHmac } from 'node:crypto';

function collectErrors(page) {
  const errors = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  page.on('console', (msg) => { if (msg.type() === 'error') { errors.push(msg.text()); } });
  return errors;
}
const V2 = '#results-explorer-v2';
// every metric is chosen through the same picker: open the control, click the entry
// the explorer computes the intervals of rate averages in idle time and draws again once they are in: a test that
// reads or taps a drawing waits for that, so it sees the page at rest
async function pick(page, trigger, key) {
  await trigger.click();
  await expect(page.locator('.v2picker')).toBeVisible();
  await page.locator(`.v2picker .v2pickitem[data-k="${key}"]`).click();
  await expect(page.locator('.v2picker')).toHaveCount(0);
}
const VIEWS = ['curves', 'years', 'table', 'matrix', 'dist', 'corr', 'ranks', 'paired'];
// the metric floor: the 20 metrics every release carries (those of the site's first release, under schema-2 keys)
const LEGACY_METRICS = ['numeric_recovery_val', 'expr_length_ratio', 'log10_fvu_val', 'log10_fvu_fit', 'numeric_recovery_fit', 'success',
  'skeleton_match_raw', 'f1_score', 'precision_score', 'recall_score', 'edit_distance_norm', 'zss_edit_distance', 'expr_length_ratio_abserr',
  'predicted_skeleton_prefix_length', 'skeleton_length', 'n_constants_ratio', 'n_constants_delta', 'total_nestedness_delta', 'predicted_log_prob',
  'predicted_score'];   // fit_time is NOT here: the first release published an as-run wall clock, this one publishes none

test('the explorer\'s page opens on the explorer and renders its curves', async ({ page }) => {
  const errors = collectErrors(page);
  await page.goto('/explorer.html');
  await expect(page.locator(V2)).toBeVisible();
  await expect(page.locator(V2 + ' svg.v2chart').first()).toBeVisible();
  await expect(page.locator('#release-switch')).toHaveCount(0);   // one release: nothing to switch
  expect(errors).toEqual([]);
});

test('a ladder that cannot go further ends in a square; every other point is a circle', async ({ page }) => {
  // E2E is reported at its default settings, which stop at 256 candidates per bag (summary.ladder: "declared")
  const errors = collectErrors(page);
  await page.goto('/explorer.html?release=2026-09&v=curves');
  await expect(page.locator(V2 + ' svg.v2chart').first()).toBeVisible();
  const squares = page.locator(V2 + ' svg.v2chart rect.v2end');
  await expect(squares.first()).toBeAttached();
  const tips = await squares.locator('title').allTextContents();
  expect(tips.length).toBeGreaterThan(0);
  for (const t of tips) { expect(t).toMatch(/^E2E[^@]* (at budget|@) 256\b/); expect(t).toContain('default settings'); expect(t).not.toContain('..'); }
  const e2eCircles = await page.locator(V2 + ' svg.v2chart circle title').evaluateAll((ts) => ts.map((t) => t.textContent).filter((t) => /^E2E[^@]* (at budget|@) 256\b/.test(t)));
  expect(e2eCircles).toEqual([]);
  await expect(page.locator(V2 + ' .v2endnote')).toBeVisible();
  expect(errors).toEqual([]);
});

test('the metric registry carries its floor and the headline metrics', async ({ page }) => {
  await page.goto('/explorer.html');
  const keys = await page.evaluate(() => window.RESULTS_V2.metrics.map((m) => m.key));
  for (const k of LEGACY_METRICS.concat(['symbolic_recovery', 'mdl_ratio', 'r2_val'])) { expect(keys, k).toContain(k); }
  expect(keys.length).toBeGreaterThanOrEqual(24);
  const count = await page.evaluate(() => document.querySelectorAll('#results-explorer-v2 .v2metric').length);
  expect(count).toBe(keys.length);
});

for (const view of VIEWS) {
  test(`the ${view} view renders from a deep link without errors or overflow`, async ({ page }) => {
    const errors = collectErrors(page);
    await page.goto(`/explorer.html?release=2026-09&v=${view}&f=log10_fvu_val&r=32`);
    await expect(page.locator(V2 + ' .v2tab.active')).toHaveAttribute('data-view', view);
    const content = page.locator(V2 + ' .v2view svg.v2chart, ' + V2 + ' .v2view table');
    await expect(content.first()).toBeVisible({ timeout: 15000 });
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    expect(overflow).toBeLessThanOrEqual(0);
    expect(errors).toEqual([]);
  });
}

test('pooled medians load their histograms on demand', async ({ page }) => {
  const errors = collectErrors(page);
  await page.goto('/explorer.html?release=2026-09&v=table&p=log10_fvu_val,mdl_ratio&s=median');
  await expect(page.locator(V2 + ' table')).toBeVisible();
  await expect.poll(async () => page.evaluate(() => Object.keys((window.RESULTS_V2_HIST || {})['2026-09'] || {}).length), { timeout: 15000 }).toBeGreaterThanOrEqual(2);
  await expect.poll(async () => (await page.locator(V2 + ' table tbody td').allTextContents()).filter((t) => /^-?\d/.test(t.trim())).length, { timeout: 15000 }).toBeGreaterThan(0);
  expect(errors).toEqual([]);
});

test('the paired view loads its contrasts and shows a baseline selector', async ({ page }) => {
  const errors = collectErrors(page);
  await page.goto('/explorer.html?release=2026-09&v=paired&p=numeric_recovery_val');
  await expect(page.locator(V2 + ' select.v2base')).toBeVisible({ timeout: 15000 });
  await expect.poll(async () => page.evaluate(() => Object.keys(((window.RESULTS_V2_PAIRCELLS || {})['2026-09'] || {}).numeric_recovery_val || {}).length), { timeout: 15000 }).toBeGreaterThanOrEqual(1);
  await expect(page.locator(V2 + ' .v2view svg.v2chart').first()).toBeVisible();
  expect(errors).toEqual([]);
});

test('catalog and method controls change the pooled charts', async ({ page }) => {
  const errors = collectErrors(page);
  await page.goto('/explorer.html?release=2026-09&v=curves');
  const count = page.locator(V2 + ' .v2catcount');
  const before = await count.textContent();
  await page.locator(V2 + ' button[data-act="phys"]').click();
  await expect(count).not.toHaveText(before);
  await page.locator(V2 + ' button[data-act="none"]').click();
  await expect(page.locator(V2 + ' svg.v2chart').first()).toContainText('no problem set selected');
  await page.locator(V2 + ' button[data-act="all"]').click();
  await expect(count).toHaveText(before);
  expect(errors).toEqual([]);
});

test('the view state round-trips through the URL', async ({ page }) => {
  await page.goto('/explorer.html?release=2026-09&v=matrix&f=mdl_ratio&r=16&c=phys&s=mean&pool=own&thin=1&ci=0');   // pool= and thin= are old links: read, ignored
  await expect(page.locator(V2 + ' .v2tab.active')).toHaveAttribute('data-view', 'matrix');
  await expect(page.locator(V2 + ' .v2focus')).toHaveAttribute('data-k', 'mdl_ratio');
  await expect(page.locator(V2 + ' select.v2rung')).toHaveValue('16');
  await expect(page.locator(V2 + ' input[name="v2stat"][value="mean"]')).toBeChecked();
  await expect(page.locator(V2 + ' input[name="v2pool"]')).toHaveCount(0);
  await expect(page.locator(V2 + ' .v2thin')).toHaveCount(0);
  await expect(page.locator(V2 + ' .v2band')).not.toBeChecked();   // the legacy ci=0 link still means "no interval"
  await expect(page.locator(V2 + ' .v2catcount')).toContainText('8 of');
  await page.locator(V2 + ' .v2tab[data-view="table"]').click();
  expect(page.url()).toContain('v=table');
});

test('terms and metric help open a floating explanation', async ({ page }) => {
  await page.goto('/explorer.html?release=2026-09&v=table');
  await page.locator(V2 + ' .v2metrics .v2help').first().click();
  await expect(page.locator('.v2pop')).toBeVisible();
  await expect(page.locator('.v2pop')).toContainText('The share of problems');
  await page.keyboard.press('Escape');
  await expect(page.locator('.v2pop')).toHaveCount(0);
  await page.locator(V2 + ' .v2view .v2term[data-term="complete"]').first().click();
  await expect(page.locator('.v2pop')).toContainText('every problem of the problem sets you selected');
});

// A published time is a CALIBRATED time. Seconds measured wherever a unit happened to run are not comparable
// between methods, so the release must not carry them and no chart may draw them.
const hasRefTiming = (page) => page.evaluate(() => Object.keys(window.RESULTS_V2.timing || {})
  .some((k) => Object.keys(window.RESULTS_V2.timing[k]).length));

// A chart on the time axis says so at every width: the visible label shortens to "time (s)" on a narrow screen, so
// the calibration itself is asserted on the aria-label, which is width-independent.
async function calibrated(chart) {
  await expect(chart).toContainText(/time (per problem )?\(s/);
  await expect(chart).toHaveAttribute('aria-label', /timed on one workstation/);
}

test('a time axis needs one calibrated method, and an uncalibrated one costs only its own points', async ({ page }) => {
  await page.goto('/explorer.html');
  const axis = page.locator(V2 + ' .v2plot .v2xsel').first();
  if (!await hasRefTiming(page)) {
    await expect(axis).toHaveAttribute('data-k', 'rung');                 // the budget, never an uncalibrated time
    await expect(page.locator(V2 + ' .v2view svg.v2chart').first()).not.toContainText(/time (per problem )?\(s/);
    await axis.click();
    await expect(page.locator('.v2pickitem[data-k="time"]')).toBeDisabled();
    await page.keyboard.press('Escape');
  } else {
    await expect(axis).toHaveAttribute('data-k', 'time');
    await calibrated(page.locator(V2 + ' .v2view svg.v2chart').first());
  }
  // whatever the state, nothing anywhere may say a time was measured "as run"
  expect(await page.content()).not.toContain('as run');
  // the headline on the home page follows the same rule
  const timed = await hasRefTiming(page);
  await page.goto('/');
  const head = page.locator('#results-headline-v2 svg.v2chart').first();
  await expect(head).toBeVisible();
  if (timed) { await calibrated(head); } else { await expect(page.locator('#results-headline-v2')).not.toContainText(/time (per problem )?\(s/); }
  expect(await page.content()).not.toContain('as run');
});

test('a curve walks its method\'s budgets in order, also on the time axis', async ({ page }) => {
  // On the time axis a larger budget can be timed faster than a smaller one (PySR at 1 and 2 iterations: 2.58 and 2.03 s
  // per problem on the reference machine). The line walks the method's ladder in budget order, never re-sorted by time:
  // sorted by time, PySR's first point was joined after its 8-iteration point and the curve dipped.
  await page.goto('/');
  const head = page.locator('#results-headline-v2 svg.v2chart').first();
  await expect(head).toBeVisible();
  const series = await head.evaluate((svg) => [...svg.querySelectorAll('polyline')].map((pl) => {
    const col = pl.getAttribute('stroke');
    const verts = pl.getAttribute('points').trim().split(/\s+/).map((q) => q.split(',').map(Number));
    const dots = [...svg.querySelectorAll('circle, rect.v2end')].filter((c) => c.getAttribute('stroke') === col).map((c) => {
      const m = (c.querySelector('title') || { textContent: '' }).textContent.match(/ at budget (\d+)/);
      const sq = c.tagName === 'rect';   // a ladder's declared end: a 6 px square centred on the point
      return { x: sq ? +c.getAttribute('x') + 3 : +c.getAttribute('cx'), y: sq ? +c.getAttribute('y') + 3 : +c.getAttribute('cy'), b: m ? +m[1] : NaN };
    });
    return { col, verts, dots };
  }));
  expect(series.length).toBeGreaterThan(1);
  for (const sr of series) {
    const budgets = sr.dots.map((d) => d.b);
    expect(budgets.every((b) => Number.isFinite(b)), `every point names its budget (${sr.col})`).toBe(true);
    expect(budgets.every((b, i) => i === 0 || b > budgets[i - 1]), `points in budget order (${sr.col}): ${budgets.join(', ')}`).toBe(true);
    expect(sr.verts.length).toBe(sr.dots.length);
    sr.verts.forEach(([x, y], i) => { expect(Math.abs(x - sr.dots[i].x) + Math.abs(y - sr.dots[i].y)).toBeLessThan(0.2); });
  }
});

test('the release publishes no as-run wall clock', async ({ page }) => {
  await page.goto('/explorer.html');
  const banned = await page.evaluate(() => {
    const D = window.RESULTS_V2, ban = ['fit_time', 'generation_time'], hits = [];
    for (const k of ban) {
      if ((D.metrics || []).some((m) => m.key === k)) { hits.push('registry:' + k); }
      if ((D.paired_keys || []).includes(k)) { hits.push('paired_keys:' + k); }
      for (const m of Object.keys(D.cells || {})) {
        for (const c of Object.keys(D.cells[m])) {
          for (const r of Object.keys(D.cells[m][c])) {
            const cell = D.cells[m][c][r];
            if ((cell.m && k in cell.m) || (cell.r && k in cell.r)) { hits.push('cell:' + k); }
          }
        }
      }
    }
    return [...new Set(hits)];
  });
  expect(banned, 'the payload carries an as-run wall-clock metric').toEqual([]);
});

test('the budget axis names itself and is offered beside time', async ({ page }) => {
  const errors = collectErrors(page);
  await page.goto('/explorer.html?release=2026-09&v=curves');
  await pick(page, page.locator(V2 + ' .v2plot .v2xsel').first(), 'rung');
  await expect(page.locator(V2 + ' .v2view svg.v2chart').first()).toContainText('budget');
  // a method whose budget is not a candidate count has no position on this axis and is named instead of dropped silently
  const seconds = await page.evaluate(() => (window.RESULTS_V2.methods || []).filter((m) => (m.budget || 'candidates') !== 'candidates' && window.RESULTS_V2.cells[m.key] && Object.keys(window.RESULTS_V2.cells[m.key]).length).map((m) => m.label));
  for (const label of seconds) { await expect(page.locator(V2 + ' .v2view')).toContainText(label); }
  if (await hasRefTiming(page)) {
    await pick(page, page.locator(V2 + ' .v2plot .v2xsel').first(), 'time');
    await calibrated(page.locator(V2 + ' .v2view svg.v2chart').first());
  }
  expect(errors).toEqual([]);
});

test('the home page holds the headline\'s two fixed charts, and the explorer its own page', async ({ page }) => {
  const errors = collectErrors(page);
  await page.goto('/');
  const head = page.locator('#results-headline-v2');
  await expect(head).toBeVisible();
  await expect(head.locator('.v2hltitle')).toBeVisible();
  await expect(head.locator('svg.v2chart')).toHaveCount(2);
  await expect(head.locator('svg.v2chart').first()).toContainText(await hasRefTiming(page) ? 'Recovery vs time' : 'Recovery vs budget');
  if (await hasRefTiming(page)) { await calibrated(head.locator('svg.v2chart').first()); }
  else { await expect(head.locator('svg.v2chart').first()).toContainText('budget'); }
  // the second headline chart is the trade-off: description length on x, fit error on y
  await expect(head.locator('svg.v2chart').nth(1)).toContainText('Fit vs length');
  await expect(head.locator('svg.v2chart').nth(1)).toContainText('MDL Ratio');   // the metric's own name, as everywhere else
  await expect(head.locator('svg.v2chart').nth(1)).toContainText('FVU');
  // fixed: no control on the home page, and the page's address stays its own
  await expect(page.locator(V2)).toHaveCount(0);
  await expect(page.locator('.explore-cta a')).toHaveAttribute('href', 'explorer.html');
  expect(new URL(page.url()).search).toBe('');
  // and the explorer's page has no headline
  await page.goto('/explorer.html');
  await expect(page.locator(V2 + ' svg.v2chart').first()).toBeVisible();
  await expect(page.locator('#results-headline-v2')).toHaveCount(0);
  expect(errors).toEqual([]);
});

test('a link to a view of the explorer on the home page opens the explorer\'s page with the same settings', async ({ page }) => {
  const q = '?release=2026-09&v=ranks&x=rung&r=16';
  await page.goto('/' + q);
  await expect(page).toHaveURL(/\/explorer\.html\?/);
  await expect(page.locator(V2 + ' .v2tab.active')).toHaveAttribute('data-view', 'ranks');
});

test('the public pages carry no private overlay', async ({ page }) => {
  for (const url of ['/', '/explorer.html']) {
    await page.goto(url);
    expect(await page.evaluate(() => typeof window.RESULTS_V2_PRIVATE_UNITS), url).toBe('undefined');
    expect(await page.content(), url).not.toContain('private/');
  }
});

test('every method says how it picks the prediction it submits', async ({ page }) => {
  await page.goto('/explorer.html?release=2026-09&v=curves');
  const withData = await page.evaluate(() => (window.RESULTS_V2.methods || []).filter((m) => window.RESULTS_V2.cells[m.key] && Object.keys(window.RESULTS_V2.cells[m.key]).length));
  expect(withData.length).toBeGreaterThan(0);
  for (const m of withData) { expect(m.selection, m.key).toBeTruthy(); }
  // the release protocol no longer states one method's ranking rule as if it were the benchmark's
  const scoring = await page.evaluate(() => window.RESULTS_V2.release.scoring);
  expect(scoring).not.toMatch(/two-part code/i);
  await page.locator(V2 + ' .v2methods .v2help').first().click();
  await expect(page.locator('.v2pop')).toBeVisible();
});

test('the view that shows tables is called Tables', async ({ page }) => {
  await page.goto('/explorer.html?release=2026-09&v=curves');
  await expect(page.locator(V2 + ' .v2tab[data-view="table"]')).toHaveText('Tables');
  await page.goto('/');                                                   // the visual abstract on the home page says so too
  await expect(page.locator('#va')).toContainText('Tables');
});

test('the mean is the default statistic, and the median stays one click away', async ({ page }) => {
  await page.goto('/explorer.html?release=2026-09&v=curves&p=log10_fvu_val');
  await expect(page.locator(V2 + ' input[name="v2stat"][value="mean"]')).toBeChecked();
  const chart = page.locator(V2 + ' .v2view svg.v2chart').first();
  await expect(chart).toBeVisible();
  // switching the statistic moves the data, never the wording
  const xLabel = async (svg) => (await svg.locator('text').allTextContents()).find((t) => /^time (per problem )?\(s/.test(t));
  const before = await xLabel(chart);
  await page.locator(V2 + ' input[name="v2stat"][value="median"]').check();
  await expect(chart).not.toContainText('loading', { timeout: 15000 });
  expect(await xLabel(chart)).toBe(before);
  // the headline shows the mean, drawn from the cell sums: a mean needs no histogram
  await page.goto('/');
  await expect(page.locator('#results-headline-v2 .v2hlsub')).toContainText('mean');
  await expect(page.locator('#results-headline-v2 svg.v2chart').first()).toBeVisible();
});

test('each display carries only the controls it can use', async ({ page }) => {
  const shown = () => page.evaluate(() => [...document.querySelectorAll('#results-explorer-v2 [data-uses]')]
    .filter((e) => !e.hidden).flatMap((e) => e.dataset.uses.split(' ')));
  await page.goto('/explorer.html?release=2026-09&v=curves');
  const curves = await shown();
  for (const k of ['stat', 'ci']) { expect(curves, k).toContain(k); }
  for (const k of ['pool', 'thin']) { expect(curves, k).not.toContain(k); }   // a pooled number is complete or absent: nothing to switch
  for (const k of ['plots', 'xaxis', 'focus', 'rung', 'base', 'rows']) { expect(curves, k).not.toContain(k); }
  await page.locator(V2 + ' .v2tab[data-view="table"]').click();
  await expect.poll(shown).toContain('plots');
  await page.locator(V2 + ' .v2tab[data-view="matrix"]').click();
  await expect.poll(shown).not.toContain('plots');
  const matrix = await shown();
  expect(matrix, 'stat').toContain('stat');
  // one budget, one metric, each chosen in one place: on the display's own bar, never repeated in the side panel
  for (const k of ['plots', 'xaxis', 'thin', 'focus', 'rung', 'rows']) { expect(matrix, k).not.toContain(k); }
  await expect(page.locator(V2 + ' .v2viewbar .v2viewpick')).toBeVisible();
  await expect(page.locator(V2 + ' .v2viewbar input.v2pos')).toBeVisible();
  await page.locator(V2 + ' .v2tab[data-view="paired"]').click();
  await expect.poll(shown).toContain('base');
});

test('every plot carries its own two axes, and plots are added and removed', async ({ page }) => {
  const errors = collectErrors(page);
  await page.setViewportSize({ width: 1600, height: 1100 });
  await page.goto('/explorer.html?release=2026-09&v=curves&p=time~numeric_recovery_val');
  const cards = page.locator(V2 + ' .v2plot');
  await expect(cards).toHaveCount(1);
  await expect(cards.first().locator('.v2ysel')).toHaveAttribute('data-k', 'numeric_recovery_val');
  // a metric on x makes the plot a trade-off: the budget is gone from both axes
  await pick(page, cards.first().locator('.v2xsel'), 'mdl_ratio');
  await expect(cards.first().locator('svg.v2chart')).toContainText('MDL Ratio');
  expect(decodeURIComponent(page.url())).toContain('mdl_ratio~numeric_recovery_val');
  // the dashed tile adds a plot, the x removes one
  await page.locator(V2 + ' .v2addplot').click();
  await expect(cards).toHaveCount(2);
  await page.locator(V2 + ' .v2rmplot').first().click();
  await expect(cards).toHaveCount(1);
  await page.locator(V2 + ' .v2rmplot').first().click();
  await expect(cards).toHaveCount(0);
  await expect(page.locator(V2 + ' .v2addplot')).toBeVisible();   // never a dead end
  await page.locator(V2 + ' .v2addplot').click();
  await expect(cards).toHaveCount(1);
  expect(errors).toEqual([]);
});

test('a metric carries one name and one definition wherever it appears', async ({ page }) => {
  await page.setViewportSize({ width: 1600, height: 1100 });
  await page.goto('/explorer.html?release=2026-09&v=curves&p=time~numeric_recovery_val');
  const M = await page.evaluate(() => (window.RESULTS_V2.metrics || []).find((m) => m.key === 'numeric_recovery_val'));
  // the plot header, the picker entry and the table column all use the registry label: one plain name, no
  // parenthesized qualifier (the abbreviation lives in the short name, the definition in the hint)
  expect(M.label).not.toMatch(/[()]/);
  expect(M.short).toBe('vNRR');
  await expect(page.locator(V2 + ' .v2plot .v2ysel .v2picklab')).toHaveText(M.label);
  await page.locator(V2 + ' .v2plot .v2ysel').click();
  await expect(page.locator(`.v2picker .v2pickitem[data-k="${M.key}"]`)).toContainText(M.label);
  const def = await page.locator(`.v2picker .v2pickitem[data-k="${M.key}"]`).getAttribute('title');
  expect(def).toContain(M.desc);
  await page.keyboard.press('Escape');
  await page.locator(V2 + ' .v2tab[data-view="table"]').click();
  const th = page.locator(V2 + ' table thead th', { hasText: M.label }).first();
  await expect(th).toBeVisible();
  expect(await th.locator('.v2help').getAttribute('data-help')).toBe(def);   // the same sentence, not a paraphrase
});

test('every chart names both of its axes', async ({ page }) => {
  await page.setViewportSize({ width: 1600, height: 1100 });
  const labels = async (svg) => (await svg.locator('text').allTextContents()).join(' | ');
  // the explorer's two plots, then the home page's two headline charts
  for (const url of ['/explorer.html?release=2026-09&v=curves&p=rung~numeric_recovery_val,mdl_ratio~log10_fvu_val', '/']) {
    await page.goto(url);
    const charts = page.locator('svg.v2chart');
    await expect(charts.first()).toBeVisible();
    const n = await charts.count();
    expect(n, url).toBeGreaterThanOrEqual(2);
    for (let i = 0; i < n; i++) {
      const t = await labels(charts.nth(i));
      expect(t, `${url} chart ${i} x label`).toMatch(/time per problem|MDL Ratio|budget per problem/);   // a budget or a metric, never an uncalibrated time
      expect(t, `${url} chart ${i} y label`).toMatch(/Numeric Recovery|log10 FVU/);
    }
  }
});

test('the picker lists every metric in columns and filters', async ({ page }) => {
  const errors = collectErrors(page);
  await page.setViewportSize({ width: 1600, height: 1100 });
  await page.goto('/explorer.html?release=2026-09&v=curves&p=time~numeric_recovery_val');
  const all = await page.evaluate(() => (window.RESULTS_V2.metrics || []).length);
  await page.locator(V2 + ' .v2plot .v2xsel').click();
  const picker = page.locator('.v2picker');
  await expect(picker).toBeVisible();
  await expect(picker.locator('.v2pickitem')).toHaveCount(all + 2);        // every metric, plus the two budgets
  expect(await picker.locator('.v2pickgroup').count()).toBeGreaterThan(3);  // grouped, not one long column
  expect(await picker.evaluate((el) => getComputedStyle(el.querySelector('.v2pickcols')).columnCount)).not.toBe('1');
  await picker.locator('.v2pickq').fill('recovery');
  await expect(picker.locator('.v2pickitem:visible')).toHaveCount(await page.evaluate(() => (window.RESULTS_V2.metrics || []).filter((m) => (m.label + m.key).toLowerCase().includes('recovery')).length));
  await page.keyboard.press('Escape');
  await expect(picker).toHaveCount(0);
  expect(errors).toEqual([]);
});

test('the picker lists plain names, and the filter still answers to the dropped qualifier', async ({ page }) => {
  const errors = collectErrors(page);
  await page.setViewportSize({ width: 1600, height: 1100 });
  await page.goto('/explorer.html?release=2026-09&v=curves&p=time~numeric_recovery_val');
  await page.locator(V2 + ' .v2plot .v2ysel').click();
  const picker = page.locator('.v2picker');
  await expect(picker).toBeVisible();
  const names = await picker.locator('.v2pickitem > span:first-child').allTextContents();
  expect(names.length).toBeGreaterThan(30);
  expect(names.filter((t) => /[()]/.test(t))).toEqual([]);          // no "(vNRR)", no "(Prediction / Ground Truth)"
  expect(new Set(names).size).toBe(names.length);                    // the names stay distinct without their qualifiers
  await picker.locator('.v2pickq').fill('vnrr');                     // the short name is not in the text, but it answers the filter
  await expect(picker.locator('.v2pickitem:visible')).toHaveCount(1);
  await expect(picker.locator('.v2pickitem:visible')).toHaveAttribute('data-k', 'numeric_recovery_val');
  await page.keyboard.press('Escape');
  expect(errors).toEqual([]);
});

test('a long plot title wraps onto more lines; no title is cut to an ellipsis', async ({ page }) => {
  const errors = collectErrors(page);
  const url = '/explorer.html?release=2026-09&v=curves&p=time~symbolic_recovery_mask_none,symbolic_recovery_mask_none~edit_distance_norm';
  const read = () => page.locator(V2 + ' .v2plothead .v2picklab').evaluateAll((els) => els.map((el) => {
    const cs = getComputedStyle(el);
    return { text: el.textContent, nowrap: cs.whiteSpace === 'nowrap', clipped: el.scrollWidth > el.clientWidth + 1,
      lines: Math.round(el.getBoundingClientRect().height / parseFloat(cs.lineHeight)) };
  }));
  // wide: the plain names fit on one line, and nothing is set to be cut
  await page.setViewportSize({ width: 1400, height: 900 });
  await page.goto(url);
  await expect(page.locator(V2 + ' .v2plothead .v2picklab')).toHaveCount(4);
  for (const l of await read()) { expect(l.nowrap, l.text).toBe(false); expect(l.clipped, l.text).toBe(false); }
  // narrow: the long names take a second line instead of an ellipsis
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(url);
  await expect(page.locator(V2 + ' .v2plothead .v2picklab')).toHaveCount(4);
  const narrow = await read();
  for (const l of narrow) { expect(l.nowrap, l.text).toBe(false); expect(l.clipped, l.text).toBe(false); }
  expect(narrow.filter((l) => l.lines >= 2).length).toBeGreaterThan(0);
  expect(errors).toEqual([]);
});

// the sealed fixture and its keys (results-site/tools/seal.mjs, tests/fixtures/README.md): the first opens Fixture
// Method, the second Fixture Method Two, the third both and their pair
const FIXTURE_KEY = 'fixture-key-for-the-tests';
const FIXTURE = readFileSync(new URL('./fixtures/keyrings/sealed.js', import.meta.url), 'utf8');

test('a method is added with its key, and a key that does not fit adds nothing', async ({ page }) => {
  const errors = collectErrors(page);
  await page.addInitScript({ content: FIXTURE });
  await page.goto('/explorer.html?release=2026-09&v=curves');
  const methods = page.locator(V2 + ' .v2methods .v2meth');
  await expect(methods.first()).toBeVisible();
  const before = await methods.count();
  await page.locator(V2 + ' .v2addmopen').click();
  await page.locator(V2 + ' .v2addmkey').fill('not-the-key-at-all');
  await page.locator(V2 + ' [data-act="add-method-go"]').click();
  await expect(page.locator(V2 + ' .v2addmmsg')).toHaveText(/No method found/, { timeout: 20000 });
  expect(await methods.count(), 'a key that does not fit changes nothing').toBe(before);
  await page.locator(V2 + ' .v2addmkey').fill(FIXTURE_KEY);
  await page.locator(V2 + ' [data-act="add-method-go"]').click();
  await expect(page.locator(V2 + ' .v2methods')).toContainText('Fixture Method', { timeout: 20000 });
  expect(await methods.count()).toBe(before + 1);
  // and it is an ordinary method from there on: selectable, and carried by the URL like the rest
  await expect(page.locator(V2 + ' .v2methods input[type=checkbox][data-m="fixture-method"]')).toBeChecked();
  expect(errors).toEqual([]);
});

// a keyed overlay whose per-problem files are sealed one by one (tools/seal.mjs; tests/fixtures/sealed_files): the method
// "Fixture Files" carries copies of T8-20M's feynman files at budgets 16 and 32
const SEALED_FILES = new URL('./fixtures/sealed_files/', import.meta.url);
async function routeSealedFiles(page) {
  await page.route('**/data/2026-09/sealed.js', (route) => route.fulfill({ contentType: 'text/javascript', body: readFileSync(new URL('sealed.js', SEALED_FILES), 'utf8') }));
  await page.route(/\/data\/2026-09\/sealed\/[0-9a-f]{32}\.js$/, (route) => {
    const name = route.request().url().split('/').pop();
    let body = null; try { body = readFileSync(new URL('sealed/' + name, SEALED_FILES), 'utf8'); } catch (e) { body = null; }
    return body === null ? route.fulfill({ status: 404, body: '' }) : route.fulfill({ contentType: 'text/javascript', body });
  });
}

test('a method added with a key brings its values and formulas problem by problem, each file sealed and fetched on its own', async ({ page }) => {
  const errors = collectErrors(page);
  await routeSealedFiles(page);
  const fetched = new Set(); page.on('request', (r) => { const m = /\/sealed\/([0-9a-f]{32})\.js$/.exec(r.url()); if (m) { fetched.add(m[1]); } });
  await page.goto('/explorer.html?release=2026-09&v=corr&cv=points&cx=mdl_ratio&cy=log10_fvu_val&c=feynman&m=T8-20M&pm=budget&r=16');
  const hint = page.locator(V2 + ' .v2view p.v2hint', { hasText: 'One point per run' });
  await expect(hint).toBeVisible({ timeout: 15000 });
  const count = async () => +(await hint.textContent()).match(/One point per run, ([\d,]+) in all/)[1].replace(/,/g, '');
  const one = await count();
  await page.locator(V2 + ' .v2addmopen').click();
  await page.locator(V2 + ' .v2addmkey').fill(FIXTURE_KEY);
  await page.locator(V2 + ' [data-act="add-method-go"]').click();
  await expect(page.locator(V2 + ' .v2methods')).toContainText('Fixture Files', { timeout: 20000 });
  await expect.poll(count, { timeout: 15000 }).toBe(2 * one);              // its runs, drawn beside the copies they were made from
  await expect(page.locator(V2 + ' .v2view svg.v2corr')).toContainText('Fixture Files');
  expect(fetched.size).toBe(2);                                            // only its two runs at budget 16: nothing else is fetched
  await page.locator(V2 + ' .v2tab[data-view="preds"]').click();           // and its formulas, as the copies say
  const rows = page.locator(V2 + ' .v2predtable tbody tr');
  await expect(rows).toHaveCount(2, { timeout: 15000 });
  await expect(rows.nth(1)).toContainText('Fixture Files');
  await expect(rows.nth(1).locator('td.v2predf .katex')).toHaveCount(1, { timeout: 15000 });
  expect(await rows.nth(1).locator('td.v2predf').textContent()).toBe(await rows.nth(0).locator('td.v2predf').textContent());
  expect(fetched.size).toBe(3);
  expect(errors).toEqual([]);
});

// one sealed file, three keys: each opens its own methods and no other, and a key that holds both opens their pair
const FIXTURE_TWO_KEY = 'a-second-fixture-key-for-the-tests', FIXTURE_BOTH_KEY = 'a-third-fixture-key-for-the-tests';
const KEYRINGS = new URL('./fixtures/keyrings/', import.meta.url);
async function routeKeyrings(page) {
  await page.route('**/data/2026-09/sealed.js', (route) => route.fulfill({ contentType: 'text/javascript', body: readFileSync(new URL('sealed.js', KEYRINGS), 'utf8') }));
  await page.route(/\/data\/2026-09\/sealed\/[0-9a-f]{32}\.js$/, (route) => {
    const name = route.request().url().split('/').pop();
    let body = null; try { body = readFileSync(new URL('sealed/' + name, KEYRINGS), 'utf8'); } catch (e) { body = null; }
    return body === null ? route.fulfill({ status: 404, body: '' }) : route.fulfill({ contentType: 'text/javascript', body });
  });
}
// the name the pair's ranks file is sealed under (tools/seal.mjs): from the two methods' secrets, as the page makes it
function pairFileName(path) {
  const h = (key, text) => createHmac('sha256', key).update(text).digest();
  const S = (m) => h('fixture-master-secret-for-the-tests', 'srbf-unit\0' + '2026-09' + '\0' + m);
  const pair = h(Buffer.concat([S('fixture-method'), S('fixture-method-two')]), 'srbf-pair\0' + '2026-09' + '\0fixture-method\0fixture-method-two');
  return h(h(pair, 'srbf-unit-file-name'), 'name\0' + path).toString('hex').slice(0, 32);
}

test('each key opens its own methods and no other, and the page remembers them', async ({ page }) => {
  const errors = collectErrors(page);
  await page.addInitScript({ content: FIXTURE });
  await page.goto('/explorer.html?release=2026-09&v=curves');
  const methods = page.locator(V2 + ' .v2methods .v2meth');
  await expect(methods.first()).toBeVisible();
  const before = await methods.count();
  const one = page.locator(V2 + ' .v2methods input[type=checkbox][data-m="fixture-method"]');
  const two = page.locator(V2 + ' .v2methods input[type=checkbox][data-m="fixture-method-two"]');
  await page.locator(V2 + ' .v2addmopen').click();
  // the second key opens the second method only
  await page.locator(V2 + ' .v2addmkey').fill(FIXTURE_TWO_KEY);
  await page.locator(V2 + ' [data-act="add-method-go"]').click();
  await expect(two).toBeChecked({ timeout: 20000 });
  expect(await one.count(), 'a key opens only its own methods').toBe(0);
  expect(await methods.count()).toBe(before + 1);
  // the first key opens the first only
  await page.locator(V2 + ' .v2addmopen').click();
  await page.locator(V2 + ' .v2addmkey').fill(FIXTURE_KEY);
  await page.locator(V2 + ' [data-act="add-method-go"]').click();
  await expect(one).toBeChecked({ timeout: 20000 });
  expect(await methods.count()).toBe(before + 2);
  // the key of both adds nothing new now, and says so
  await page.locator(V2 + ' .v2addmopen').click();
  await page.locator(V2 + ' .v2addmkey').fill(FIXTURE_BOTH_KEY);
  await page.locator(V2 + ' [data-act="add-method-go"]').click();
  await expect(page.locator(V2 + ' .v2addmmsg')).toHaveText(/open already/, { timeout: 20000 });
  expect(await methods.count()).toBe(before + 2);
  // the keys are remembered for the session, and both methods come back on a reload
  await page.reload();
  await expect(one).toBeAttached({ timeout: 20000 });
  await expect(two).toBeAttached({ timeout: 20000 });
  expect(errors).toEqual([]);
});

test('a key that holds two methods opens their pair too, and the Ranks view reads it', async ({ page }) => {
  const errors = collectErrors(page);
  await routeKeyrings(page);
  const fetched = new Set(); page.on('request', (r) => { const m = /\/sealed\/([0-9a-f]{32})\.js$/.exec(r.url()); if (m) { fetched.add(m[1]); } });
  await page.goto('/explorer.html?release=2026-09&v=ranks&rm=log10_fvu_val');
  await page.locator(V2 + ' .v2addmopen').click();
  await page.locator(V2 + ' .v2addmkey').fill(FIXTURE_BOTH_KEY);
  await page.locator(V2 + ' [data-act="add-method-go"]').click();
  await expect(page.locator(V2 + ' .v2methods')).toContainText('Fixture Method Two', { timeout: 20000 });
  await expect(page.locator(V2 + ' .v2methods')).toContainText('Fixture Method', { timeout: 20000 });
  // the pair's cells against each other are fetched under the pair's own keys, which only both methods' secrets make
  await expect.poll(() => fetched.has(pairFileName('ranks/log10_fvu_val.js')), { timeout: 15000 }).toBe(true);
  expect(errors).toEqual([]);
});

test('an untimed method leaves the time axis standing and is named under it', async ({ page }) => {
  const errors = collectErrors(page);
  await page.addInitScript({ content: FIXTURE });
  await page.goto('/explorer.html?release=2026-09&v=curves');
  test.skip(!await hasRefTiming(page), 'no reference timing in this release yet');
  await page.locator(V2 + ' .v2addmopen').click();
  await page.locator(V2 + ' .v2addmkey').fill(FIXTURE_KEY);
  await page.locator(V2 + ' [data-act="add-method-go"]').click();
  await expect(page.locator(V2 + ' .v2methods')).toContainText('Fixture Method', { timeout: 20000 });
  // the fixture overlay carries timing {}, so it has no position on the time axis
  expect(await page.evaluate(() => !!(window.RESULTS_V2.timing || {})['fixture-method'])).toBe(false);

  await pick(page, page.locator(V2 + ' .v2plot .v2xsel').first(), 'time');
  const chart = page.locator(V2 + ' .v2view svg.v2chart').first();
  await calibrated(chart);                                            // the axis stands, timed on the workstation
  await expect(chart).toContainText('E2E');                           // and the calibrated methods are still drawn
  await expect(chart, 'an untimed method must not be drawn on a calibrated axis').not.toContainText('Fixture Method');
  await expect(page.locator(V2 + ' .v2view'), 'and it must be named, not dropped in silence').toContainText('Fixture Method');
  await expect(page.locator(V2 + ' .v2view .v2hint').first()).toContainText(/ha(s|ve) not been timed yet/);
  expect(errors).toEqual([]);
});

test('an untimed method changes nothing else on the time axis', async ({ page }) => {
  await page.addInitScript({ content: FIXTURE });
  await page.goto('/explorer.html?release=2026-09&v=curves');
  test.skip(!await hasRefTiming(page), 'no reference timing in this release yet');
  await pick(page, page.locator(V2 + ' .v2plot .v2xsel').first(), 'time');
  const chart = page.locator(V2 + ' .v2view svg.v2chart').first();
  await calibrated(chart);
  const before = await chart.textContent();                           // every drawn point, with its value and its pool

  await page.locator(V2 + ' .v2addmopen').click();
  await page.locator(V2 + ' .v2addmkey').fill(FIXTURE_KEY);
  await page.locator(V2 + ' [data-act="add-method-go"]').click();
  await expect(page.locator(V2 + ' .v2methods')).toContainText('Fixture Method', { timeout: 20000 });
  // the point of the whole arrangement: an uncalibrated method costs its own points and nothing else -- same
  // methods, same values, same matched pool, because it never enters the set the axis is drawn over
  await expect(page.locator(V2 + ' .v2view svg.v2chart').first()).toHaveText(before);
});

test('the page says nothing about what it does not show', async ({ page }) => {
  await page.goto('/explorer.html?release=2026-09&v=curves');
  // the control is plain, and neither it nor the payload names anything the release does not publish
  await expect(page.locator(V2 + ' .v2addmopen')).toHaveText('open a method with a key');
  const html = await page.content();
  expect(html).not.toMatch(/private|sealed|decrypt|password/i);
});

test('the interval is a band by default, and crosses are a separate switch', async ({ page }) => {
  const errors = collectErrors(page);
  await page.setViewportSize({ width: 1600, height: 1100 });
  await page.goto('/explorer.html?release=2026-09&v=curves&p=rung~numeric_recovery_val,mdl_ratio~log10_fvu_val');
  // one shape for both kinds of x axis: the band is drawn from the interval boxes, so a trade-off plot gets a
  // two-dimensional region rather than a bar through each point
  const shapes = () => page.evaluate(() => [...document.querySelectorAll('#results-explorer-v2 .v2plot svg.v2chart')].map((s) => ({
    polys: s.querySelectorAll('polygon').length,
    bars: [...s.querySelectorAll('line')].filter((l) => l.getAttribute('stroke-opacity') === '0.45').length,
  })));
  await expect(page.locator(V2 + ' .v2band')).toBeChecked();
  await expect(page.locator(V2 + ' .v2cross')).not.toBeChecked();
  for (const c of await shapes()) { expect(c.polys).toBeGreaterThan(0); expect(c.bars).toBe(0); }
  await page.locator(V2 + ' .v2cross').check();
  await expect.poll(async () => (await shapes())[0].bars).toBeGreaterThan(0);
  for (const c of await shapes()) { expect(c.polys, 'both shapes at once').toBeGreaterThan(0); }
  await page.locator(V2 + ' .v2band').uncheck();
  await expect.poll(async () => (await shapes())[0].polys).toBe(0);
  for (const c of await shapes()) { expect(c.bars).toBeGreaterThan(0); }
  await page.locator(V2 + ' .v2cross').uncheck();
  for (const c of await shapes()) { expect(c.polys + c.bars, 'neither shape').toBe(0); }
  expect(page.url()).toContain('band=0');
  expect(errors).toEqual([]);
});

test('a chart is drawn at the width it is given', async ({ page }) => {
  await page.setViewportSize({ width: 1600, height: 1000 });
  await page.goto('/');
  const chart = page.locator('#results-headline-v2 svg.v2chart').first();
  await expect(chart).toBeVisible();
  const box = await chart.boundingBox();
  const viewBox = await chart.getAttribute('viewBox');
  expect(box.width).toBeGreaterThan(500);                                  // a chart, not a thumbnail
  expect(Math.abs(Number(viewBox.split(' ')[2]) - box.width)).toBeLessThan(2);   // 1 unit = 1 px: 12 px of label is 12 px
});

test('a display of one chart is drawn at the width it is shown, not stretched from a grid cell', async ({ page }) => {
  await page.setViewportSize({ width: 1600, height: 1000 });
  const stretch = () => page.evaluate(() => [...document.querySelectorAll('#results-explorer-v2 .v2main svg.v2chart')].map((s) => s.getBoundingClientRect().width / s.viewBox.baseVal.width));
  for (const view of ['dist', 'dist&dm=ecdf', 'dist&dm=cats', 'dist&dm=ladder', 'dist&dmetric=numeric_recovery_val', 'ranks']) {
    await page.goto('/explorer.html?release=2026-09&v=' + view);
    await expect(page.locator(V2 + ' .v2main svg.v2chart').first()).toBeVisible();
    // 1 unit = 1 px: drawn at a grid cell's width and stretched to the column, 12 px of label grew to 20 px
    await expect.poll(async () => { const r = await stretch(); return r.length && r.every((x) => Math.abs(x - 1) < 0.02); }, { message: view }).toBe(true);
  }
});

test('a method marked as the ceiling is drawn dashed in the page ink, legend included', async ({ page }) => {
  // mark E2E as the oracle is marked (dash, ink), in the payload as it is served (the oracle itself is not public)
  await page.route('**/data/2026-09/results.js*', async (route) => {
    const response = await route.fetch();
    const body = (await response.text()).replace('"key":"e2e",', '"key":"e2e","dash":true,"ink":true,');
    await route.fulfill({ response, body });
  });
  await page.goto('/explorer.html?release=2026-09&v=curves&p=rung~numeric_recovery_val&m=T8-3M,T8-20M,T8-120M,e2e,PySR');
  const chart = page.locator(V2 + ' .v2main svg.v2chart').first();
  await expect(chart).toBeVisible();
  const drawn = await chart.evaluate((svg) => {
    const ink = getComputedStyle(document.documentElement).getPropertyValue('--ink').trim();
    const label = [...svg.querySelectorAll('text.leg')].find((t) => t.textContent === 'E2E 93M');
    const key = label && label.previousElementSibling;
    const lines = [...svg.querySelectorAll('polyline')].filter((l) => l.getAttribute('stroke') === ink);
    return { ink, keyDash: key && key.getAttribute('stroke-dasharray'), keyStroke: key && key.getAttribute('stroke'),
             dashedLines: lines.filter((l) => l.getAttribute('stroke-dasharray')).length,
             otherDashed: [...svg.querySelectorAll('polyline[stroke-dasharray]')].filter((l) => l.getAttribute('stroke') !== ink).length };
  });
  expect(drawn.keyStroke, 'the legend key takes the page ink').toBe(drawn.ink);
  expect(drawn.keyDash, 'the legend key is dashed').toBeTruthy();
  expect(drawn.dashedLines, 'the line is dashed in the ink').toBeGreaterThan(0);
  expect(drawn.otherDashed, 'no other method is dashed').toBe(0);
});

test('a method marked off starts unchecked, and its checkbox shows it', async ({ page }) => {
  // METHOD_STYLE "off" in the exporter (the prior had it; since 2026-09-30 the prior is private): mark E2E off here
  await page.route('**/data/2026-09/results.js*', async (route) => {
    const response = await route.fetch();
    const body = (await response.text()).replace('"key":"e2e",', '"key":"e2e","off":true,');
    await route.fulfill({ response, body });
  });
  await page.goto('/explorer.html?release=2026-09&v=curves&p=rung~numeric_recovery_val');
  const chart = page.locator(V2 + ' .v2main svg.v2chart').first();
  await expect(chart).toBeVisible();
  const box = page.locator(V2 + ' .v2methods input[type=checkbox][data-m="e2e"]');
  await expect(box).not.toBeChecked();
  await expect(chart.locator('text.leg', { hasText: 'E2E 93M' })).toHaveCount(0);
  expect(await box.evaluate((el) => el.indeterminate)).toBe(false);   // hidden: neither ticked nor dashed
  await expect(page.locator(V2 + ' .v2methods input[type=checkbox][data-m="T8-120M"]')).toBeChecked();
  await box.click();   // hidden -> faded: back in the chart
  await expect(page.locator(V2 + ' .v2main svg.v2chart').first().locator('text.leg', { hasText: 'E2E 93M' })).toHaveCount(1);
  expect(await box.evaluate((el) => el.indeterminate)).toBe(true);
});

test('a headline chart keeps its title and its y label off the frame', async ({ page }) => {
  await page.setViewportSize({ width: 1400, height: 900 });
  await page.goto('/');
  await expect(page.locator('.headline-v2 svg.v2chart').first()).toBeVisible();
  const gaps = await page.evaluate(() => [...document.querySelectorAll('.headline-v2 svg.v2chart')].map((svg) => {
    const box = svg.getBoundingClientRect(), title = svg.querySelector('text.ct').getBoundingClientRect();
    const ylabel = [...svg.querySelectorAll('text')].find((t) => (t.getAttribute('transform') || '').includes('rotate(-90)'));
    return { top: title.top - box.top, left: ylabel ? ylabel.getBoundingClientRect().left - box.left : null };
  }));
  expect(gaps.length).toBe(2);
  for (const g of gaps) {
    expect(g.top, 'room above the title').toBeGreaterThanOrEqual(12);
    expect(g.left, 'room left of the y label').toBeGreaterThanOrEqual(8);
  }
});

// ---- Distribution: a distribution is what the view shows, in four readings ------------------------------------
test('the distribution view opens on histograms of a continuous metric', async ({ page }) => {
  const errors = collectErrors(page);
  await page.goto('/explorer.html?release=2026-09');
  await page.locator(V2 + ' .v2tab[data-view="dist"]').click();
  const chart = page.locator(V2 + ' .v2view svg.v2chart').first();
  await expect(chart).toBeVisible({ timeout: 15000 });
  await expect(chart).toHaveAttribute('aria-label', /one histogram per method/);
  // the metric it opens on is continuous, whatever the Catalogs view is looking at
  const kind = await page.evaluate(() => { const k = document.querySelector('#results-explorer-v2 .v2viewbar .v2pick').dataset.k; return window.RESULTS_V2.metrics.find((m) => m.key === k).kind; });
  expect(kind).toBe('cont');
  // one filled histogram and one box per method drawn, and every panel states how many laws it holds
  const panels = await chart.locator('polygon').count();
  expect(panels).toBeGreaterThanOrEqual(2);
  expect(await chart.locator('rect[fill-opacity="0.28"]').count()).toBe(panels);
  await expect(chart).toContainText(/n = [\d,]+ of [\d,]+/);
  // a bin taller than the shared scale is a broken bar with its share beside it: no arrow that could point at the panel above
  if (await chart.locator('path.v2break').count()) { await expect(chart).toContainText(/\d+ % in (this|the (left|right)-most) bin/); }
  await expect(chart).not.toContainText('\u25b2');
  expect(errors).toEqual([]);
});

test('every reading of a distribution draws, and the choice travels in the link', async ({ page }) => {
  const errors = collectErrors(page);
  await page.goto('/explorer.html?release=2026-09&v=dist&dm=log10_fvu_val');
  const chart = page.locator(V2 + ' .v2view svg.v2chart').first();
  await expect(chart).toBeVisible({ timeout: 15000 });
  for (const [mode, label] of [['ecdf', /cumulative distribution/], ['cats', /per problem set/], ['rungs', /by budget|median, middle half/], ['hist', /one histogram per method/]]) {
    await page.locator(V2 + ` .v2viewbar button[data-set="dmode:${mode}"]`).click();
    await expect(page.locator(V2 + ` .v2viewbar button[data-set="dmode:${mode}"]`)).toHaveAttribute('aria-pressed', 'true');
    await expect(chart).toHaveAttribute('aria-label', label);
    expect(page.url()).toContain('dv=' + mode);
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    expect(overflow, mode).toBeLessThanOrEqual(0);
  }
  // the cumulative curves can be read out of all laws: a method that leaves laws unanswered then ends below 100 %
  await page.goto('/explorer.html?release=2026-09&v=dist&dm=log10_fvu_val&dv=ecdf&dn=all');
  await expect(page.locator(V2 + ' .v2viewbar button[data-set="dnorm:all"]')).toHaveAttribute('aria-pressed', 'true');
  await expect(page.locator(V2 + ' .v2view')).toContainText('ends below 100');
  expect(errors).toEqual([]);
});

test('the budget of a snapshot is set on the display itself, on a slider and by its marks', async ({ page }) => {
  await page.goto('/explorer.html?release=2026-09&v=dist&dm=log10_fvu_val&r=16');
  const val = page.locator(V2 + ' .v2viewbar .v2posval'), chart = page.locator(V2 + ' .v2view svg.v2chart').first();
  await expect(val).toHaveValue('16');
  await expect(chart).toContainText('at budget 16');
  await page.locator(V2 + ' .v2viewbar .v2stepbtn[aria-label="larger budget"]').click();
  await expect(val).toHaveValue('32');
  await expect(chart).toContainText('at budget 32');
  await expect(page.locator(V2 + ' select.v2rung')).toBeHidden();   // the budget has one place: the display's bar
  await page.locator(V2 + ' .v2viewbar .v2stepbtn[aria-label="smaller budget"]').click();
  await page.locator(V2 + ' .v2viewbar .v2stepbtn[aria-label="smaller budget"]').click();
  await expect(chart).toContainText('at budget 8');
  // the Problem sets view and the by-problem-set table carry the same control, at the same budget
  await page.locator(V2 + ' .v2tab[data-view="matrix"]').click();
  await expect(page.locator(V2 + ' .v2viewbar .v2posval')).toHaveValue('8');
  expect(new URL(page.url()).searchParams.get('r')).toBe('8');
});

test('a rate is shown per problem set, with a way to a distribution', async ({ page }) => {
  await page.goto('/explorer.html?release=2026-09&v=dist&dm=numeric_recovery_val&r=16');
  await expect(page.locator(V2 + ' .v2view svg.v2chart').first()).toHaveAttribute('aria-label', /per problem set/);
  await expect(page.locator(V2 + ' .v2viewbar button[data-set^="dmode:"]')).toHaveCount(0);   // no reading applies to a hit-or-miss
  await page.locator(V2 + ' .v2view button[data-set="dmetric:log10_fvu_val"]').click();
  await expect(page.locator(V2 + ' .v2view svg.v2chart').first()).toHaveAttribute('aria-label', /one histogram per method/);
});

// A button group must show its labels: clicking works even when a style clips the buttons to a sliver, so the test
// measures them (a progress bar's class once shared the group's name and cut every group to 9 px).
test('every button group shows its labels in full, each on one line', async ({ page }) => {
  for (const url of ['/explorer.html?release=2026-09&v=dist&r=16', '/explorer.html?release=2026-09&v=dist&dv=ecdf&r=16', '/explorer.html?release=2026-09&v=dist&dv=rungs&r=16',
    '/explorer.html?release=2026-09&v=preds', '/explorer.html?release=2026-09&v=ranks&x=rung&r=16', '/explorer.html?release=2026-09&v=corr&cv=vs']) {
    await page.goto(url);
    const btns = page.locator(V2 + ' .v2segbtn');
    await expect(btns.first()).toBeVisible({ timeout: 15000 });
    const boxes = await btns.evaluateAll((els) => els.map((e) => { const r = e.getBoundingClientRect(), g = e.closest('.v2seg').getBoundingClientRect();
      return { text: e.innerText.trim(), h: r.height, clipped: g.height + 0.5 < r.height || r.right > g.right + 0.5, fits: e.scrollWidth <= e.clientWidth + 1 }; }));
    expect(boxes.length).toBeGreaterThan(1);
    for (const b of boxes) {
      expect(b.text.length).toBeGreaterThan(0); expect(b.h).toBeGreaterThanOrEqual(20); expect(b.h, b.text + ' wraps').toBeLessThanOrEqual(32);   // one line of 13 px text
      expect(b.clipped, b.text).toBe(false); expect(b.fits, b.text).toBe(true);
    }
  }
});

// A link that carries the explorer's state, and a reload (the address carries the state after every change), open
// the page at its top: the release's title stays clear of the sticky navigation bar.
test('a link or a reload leaves the release title in view', async ({ page }) => {
  await page.goto('/explorer.html?release=2026-09&v=dist&r=16&ok=90');
  const title = page.locator(V2 + ' h2').first();
  await expect(title).toContainText('Release 2026-09', { timeout: 15000 });
  const clear = () => page.evaluate(() => {
    const h = document.querySelector('.site-header').getBoundingClientRect().bottom;
    const t = document.querySelector('#results-explorer-v2 h2').getBoundingClientRect().top;
    return { y: Math.round(window.scrollY), clear: t >= h };
  });
  await page.waitForTimeout(500);
  expect(await clear()).toEqual({ y: 0, clear: true });
  await page.reload();
  await expect(title).toContainText('Release 2026-09', { timeout: 15000 });
  await page.waitForTimeout(500);
  expect(await clear()).toEqual({ y: 0, clear: true });
});

// ---- Averaging over benchmarks -----------------------------------------------------------------------------------------
// The explorer's own averaging (the design-based average: sqrt(n) benchmark weights, the stratified variance, Korn and
// Graubard's interval for a rate) against the reference, src/srbf/aggregate.py, on the cases scripts/site_averaging_fixture.py
// wrote: the page's code is cut out and run as it is, and agrees to 1e-9.
function averagingCore() {
  const src = readFileSync(new URL('../explorer_v2.js', import.meta.url), 'utf8');
  const a = src.indexOf('  function lgamma('), b = src.indexOf('  function binVal(');
  expect(a).toBeGreaterThan(0); expect(b).toBeGreaterThan(a);
  return new Function(src.slice(a, b) + '\nreturn { reCombine: reCombine, holm: holm, designWeights: designWeights, partWeights: partWeights };')();
}
function againstReference(file) {
  const core = averagingCore();
  const cases = JSON.parse(readFileSync(new URL('./fixtures/' + file, import.meta.url), 'utf8'));
  const num = (x) => (x === 'inf' ? Infinity : x === '-inf' ? -Infinity : x);
  const close = (x, y) => (x === y) || Math.abs(x - y) <= 1e-9 * Math.max(1, Math.abs(y));
  const off = [];
  (cases.cases || cases).forEach((c, i) => {
    const groups = c.groups.map((g, b) => { const h = g.map((st) => Object.assign({}, st)); if (c.sizes) { h.N = c.sizes[b]; }
      if (c.NT) { h.N = c.N[b]; h.NT = c.NT[b]; } return h; });
    const got = core.reCombine(groups, c.scale);
    if (c.out === null) { if (got !== null) { off.push(i + ': expected nothing'); } return; }
    for (const k of ['S', 'U', 'n']) { if (got[k] !== c.out[k]) { off.push(i + ': ' + k + ' ' + got[k] + ' vs ' + c.out[k]); } }
    for (const k of ['mu', 'lo', 'hi', 'se', 'df', 'p']) {
      const want = num(c.out[k]), have = got[k];
      if (want === null ? have !== null : !close(have, want)) { off.push(i + ' ' + c.scale + ': ' + k + ' ' + have + ' vs ' + want); }
    }
    got.w.forEach((x, j) => { if (!close(x, c.out.w[j])) { off.push(i + ': weight of benchmark ' + j); } });
    const sw = got.sw.flat(), want = c.out.sw.flat();
    if (sw.length !== want.length) { off.push(i + ': ' + sw.length + ' subset weights vs ' + want.length); }
    sw.forEach((x, j) => { if (!close(x, want[j])) { off.push(i + ': weight of subset ' + j); } });
    if (c.out.types !== undefined) {
      const have = got.types || null, wantT = c.out.types;
      if ((have === null) !== (wantT === null)) { off.push(i + ': type shares ' + JSON.stringify(have) + ' vs ' + JSON.stringify(wantT)); }
      else if (wantT) { Object.keys(wantT).forEach((t) => { if (!close(have[t], wantT[t])) { off.push(i + ': share of ' + t); } }); }
    }
  });
  return { core: core, cases: cases, off: off };
}
test('the explorer averages over problem sets exactly as the reference does', () => {
  const r = againstReference('averaging_cases.json');
  expect(r.cases.length).toBeGreaterThan(40);
  expect(r.off).toEqual([]);
  expect(r.core.holm([0.01, 0.04, 0.03]).map((x) => +x.toFixed(6))).toEqual([0.03, 0.06, 0.06]);
  expect(r.core.designWeights([100, 25, 1]).map((x) => +x.toFixed(12))).toEqual([0.625, 0.3125, 0.0625]);
});

test('the explorer averages over benchmarks and their subsets exactly as the reference does', () => {
  const r = againstReference('averaging_nested_cases.json');
  expect(r.cases.length).toBeGreaterThan(50);
  expect(r.off).toEqual([]);
});

// The four problem types counted equally (owner 2026-12-01): within a type a benchmark's problems weigh 1 / sqrt(N_b),
// N_b all its problems, so a benchmark split across types gains nothing; a missing type is one untyped group, and with
// one type the average is the square-root one. The cases hold split benchmarks, missing types, parts without a value
// and a single type (scripts/site_averaging_fixture.py).
test('the explorer averages over problem types exactly as the reference does', () => {
  const r = againstReference('averaging_typed_cases.json');
  expect(r.cases.cases.length).toBeGreaterThan(60);
  expect(r.cases.cases.filter((c) => c.out && c.out.types).length).toBeGreaterThan(30);   // typed: the four, two, or with untyped
  expect(r.cases.cases.filter((c) => c.out && !c.out.types).length).toBeGreaterThan(10);  // one type: the square-root average
  expect(r.off).toEqual([]);
  // a distribution weighs its parts as the reference's median does: each benchmark's weight and each subset's
  const close = (x, y) => Math.abs(x - y) <= 1e-9 * Math.max(1, Math.abs(y));
  const off = [];
  r.cases.weights.forEach((c, i) => {
    if (c.weights === null) { return; }
    const parts = r.core.partWeights(c.parts.map((pt) => Object.assign({}, pt)), { size: c.size, tsize: c.tsize, T: c.T });
    const bw = {}, sw = {};
    parts.forEach((pt) => { bw[pt.b] = (bw[pt.b] || 0) + pt.w; sw[pt.b + '/' + pt.u] = (sw[pt.b + '/' + pt.u] || 0) + pt.w; });
    Object.keys(c.weights).forEach((b) => { if (!close(bw[b], c.weights[b])) { off.push(i + ': benchmark ' + b + ' ' + bw[b] + ' vs ' + c.weights[b]); } });
    Object.keys(c.subset_weights).forEach((b) => Object.keys(c.subset_weights[b]).forEach((u) => {
      if (!close(sw[b + '/' + u], c.subset_weights[b][u])) { off.push(i + ': subset ' + b + '/' + u); } }));
  });
  expect(r.cases.weights.filter((c) => c.T > 1).length).toBeGreaterThan(10);
  expect(off).toEqual([]);
});

// The average at the next release's size (113 benchmarks of 201 subsets, scripts/averaging_structure.json): a mean
// and a rate, well within a drawing's budget.
test('an average over the release\'s benchmarks and subsets is quick enough to draw', () => {
  const core = averagingCore();
  const sizes = JSON.parse(readFileSync(new URL('../../scripts/averaging_structure.json', import.meta.url), 'utf8')).real;
  expect([sizes.length, sizes.reduce((x, g) => x + g.length, 0)]).toEqual([113, 201]);
  let seed = 7; const rnd = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 2147483648; };
  for (const m of [0.005, 0.3, 0.995]) {
    const groups = sizes.map((g) => g.map((n) => { let k = 0; for (let i = 0; i < n; i++) { if (rnd() < m) { k++; } } return { n: n, s1: k, s2: k }; }));
    const means = groups.map((g) => g.map((st) => ({ n: st.n, s1: 1.3 * st.s1, s2: 2 * st.s1 + st.n })));
    const t0 = performance.now();
    const done = core.reCombine(groups, 'rate');
    const t1 = performance.now();
    core.reCombine(means, 'normal');
    const t2 = performance.now();
    expect(done.lo).toBeLessThanOrEqual(done.mu); expect(done.hi).toBeGreaterThanOrEqual(done.mu);
    expect(t1 - t0).toBeLessThan(50); expect(t2 - t1).toBeLessThan(20);
  }
});

// The same at the next release's size with its problem types (112 benchmarks, 196 subsets, 207 parts of a subset and a
// type, scripts/averaging_structure_types.json): the typed average is as quick to draw.
test('an average over the release\'s problem types is quick enough to draw', () => {
  const core = averagingCore();
  const real = JSON.parse(readFileSync(new URL('../../scripts/averaging_structure_types.json', import.meta.url), 'utf8')).real;
  expect([real.length, real.reduce((x, g) => x + new Set(g.map((p) => p[0])).size, 0), real.reduce((x, g) => x + g.length, 0)]).toEqual([112, 196, 207]);
  let seed = 11; const rnd = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 2147483648; };
  const shape = (groups) => { groups.forEach((g, b) => { g.N = real[b].reduce((x, p) => x + p[2], 0); g.NT = {}; real[b].forEach((p) => { g.NT[p[1]] = (g.NT[p[1]] || 0) + p[2]; }); }); groups.T = 4; return groups; };
  for (const m of [0.005, 0.3, 0.995]) {
    const groups = shape(real.map((g) => g.map((p) => { let k = 0; for (let i = 0; i < p[2]; i++) { if (rnd() < m) { k++; } } return { n: p[2], s1: k, s2: k, t: p[1] }; })));
    const means = shape(groups.map((g) => g.map((st) => ({ n: st.n, s1: 1.3 * st.s1, s2: 2 * st.s1 + st.n, t: st.t }))));
    const t0 = performance.now();
    const done = core.reCombine(groups, 'rate');
    const t1 = performance.now();
    const mean = core.reCombine(means, 'normal');
    const t2 = performance.now();
    expect(Object.keys(done.types).sort()).toEqual(['handcrafted', 'measured', 'scientific', 'synthetic']);
    Object.values(mean.types).forEach((x) => expect(Math.abs(x - 0.25)).toBeLessThan(1e-12));
    expect(done.lo).toBeLessThanOrEqual(done.mu); expect(done.hi).toBeGreaterThanOrEqual(done.mu);
    expect(t1 - t0).toBeLessThan(50); expect(t2 - t1).toBeLessThan(20);
  }
  // and the page's grouping of a selection of the whole release, one set per benchmark split into its parts
  const CAT = {}, cells = {};
  real.forEach((g, b) => {
    const rows = []; g.forEach((p, i) => { for (let k = 0; k < p[2]; k++) { rows.push(i); } });
    CAT['s' + b] = g.length > 1 ? { laws: rows.length, subsets: g.map((p) => p[0] + ':' + p[1]), subset_names: g.map((p) => String(p[0])), subset_types: g.map((p) => p[1]), subset_rows: rows }
      : { laws: rows.length, type: g[0][1] };
    g.forEach((p) => { const k = Math.round(p[2] * 0.3); cells[g.length > 1 ? 's' + b + '/' + p[0] + ':' + p[1] : 's' + b] = { n: p[2], s1: k, s2: k }; });
  });
  const page = benchCore(CAT), cs = Object.keys(CAT), of = (c) => cells[c] || null;
  page.reCombine(page.byBench(cs, of), 'rate');   // the first call counts each set's types
  const t3 = performance.now();
  const whole = page.reCombine(page.byBench(cs, of), 'rate');
  const t4 = performance.now();
  expect([whole.S, whole.U, whole.n]).toEqual([112, 207, 14261]);
  Object.values(whole.types).forEach((x) => expect(Math.abs(x - 0.25)).toBeLessThan(1e-12));
  expect(t4 - t3).toBeLessThan(50);
});

// The main results use the square-root weights only: the weighting sensitivity is a separate analysis (srbf analyze
// --weighting-sensitivity), so no view shows other weightings or marks what depends on them.
test('the main results show no weighting sensitivity', async ({ page }) => {
  const errors = collectErrors(page);
  for (const view of ['table&rows=cats&pm=budget&r=4096', 'table&rows=rungs', 'ranks', 'paired']) {
    await page.goto('/explorer.html?release=2026-09&v=' + view + '&p=numeric_recovery_val&c=all&m=PySR,T8-20M,T8-120M');
    await expect(page.locator(V2 + ' .v2view')).toBeVisible({ timeout: 15000 });
    await expect(page.locator(V2 + ' tr.v2sens, ' + V2 + ' .v2weigh')).toHaveCount(0);
    expect(await page.locator(V2).innerText()).not.toMatch(/each benchmark equal|each problem equal|depends on weighting/i);
  }
  const src = readFileSync(new URL('../explorer_v2.js', import.meta.url), 'utf8');
  expect(src).not.toMatch(/Q_SENSITIVITY|depends on weighting|each benchmark equal/);
  expect(errors).toEqual([]);
});

// ---- Benchmarks > subsets: the units of every average --------------------------------------------------------------
// A benchmark published as several problem sets (for licence or format reasons) has them as its subsets: problems
// within subsets within benchmarks, every problem once. The page's grouping (byBench) is cut out with reCombine and run
// on stand-in sets, then on the release with two of its sets declared one benchmark, against what the page shows.
function benchCore(CAT) {
  const src = readFileSync(new URL('../explorer_v2.js', import.meta.url), 'utf8');
  const a = src.indexOf('  function benchOf('), b = src.indexOf('  function binVal(');
  expect(a).toBeGreaterThan(0); expect(b).toBeGreaterThan(a);
  return new Function('CAT', src.slice(a, b) + '\nreturn { byBench: byBench, reCombine: reCombine, benchText: benchText, unitsOf: unitsOf, benchTypes: benchTypes };')(CAT);
}

test('the problem sets of one benchmark are its subsets, and a set split into subsets is read subset by subset', () => {
  const sets = { feynman: { n: 100, s1: 40, s2: 40 }, 'feynman-points': { n: 20, s1: 2, s2: 2 }, nguyen: { n: 12, s1: 9, s2: 9 },
    keijzer: { n: 15, s1: 3, s2: 3 }, empty: { n: 0 }, 'srsd/easy': { n: 30, s1: 20, s2: 20 }, 'srsd/hard': { n: 30, s1: 4, s2: 4 }, srsd: { n: 60, s1: 24, s2: 24 } };
  const cs = ['feynman', 'feynman-points', 'nguyen', 'keijzer', 'empty', 'srsd'], of = (c) => sets[c];
  const split = benchCore({ feynman: { benchmark: 'feynman' }, 'feynman-points': { benchmark: 'feynman' }, nguyen: {}, keijzer: { benchmark: 'keijzer' },
    srsd: { benchmark: 'srsd', subsets: ['easy', 'hard'] } });
  const own = benchCore({});
  expect(split.byBench(cs, of).map((g) => g.map((q) => [q.b, q.u, q.n, q.s1]))).toEqual([
    [['feynman', 'feynman', 100, 40], ['feynman', 'feynman-points', 20, 2]], [['nguyen', 'nguyen', 12, 9]], [['keijzer', 'keijzer', 15, 3]],
    [['srsd', 'easy', 30, 20], ['srsd', 'hard', 30, 4]]]);
  expect(split.unitsOf('srsd')).toEqual([['srsd/easy', 'easy', 'untyped'], ['srsd/hard', 'hard', 'untyped']]);
  for (const scale of ['rate', 'normal']) {
    const got = split.reCombine(split.byBench(cs, of), scale);
    const want = split.reCombine([[sets.feynman, sets['feynman-points']], [sets.nguyen], [sets.keijzer], [sets['srsd/easy'], sets['srsd/hard']]], scale);   // nested by hand
    expect([got.S, got.n, got.mu, got.lo, got.hi]).toEqual([4, 207, want.mu, want.lo, want.hi]);
    // every set its own benchmark of one subset (a release without the fields): exactly the average over the sets
    const plain = own.reCombine(cs.map(of), scale), same = own.reCombine(own.byBench(cs, of), scale);
    expect([same.S, same.n, same.mu, same.lo, same.hi]).toEqual([plain.S, plain.n, plain.mu, plain.lo, plain.hi]);
    expect(got.mu).not.toBe(plain.mu);
  }
  // a set the release splits into subsets without cells per subset is taken whole
  const whole = benchCore({ srsd: { subsets: ['easy', 'hard'] } });
  expect(whole.byBench(['srsd'], (c) => (c === 'srsd' ? sets.srsd : null)).map((g) => g.map((q) => [q.u, q.n]))).toEqual([[['srsd', 60]]]);
  expect([own.benchText(1), own.benchText(29), own.benchText(29, 29), own.benchText(3, 5)]).toEqual(['1 benchmark', '29 benchmarks', '29 benchmarks', '3 benchmarks, 5 subsets']);
  expect(split.reCombine(split.byBench(cs, of), 'normal').U).toBe(6);   // feynman's two, nguyen, keijzer, srsd's two
});

test('the problem types count equally, a set split by type is read part by part, and one type is the square-root average', () => {
  // srsd: 60 problems in two subsets, its easy half scientific and its hard half measured, hard in two parts by type;
  // nguyen handcrafted, keijzer measured
  const sets = { 'srsd/easy': { n: 30, s1: 20, s2: 20 }, 'srsd/hard:scientific': { n: 10, s1: 4, s2: 4 }, 'srsd/hard:measured': { n: 20, s1: 1, s2: 1 },
    nguyen: { n: 12, s1: 9, s2: 9 }, keijzer: { n: 15, s1: 3, s2: 3 } };
  const rows = [].concat(Array(30).fill(0), Array(10).fill(1), Array(20).fill(2));
  const CAT = { srsd: { laws: 60, subsets: ['easy', 'hard:scientific', 'hard:measured'], subset_names: ['easy', 'hard', 'hard'],
    subset_types: ['scientific', 'scientific', 'measured'], subset_rows: rows }, nguyen: { laws: 12, type: 'handcrafted' }, keijzer: { laws: 15, type: 'measured' } };
  const core = benchCore(CAT), cs = ['srsd', 'nguyen', 'keijzer'], of = (c) => sets[c] || null;
  expect(core.unitsOf('srsd')).toEqual([['srsd/easy', 'easy', 'scientific'], ['srsd/hard:scientific', 'hard', 'scientific'], ['srsd/hard:measured', 'hard', 'measured']]);
  const bt = core.benchTypes(cs);
  expect([bt.T, bt.tsize.srsd]).toEqual([3, { scientific: 40, measured: 20 }]);
  const g = core.byBench(cs, of);
  expect(g.map((x) => x.map((q) => [q.b, q.u, q.t, q.n]))).toEqual([[['srsd', 'easy', 'scientific', 30], ['srsd', 'hard', 'scientific', 10], ['srsd', 'hard', 'measured', 20]],
    [['nguyen', 'nguyen', 'handcrafted', 12]], [['keijzer', 'keijzer', 'measured', 15]]]);
  const f = core.reCombine(g, 'rate');
  // scientific: srsd alone, 1/3; handcrafted: nguyen alone, 1/3; measured: srsd 20 / sqrt(60) against keijzer 15 / sqrt(15)
  const a = 20 / Math.sqrt(60), b = 15 / Math.sqrt(15), want = (24 / 40 + 9 / 12 + (a * 1 / 20 + b * 3 / 15) / (a + b)) / 3;
  expect(Math.abs(f.mu - want)).toBeLessThan(1e-12);
  expect(Math.abs(f.w[0] - (1 / 3 + a / (a + b) / 3))).toBeLessThan(1e-12);
  expect(Object.keys(f.types).sort()).toEqual(['handcrafted', 'measured', 'scientific']);
  // one type among the selection: the square-root average over the benchmarks, whatever the types are called
  const one = benchCore({ nguyen: { laws: 12, type: 'measured' }, keijzer: { laws: 15, type: 'measured' } }), plain = benchCore({ nguyen: { laws: 12 }, keijzer: { laws: 15 } });
  const x = one.reCombine(one.byBench(['nguyen', 'keijzer'], of), 'rate'), y = plain.reCombine(plain.byBench(['nguyen', 'keijzer'], of), 'rate');
  expect([x.mu, x.lo, x.hi, x.types]).toEqual([y.mu, y.lo, y.hi, undefined]);
});

test('two problem sets declared one benchmark are its subsets in the explorer\'s averages, and keep their own rows', async ({ page }) => {
  const errors = collectErrors(page);
  const text = readFileSync(new URL('../data/2026-09/results.js', import.meta.url), 'utf8');
  const D = new Function('window', text + '\nreturn window.RESULTS_V2;')({});
  const pair = ['feynman', 'feynman-bonus'], m = 'e2e', r = '16', key = 'numeric_recovery_val';
  const cs = D.catalogs.map((c) => c.key), of = (c) => { const t = D.cells[m][c][r].m[key]; return { n: t[0], s1: t[1], s2: t[2] }; };
  const CAT = {}; D.catalogs.forEach((c) => { CAT[c.key] = pair.includes(c.key) ? { benchmark: 'feynman' } : {}; });
  const merged = benchCore(CAT), apart = benchCore({});
  const want = merged.reCombine(merged.byBench(cs, of), 'rate'), plain = apart.reCombine(apart.byBench(cs, of), 'rate');
  const pct = (x) => (100 * x).toFixed(1) + ' %';
  expect(want.S).toBe(cs.length - 1);
  expect(pct(want.mu)).not.toBe(pct(plain.mu));   // the nesting moves the shown number, so this test can fail
  await page.route('**/data/2026-09/results.js', async (route) => {
    const res = await route.fetch();
    const add = `;window.RESULTS_V2.catalogs.forEach(function (c) { if (${JSON.stringify(pair)}.indexOf(c.key) >= 0) { c.benchmark = "feynman"; } });`;
    await route.fulfill({ response: res, body: (await res.text()) + add });
  });
  await page.goto(`/explorer.html?release=2026-09&v=table&rows=rungs&p=${key}&x=rung&m=${m}&c=all`);
  const row = page.locator(V2 + ' .v2table tbody tr').filter({ has: page.locator('td:first-child', { hasText: new RegExp('^' + r + '$') }) });
  await expect(row).toBeVisible({ timeout: 15000 });
  await expect(row.locator('td').nth(2)).toContainText(pct(want.mu));
  // the per-set rows stay one per problem set: a split benchmark's sets are shown on their own
  await page.goto(`/explorer.html?release=2026-09&v=table&rows=cats&p=${key}&pm=budget&r=${r}&m=${m}&c=all`);
  for (const c of pair) { await expect(page.locator(V2 + ' .v2table tbody td:first-child', { hasText: new RegExp('^' + c + '$') })).toHaveCount(1); }
  expect(errors).toEqual([]);
});

test('a release that types its problems counts the types the same in the explorer\'s averages', async ({ page }) => {
  const errors = collectErrors(page);
  const text = readFileSync(new URL('../data/2026-09/results.js', import.meta.url), 'utf8');
  const D = new Function('window', text + '\nreturn window.RESULTS_V2;')({});
  const m = 'e2e', r = '16', key = 'numeric_recovery_val';
  const kindOf = { physics: 'scientific', classical: 'handcrafted', synthetic: 'synthetic' };
  const cs = D.catalogs.map((c) => c.key), of = (c) => { const t = D.cells[m][c][r].m[key]; return { n: t[0], s1: t[1], s2: t[2] }; };
  const typedCat = {}, plainCat = {};
  D.catalogs.forEach((c) => { typedCat[c.key] = { laws: c.laws, type: kindOf[c.group] }; plainCat[c.key] = { laws: c.laws }; });
  const typed = benchCore(typedCat), plain = benchCore(plainCat);
  const want = typed.reCombine(typed.byBench(cs, of), 'rate'), base = plain.reCombine(plain.byBench(cs, of), 'rate');
  const pct = (x) => (100 * x).toFixed(1) + ' %';
  expect(Object.keys(want.types).sort()).toEqual(['handcrafted', 'scientific', 'synthetic']);
  expect(pct(want.mu)).not.toBe(pct(base.mu));   // the types move the shown number, so this test can fail
  await page.route('**/data/2026-09/results.js', async (route) => {
    const res = await route.fetch();
    const add = `;window.RESULTS_V2.catalogs.forEach(function (c) { c.type = ${JSON.stringify(kindOf)}[c.group]; });`;
    await route.fulfill({ response: res, body: (await res.text()) + add });
  });
  await page.goto(`/explorer.html?release=2026-09&v=table&rows=rungs&p=${key}&x=rung&m=${m}&c=all`);
  const row = page.locator(V2 + ' .v2table tbody tr').filter({ has: page.locator('td:first-child', { hasText: new RegExp('^' + r + '$') }) });
  await expect(row).toBeVisible({ timeout: 15000 });
  await expect(row.locator('td').nth(2)).toContainText(pct(want.mu));
  // the curves and the distributions draw with the typed weights too, without errors
  for (const view of ['curves', 'dist', 'ranks', 'paired', 'corr']) {
    await page.goto(`/explorer.html?release=2026-09&v=${view}&p=log10_fvu_val&x=rung&m=${m},PySR&c=all`);
    await expect(page.locator(V2 + ' .v2view')).toBeVisible({ timeout: 15000 });
  }
  expect(errors).toEqual([]);
});

test('a problem set the release splits into subsets is averaged subset by subset in the explorer', async ({ page }) => {
  const errors = collectErrors(page);
  const text = readFileSync(new URL('../data/2026-09/results.js', import.meta.url), 'utf8');
  const D = new Function('window', text + '\nreturn window.RESULTS_V2;')({});
  const m = 'e2e', r = '16', key = 'numeric_recovery_val', t = D.cells[m].feynman[r].m[key];
  // feynman's problems in two subsets that differ: the first half solved far more often than the second
  const half = Math.floor(t[0] / 2), a = [half, Math.min(half, t[1]), Math.min(half, t[1])], b = [t[0] - half, t[1] - a[1], t[1] - a[1]];
  const parts = { 'feynman/a': { [r]: { state: 'complete', d: 1, n: a[0], ok: a[0], m: { [key]: a } } }, 'feynman/b': { [r]: { state: 'complete', d: 1, n: b[0], ok: b[0], m: { [key]: b } } } };
  const cs = D.catalogs.map((c) => c.key), cells = Object.assign({}, D.cells[m], parts);
  const of = (c) => { const x = cells[c] && cells[c][r], u = x && x.m[key]; return u ? { n: u[0], s1: u[1], s2: u[2] } : null; };
  const CAT = {}; D.catalogs.forEach((c) => { CAT[c.key] = c.key === 'feynman' ? { subsets: ['a', 'b'] } : {}; });
  const want = benchCore(CAT).reCombine(benchCore(CAT).byBench(cs, of), 'rate'), plain = benchCore({}).reCombine(benchCore({}).byBench(cs, of), 'rate');
  const pct = (x) => (100 * x).toFixed(1) + ' %';
  expect(want.S).toBe(cs.length); expect(want.U).toBe(cs.length + 1);
  expect(Math.abs(want.mu - plain.mu)).toBeLessThan(1e-12);   // the subsets are strata: the mean is over the problems,
  expect(want.hi - want.lo).toBeLessThan(plain.hi - plain.lo);   // and they take the difference between them out of the interval
  await page.route('**/data/2026-09/results.js', async (route) => {
    const res = await route.fetch();
    const add = `;(function (D) { D.catalogs.forEach(function (c) { if (c.key === "feynman") { c.subsets = ["a", "b"]; c.subset_rows = []; } });
      Object.assign(D.cells[${JSON.stringify(m)}], ${JSON.stringify(parts)}); })(window.RESULTS_V2);`;
    await route.fulfill({ response: res, body: (await res.text()) + add });
  });
  await page.goto(`/explorer.html?release=2026-09&v=table&rows=rungs&p=${key}&x=rung&m=${m}&c=all`);
  const row = page.locator(V2 + ' .v2table tbody tr').filter({ has: page.locator('td:first-child', { hasText: new RegExp('^' + r + '$') }) });
  await expect(row).toBeVisible({ timeout: 15000 });
  await expect(row.locator('td').nth(2)).toContainText(pct(want.mu));
  // the problem set keeps its one row, its value the average over its two subsets
  await page.goto(`/explorer.html?release=2026-09&v=table&rows=cats&p=${key}&pm=budget&r=${r}&m=${m}&c=all`);
  await expect(page.locator(V2 + ' .v2table tbody td:first-child', { hasText: /^feynman$/ })).toHaveCount(1);
  await expect(page.locator(V2 + ' .v2table tbody td:first-child', { hasText: /feynman\/a/ })).toHaveCount(0);
  // the tooltips count the subsets where a benchmark has more than one
  await page.goto(`/explorer.html?release=2026-09&v=curves&p=${key}&x=rung&m=${m}&c=all`);
  const n = D.catalogs.length;
  await expect(page.locator(V2 + ' svg.v2chart title', { hasText: new RegExp(n + ' benchmarks, ' + (n + 1) + ' subsets') }).first()).toBeAttached({ timeout: 15000 });
  expect(errors).toEqual([]);
});

// ---- Positions between budgets -------------------------------------------------------------------------------------
// Tables, problem sets and distributions read every method at one budget or one time, anywhere on a slider. Between two
// budgets a method was run at, every sum of a problem set is blended in the logarithm of the position; nothing is
// extrapolated. The page's code is cut out and run on a fixture with known sums.
test('a method between two of its budgets is read by blending them in the logarithm of the position', () => {
  const src = readFileSync(new URL('../explorer_v2.js', import.meta.url), 'utf8');
  const a = src.indexOf('  // ---- positions between the budgets'), b = src.indexOf('  function hasRung(');
  expect(a).toBeGreaterThan(0); expect(b).toBeGreaterThan(a);
  const D = { cells: { A: { s: {
    '1': { state: 'complete', d: 2, n: 100, ok: 90, m: { rate: [100, 10, 10] }, a: { f1: [90, 90, 45, 30] }, e: { f1: 90 } },
    '4': { state: 'complete', d: 2, n: 100, ok: 98, m: { rate: [100, 30, 30] }, a: { f1: [98, 98, 70, 60] }, e: { f1: 98 } },
    '16': { state: 'running', n: 3, m: {} } } } } };
  const times = { 1: 0.5, 4: 2 };
  const addHist = (acc, hc) => { hc.forEach((pt) => { acc[pt[0]] += pt[1]; }); };
  const core = new Function('D', 'state', 'refTime', 'addHist', src.slice(a, b) + '\nBETWEEN = true;\nreturn { cell: cell, histCell: histCell, posText: posText };')(
    D, { pm: 'budget', rung: 2, pt: null }, (m, r) => times[String(r)] || null, addHist);
  const r9 = (xs) => xs.map((x) => +x.toFixed(9));
  const mid = core.cell('A', 's', 2);                               // log 2 lies halfway between log 1 and log 4
  expect(mid.between).toEqual([1, 4]);
  expect(r9(mid.m.rate)).toEqual([100, 20, 20]);
  expect(r9(mid.a.f1)).toEqual([94, 94, 57.5, 45]);
  expect(+mid.ok.toFixed(9)).toBe(94); expect(+mid.e.f1.toFixed(9)).toBe(94);
  expect(core.cell('A', 's', 4)).toBe(D.cells.A.s['4']);            // a budget it was run at reads exactly as measured
  expect(core.cell('A', 's', 8)).toBeNull();                        // nothing is extrapolated; an unfinished budget is no point
  expect(core.cell('A', 's', 0.5)).toBeNull();
  expect(+core.cell('A', 's', Math.pow(4, 0.25)).m.rate[1].toFixed(9)).toBe(15);   // a quarter of the way
  const byTime = core.cell('A', 's', 't1');                         // 1 s lies halfway between 0.5 s and 2 s on a log scale
  expect(byTime.between).toEqual([1, 4]); expect(+byTime.m.rate[1].toFixed(9)).toBe(20);
  expect(core.cell('A', 's', 't2')).toBe(D.cells.A.s['4']);
  expect(core.cell('A', 's', 't4')).toBeNull();
  expect(core.histCell({ nb: 3, cells: { A: { s: { 1: [[0, 10]], 4: [[2, 10]] } } } }, 'A', 's', 2)).toEqual([5, 0, 5]);
  expect(core.posText(1448.15)).toBe('budget 1,448'); expect(core.posText('t2.5')).toBe('2.5 s per problem');
});

test('the slider reads every method between its budgets, marks it, and reads by time too', async ({ page }) => {
  const errors = collectErrors(page);
  await page.goto('/explorer.html?release=2026-09&v=matrix&m=T8-20M&r=1448');
  const val = page.locator(V2 + ' .v2viewbar .v2posval');
  await expect(val).toHaveValue('1,448');
  await expect(page.locator(V2 + ' .v2view')).toContainText('Interpolated: Flash-ANSR T8-20M between budgets 1,024 and 2,048.');
  await expect(page.locator(V2 + ' .v2view .v2matrix .v2tween').first()).toBeVisible();   // and every such number carries the mark
  const slider = page.locator(V2 + ' .v2viewbar input.v2pos');
  await slider.evaluate((el) => { el.value = String(0.37 * (+el.max)); el.dispatchEvent(new Event('input', { bubbles: true })); el.dispatchEvent(new Event('change', { bubbles: true })); });
  await expect.poll(() => new URL(page.url()).searchParams.get('r')).not.toBe('1448');
  await page.locator(V2 + ' .v2viewbar button[data-set="pm:time"]').click();
  await expect(page.locator(V2 + ' .v2viewbar .v2posunit')).toHaveText('s');
  await expect(page.locator(V2 + ' .v2view')).toContainText('s per problem');
  expect(new URL(page.url()).searchParams.get('pm')).toBe('time');
  await page.locator(V2 + ' .v2viewbar .v2stepbtn[aria-label="longer time"]').click();
  expect(+new URL(page.url()).searchParams.get('pt')).toBeGreaterThan(0);
  expect(errors).toEqual([]);
});

test('a method outside the budgets it was run at has no value there, and says where it runs', async ({ page }) => {
  await page.goto('/explorer.html?release=2026-09&v=matrix&m=e2e,T8-20M&r=1448');
  await expect(page.locator(V2 + ' .v2view')).toContainText('E2E 93M has no value at budget 1,448 (it runs at budgets 1 to 256).');
  for (const v of ['matrix', 'dist&dm=log10_fvu_val', 'dist&dm=numeric_recovery_val', 'table&rows=cats']) {   // by time, every note speaks in seconds
    await page.goto('/explorer.html?release=2026-09&v=' + v + '&pm=time&pt=0.05');
    await expect(page.locator(V2 + ' .v2posunit')).toHaveText('s');
    await expect(page.locator(V2 + ' .v2view')).not.toContainText(/budget t\d/);
  }
});

test('Ranks and Paired differences read every method at the position, between its budgets too', async ({ page }) => {
  await page.goto('/explorer.html?release=2026-09&v=ranks&pm=budget&r=1448&m=T8-20M,T8-120M');
  const rows = page.locator(V2 + ' .v2ranktable tbody tr');
  await expect(rows).toHaveCount(2, { timeout: 20000 });
  for (const i of [0, 1]) { await expect(rows.nth(i).locator('td:nth-child(2)')).toHaveText('≈ 1,024 – 2,048'); }
  await expect(page.locator(V2 + ' .v2view svg.v2rankchart')).toHaveAttribute('aria-label', /budget 1,448/);
  await page.goto('/explorer.html?release=2026-09&v=paired&p=numeric_recovery_val&pm=budget&r=1448&m=T8-20M,T8-120M&b=T8-20M');
  const table = page.locator(V2 + ' .v2table').last();
  await expect(table).toContainText('at budget 1,448', { timeout: 20000 });
  await expect(table.locator('tbody tr').first().locator('td').nth(1)).toContainText(/pp/);   // a contrast, not a dash
});

// The numbers themselves, against Python: tests/fixtures/pairpos holds three methods' per-problem files on feynman and the
// exporter's cells along the slots (scripts/site_pairpos_fixture.py), and expected.json what the exporter's code and the
// page's pooling (src/srbf/aggregate.py, loaded by scripts/site_averaging.py) give at four positions: at budgets two of them ran and the third did
// not, between budgets for all three, and at a time.
const PAIRPOS = new URL('./fixtures/pairpos/', import.meta.url);
const PAIRPOS_EXPECTED = JSON.parse(readFileSync(new URL('expected.json', PAIRPOS), 'utf8'));
async function routePairpos(page) {
  await page.route('**/data/2026-09/results.js', async (route) => {
    const res = await route.fetch();
    await route.fulfill({ response: res, body: (await res.text()) + readFileSync(new URL('index.js', PAIRPOS), 'utf8') });
  });
  await page.route(/\/data\/2026-09\/(pv|ranks|paired)\/.*\.js$/, (route) => {
    const rel = route.request().url().split('/data/2026-09/')[1];
    let body = null; try { body = readFileSync(new URL(rel, PAIRPOS), 'utf8'); } catch (e) { body = null; }
    return body === null ? route.fulfill({ status: 404, body: '' }) : route.fulfill({ contentType: 'text/javascript', body });
  });
}
test('Ranks and Paired differences at a position show what the exporter computes there', async ({ page }) => {
  const errors = collectErrors(page);
  await routePairpos(page);
  const label = { 'T8-20M': 'Flash-ANSR T8-20M', PySR: 'PySR', dsr: 'DSR' };
  const pp = (d) => (d >= 0 ? '+' : '') + (100 * d).toFixed(1) + ' pp';
  for (const [pos, want] of Object.entries(PAIRPOS_EXPECTED.positions)) {
    const at = pos.charAt(0) === 't' ? 'pm=time&pt=' + pos.slice(1) : 'pm=budget&r=' + pos;
    await page.goto('/explorer.html?release=2026-09&v=ranks&rm=log10_fvu_val&c=feynman&m=T8-20M,PySR,dsr&' + at);
    const h2h = page.locator(V2 + ' .v2h2h');
    await expect(h2h.locator('tbody tr'), pos).toHaveCount(3, { timeout: 20000 });
    const cols = (await h2h.locator('thead th').allTextContents()).map((t) => t.trim());
    for (const [pair, e] of Object.entries(want.chance_to_beat)) {
      const [a, b] = pair.split('|');
      const row = h2h.locator('tbody tr').filter({ has: page.locator('td:first-child', { hasText: new RegExp('^' + label[a] + '$') }) });
      const cell = row.locator('td').nth(cols.indexOf(label[b]));
      await expect(cell, pos + ' ' + pair).toContainText((100 * e.p).toFixed(1) + ' % [' + (100 * e.lo).toFixed(0) + ', ' + (100 * e.hi).toFixed(0) + ']');
    }
    await page.goto('/explorer.html?release=2026-09&v=paired&p=numeric_recovery_val&b=PySR&c=feynman&m=T8-20M,PySR,dsr&' + at);
    const row = page.locator(V2 + ' .v2table').last().locator('tbody tr').filter({ hasText: label['T8-20M'] });
    const w = want.paired;
    await expect(row.locator('td').nth(1), pos + ' paired').toHaveText(pp(w.v) + ' [' + pp(w.lo) + ', ' + pp(w.hi) + ']', { timeout: 20000 });
    await expect(row.locator('td').nth(2)).toHaveText(w.p < 0.001 ? '< 0.001' : w.p.toFixed(3));
    await expect(row.locator('td').nth(3)).toHaveText(w.wins + ' / ' + w.losses + ' of ' + w.n);
  }
  expect(errors).toEqual([]);
});

test('the slider is continuous, and its arrows step to the budgets the shown methods were run at', async ({ page }) => {
  await page.goto('/explorer.html?release=2026-09&v=matrix&m=T8-20M&r=1024');
  const slider = page.locator(V2 + ' .v2viewbar input.v2pos'), val = page.locator(V2 + ' .v2viewbar .v2posval');
  await slider.evaluate((el) => {   // just past 1,024: the position stays where it was put
    const lo = +el.dataset.lo, hi = +el.dataset.hi; el.value = String(Math.log(1100 / lo) / Math.log(hi / lo));
    el.dispatchEvent(new Event('input', { bubbles: true })); el.dispatchEvent(new Event('change', { bubbles: true }));
  });
  await expect(val).toHaveValue('1,100');
  expect(+new URL(page.url()).searchParams.get('r')).toBeCloseTo(1100, 0);
  await page.locator(V2 + ' .v2viewbar .v2stepbtn[aria-label="larger budget"]').click();
  await expect(val).toHaveValue('2,048');
  await page.locator(V2 + ' .v2viewbar .v2stepbtn[aria-label="smaller budget"]').click();
  await expect(val).toHaveValue('1,024');
});

// ---- One position for every display (owner 2026-10-05) ----------------------------------------------------------------
// Every display but Curves reads every method at one position: a time per problem by default, the one budget every
// method shares, or a budget. Any position on the slider or typed into its box is taken exactly; the arrows (buttons
// and arrow keys) step to the next of the release's time limits, or to the next budget a shown method was run at.
test('every display but Curves carries the position, and time is the default', async ({ page }) => {
  for (const v of ['table&rows=cats', 'matrix', 'dist', 'corr', 'ranks', 'paired', 'preds']) {
    await page.goto('/explorer.html?release=2026-09&v=' + v);
    await expect(page.locator(V2 + ' .v2view input.v2pos'), v).toBeVisible({ timeout: 15000 });
    await expect(page.locator(V2 + ' .v2view button[data-set="pm:time"]'), v).toHaveAttribute('aria-pressed', 'true');
    await expect(page.locator(V2 + ' .v2view .v2posunit'), v).toHaveText('s');
    expect(new URL(page.url()).searchParams.get('pm'), v).toBe('time');
  }
  await page.goto('/explorer.html?release=2026-09&v=curves');
  await expect(page.locator(V2 + ' .v2view svg.v2chart').first()).toBeVisible({ timeout: 15000 });
  await expect(page.locator(V2 + ' input.v2pos')).toHaveCount(0);
});

test('a time or a budget typed into the box is taken as typed, and the arrows step to the time limits', async ({ page }) => {
  await page.goto('/explorer.html?release=2026-09&v=matrix&m=T8-20M&pm=time&pt=4.2');
  const val = page.locator(V2 + ' .v2viewbar .v2posval'), url = () => new URL(page.url()).searchParams;
  await expect(val).toHaveValue('4.2', { timeout: 15000 });
  await page.locator(V2 + ' .v2viewbar .v2stepbtn[aria-label="longer time"]').click();
  await expect(val).toHaveValue('10'); expect(url().get('pt')).toBe('10');
  await page.locator(V2 + ' .v2viewbar .v2stepbtn[aria-label="shorter time"]').click();
  await expect(val).toHaveValue('3');
  await val.fill('7.25'); await val.press('Enter');
  await expect.poll(() => url().get('pt')).toBe('7.25');
  await expect(val).toHaveValue('7.25');
  const slider = page.locator(V2 + ' .v2viewbar input.v2pos');   // the arrow keys step as the buttons do, and keep the focus
  await slider.focus(); await page.keyboard.press('ArrowRight');
  await expect.poll(() => url().get('pt')).toBe('10');
  await expect(slider).toBeFocused();
  await page.keyboard.press('ArrowLeft'); await page.keyboard.press('ArrowLeft');
  await expect.poll(() => url().get('pt')).toBe('1');
  await page.locator(V2 + ' .v2viewbar button[data-set="pm:budget"]').click();   // by budget, a typed budget stays as typed
  await val.fill('1,100'); await val.press('Enter');
  await expect.poll(() => url().get('r')).toBe('1100');
  await expect(page.locator(V2 + ' .v2view')).toContainText('Interpolated: Flash-ANSR T8-20M between budgets 1,024 and 2,048.');
});

test('a link written before every display read at one position opens where it pointed', async ({ page }) => {
  const val = page.locator(V2 + ' .v2viewbar .v2posval'), unit = page.locator(V2 + ' .v2viewbar .v2posunit');
  await page.goto('/explorer.html?release=2026-09&v=ranks&x=time&t=t10');   // Ranks and Correlations kept their mode in x, a time limit in t
  await expect(val).toHaveValue('10', { timeout: 15000 }); await expect(unit).toHaveText('s');
  await page.goto('/explorer.html?release=2026-09&v=corr&x=rung&r=16');
  await expect(val).toHaveValue('16', { timeout: 15000 }); await expect(unit).toHaveCount(0);
  await page.goto('/explorer.html?release=2026-09&v=dist&x=time&r=16');      // a display read at a budget when its link had no pm
  await expect(val).toHaveValue('16', { timeout: 15000 }); await expect(unit).toHaveCount(0);
});

test('Correlations between two budgets draw the runs of both, and the legend names the two', async ({ page }) => {
  const count = async (r) => {
    await page.goto(`/explorer.html?release=2026-09&v=corr&cv=points&cx=mdl_ratio&cy=log10_fvu_val&m=T8-20M&c=feynman&pm=budget&r=${r}`);
    const hint = page.locator(V2 + ' .v2view p.v2hint', { hasText: 'One point per run' });
    await expect(hint).toBeVisible({ timeout: 15000 });
    return +(await hint.textContent()).match(/One point per run, ([\d,]+) in all/)[1].replace(/,/g, '');
  };
  const lo = await count(1024), hi = await count(2048), mid = await count(1448);
  expect(lo).toBeGreaterThan(0); expect(mid).toBe(lo + hi);
  await expect(page.locator(V2 + ' .v2view svg.v2corr')).toContainText('≈ budgets 1,024–2,048');
});

test('Predictions show each method at its last budget within the position, and name it', async ({ page }) => {
  const at = page.locator(V2 + ' .v2predtable tbody tr td.v2predat').first();
  await page.goto('/explorer.html?release=2026-09&v=preds&ps=feynman&pr=1&pn=1&m=T8-20M&pm=budget&r=1500');
  await expect(at).toHaveText('1,024', { timeout: 15000 });
  await page.goto('/explorer.html?release=2026-09&v=preds&ps=feynman&pr=1&pn=1&m=T8-20M&pm=time&pt=5');   // budget 1,024 takes 5.02 s
  await expect(at).toHaveText('512 2.59 s', { timeout: 15000 });
  await expect(page.locator(V2 + ' .v2view')).toContainText('from its last budget that takes at most 5 s per problem');
});

// ---- Shown, faded and hidden methods --------------------------------------------------------------------------------
test('the headline shows three methods in full, hides the smaller Flash-ANSR models and fades the rest; a legend click cycles one, for this visit only', async ({ page }) => {
  await page.setViewportSize({ width: 1400, height: 900 });
  await page.goto('/');
  const chart = page.locator('.headline-v2 svg.v2chart').first();
  await expect(chart).toBeVisible();
  const item = (k) => chart.locator('[data-cycle="' + k + '"]');
  for (const k of ['T8-120M', 'T8-120M-pysr', 'PySR']) { await expect(item(k)).toHaveAttribute('data-vis', 'full'); }
  for (const k of ['gpgomea', 'e2e', 'nesymres-100M']) { await expect(item(k)).toHaveAttribute('data-vis', 'dim'); }
  // hidden by default: gone from the plot, still in the legend, where a click brings them back
  for (const k of ['T8-3M', 'T8-20M']) { await expect(item(k)).toHaveAttribute('data-vis', 'hidden'); }
  await item('T8-20M').click();
  await expect(item('T8-20M')).toHaveAttribute('data-vis', 'dim');
  await page.locator('.headline-v2 [data-hlreset]').click();
  await expect(item('T8-20M')).toHaveAttribute('data-vis', 'hidden');
  // a faded method: its colour blended into the background (20 %), fully opaque; a shown one: its colour
  expect(await item('e2e').locator('line').getAttribute('stroke')).toMatch(/^color-mix\(in srgb, #[0-9a-f]{6} 20%, var\(--surface\)\)$/i);
  expect(await item('T8-120M').locator('line').getAttribute('stroke')).toMatch(/^#[0-9a-f]{6}$/i);
  // drawn behind: every faded line comes before every shown one
  const order = await chart.evaluate((svg) => [...svg.querySelectorAll('polyline')].map((l) => l.getAttribute('stroke').startsWith('color-mix')));
  expect(order.indexOf(false)).toBeGreaterThan(0); expect(order.lastIndexOf(true)).toBeLessThan(order.indexOf(false));
  await item('T8-120M').click();
  await expect(item('T8-120M')).toHaveAttribute('data-vis', 'hidden');   // gone from the plot, still in the legend
  await item('T8-120M').click();
  await expect(item('T8-120M')).toHaveAttribute('data-vis', 'dim');
  await item('T8-120M').click();
  await expect(item('T8-120M')).toHaveAttribute('data-vis', 'full');
  await item('PySR').focus(); await page.keyboard.press('Enter');
  await expect(item('PySR')).toHaveAttribute('data-vis', 'hidden');
  await page.locator('.headline-v2 [data-hlreset]').click();
  await expect(item('PySR')).toHaveAttribute('data-vis', 'full');
  await item('PySR').click();
  await page.reload();   // nothing is stored: a new visit starts from the default
  await expect(page.locator('.headline-v2 svg.v2chart').first().locator('[data-cycle="PySR"]')).toHaveAttribute('data-vis', 'full');
});

test('a headline legend keeps its order while a method cycles: shown, hidden, faded and back', async ({ page }) => {
  await page.setViewportSize({ width: 1400, height: 900 });
  await page.goto('/');
  const charts = page.locator('.headline-v2 svg.v2chart');
  await expect(charts.first()).toBeVisible();
  const orders = () => charts.evaluateAll((svgs) => svgs.map((svg) => [...svg.querySelectorAll('[data-cycle]')].map((g) => g.getAttribute('data-cycle'))));
  const before = await orders();
  expect(before.length).toBeGreaterThan(1);
  for (const legend of before) { expect(legend.length).toBeGreaterThan(3); }
  // a method in the middle of every legend, so that moving it would show
  const k = before[0][Math.floor(before[0].length / 2)];
  const next = { full: 'hidden', hidden: 'dim', dim: 'full' };
  let vis = await charts.first().locator('[data-cycle="' + k + '"]').getAttribute('data-vis');
  for (let i = 0; i < 3; i++) {   // through all three states, back to where it started
    vis = next[vis];
    await charts.first().locator('[data-cycle="' + k + '"]').click();
    await expect(charts.first().locator('[data-cycle="' + k + '"]')).toHaveAttribute('data-vis', vis);
    expect(await orders()).toEqual(before);
  }
});

test('on a phone a legend tap keeps the page where it is: the tapped name stays under the finger', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/');
  const charts = page.locator('.headline-v2 svg.v2chart');
  expect(await charts.count()).toBeGreaterThan(1);
  const last = charts.nth((await charts.count()) - 1);           // a chart far below the first one
  const item = last.locator('[data-cycle]').nth(2), k = await item.getAttribute('data-cycle');
  await item.scrollIntoViewIfNeeded();
  const y0 = (await item.boundingBox()).y, s0 = await page.evaluate(() => window.scrollY);
  expect(s0).toBeGreaterThan(400);
  await item.click();
  const again = last.locator('[data-cycle="' + k + '"]');
  await expect(again).toHaveAttribute('data-vis', /.+/);
  expect(Math.abs((await again.boundingBox()).y - y0)).toBeLessThan(2);
  expect(await page.evaluate(() => document.activeElement && document.activeElement.closest('svg') === [...document.querySelectorAll('.headline-v2 svg.v2chart')].pop())).toBe(true);
});

test('in the explorer a box cycles its method: shown, hidden, faded; the faded opacity is set beside them', async ({ page }) => {
  await page.goto('/explorer.html?release=2026-09&v=curves&p=rung~numeric_recovery_val');
  const box = (k) => page.locator(V2 + ' .v2methods input[type=checkbox][data-m="' + k + '"]');
  const dash = (k) => box(k).evaluate((el) => el.indeterminate);
  const m = () => new URL(page.url()).searchParams.get('m').split(',');
  await expect(box('T8-120M')).toBeChecked();
  expect(await dash('e2e')).toBe(true);
  expect(m()).toContain('~e2e');
  for (const k of ['T8-3M', 'T8-20M']) {   // hidden by default: unchecked, not in the link
    await expect(box(k)).not.toBeChecked(); expect(await dash(k)).toBe(false); expect(m()).not.toContain(k); expect(m()).not.toContain('~' + k);
  }
  await box('T8-120M').click();
  await expect(box('T8-120M')).not.toBeChecked(); expect(await dash('T8-120M')).toBe(false); expect(m()).not.toContain('T8-120M');
  await box('T8-120M').click();
  expect(await dash('T8-120M')).toBe(true); expect(m()).toContain('~T8-120M');
  await box('T8-120M').click();
  await expect(box('T8-120M')).toBeChecked(); expect(m()).toContain('T8-120M');
  const keyStroke = (label) => page.locator(V2 + ' .v2main svg.v2chart').first().evaluate((svg, lab) => {
    const t = [...svg.querySelectorAll('text.leg')].find((x) => x.textContent === lab); return t && t.previousElementSibling.getAttribute('stroke'); }, label);
  expect(await keyStroke('E2E 93M')).toMatch(/ 20%, var\(--surface\)\)$/);
  await expect(page.locator(V2 + ' .v2meth:has(input[data-m="e2e"])')).toHaveClass(/v2faded/);   // the row itself is lighter
  await page.locator(V2 + ' .v2fade').evaluate((el) => { el.value = '0.6'; el.dispatchEvent(new Event('input', { bubbles: true })); });
  await expect.poll(() => keyStroke('E2E 93M')).toMatch(/ 60%, var\(--surface\)\)$/);
  expect(new URL(page.url()).searchParams.get('fa')).toBe('0.6');
  // the explorer's setting leaves the headline alone
  await page.setViewportSize({ width: 1400, height: 900 });
  await page.goto('/');
  expect(await page.locator('.headline-v2 svg.v2chart').first().locator('[data-cycle="e2e"] line').getAttribute('stroke')).toMatch(/ 20%, var\(--surface\)\)$/);
});

test('a link carries shown and faded methods', async ({ page }) => {
  await page.goto('/explorer.html?release=2026-09&v=curves&m=T8-120M,~e2e');
  await expect(page.locator(V2 + ' .v2methods input[type=checkbox][data-m="T8-120M"]')).toBeChecked();
  expect(await page.locator(V2 + ' .v2methods input[type=checkbox][data-m="e2e"]').evaluate((el) => el.indeterminate)).toBe(true);
  await expect(page.locator(V2 + ' .v2methods input[type=checkbox][data-m="PySR"]')).not.toBeChecked();
});

// ---- Ranks ---------------------------------------------------------------------------------------------------------
test('the ranks view places the methods, names what it ranks on and how it holds them equal', async ({ page }) => {
  const errors = collectErrors(page);
  await page.goto('/explorer.html?release=2026-09&v=ranks&x=rung&r=16');
  const chart = page.locator(V2 + ' .v2view svg.v2rankchart');
  await expect(chart).toBeVisible({ timeout: 15000 });
  await expect(chart).toHaveAttribute('aria-label', /Average place on .* budget 16/);
  await expect(page.locator(V2 + ' .v2view')).toContainText('pairwise tests');   // pairs are tested one by one, not by a critical difference
  await expect(page.locator(V2 + ' .v2viewbar .v2tag-primary')).toBeVisible();
  // mean ranks: one per ranked method, each within [1, k], and they sum to k (k + 1) / 2 as ranks must
  const ranks = await page.locator(V2 + ' .v2ranktable tbody tr td:nth-child(3)').allTextContents();
  const k = ranks.length;
  expect(k).toBeGreaterThanOrEqual(2);
  const vals = ranks.map(Number);
  for (const v of vals) { expect(v).toBeGreaterThanOrEqual(1); expect(v).toBeLessThanOrEqual(k); }
  expect(Math.abs(vals.reduce((a, b) => a + b, 0) - k * (k + 1) / 2)).toBeLessThan(0.02 * k);
  expect(vals.slice().sort((a, b) => a - b)).toEqual(vals);   // the standings are in order
  // head to head: k x k, and a pair's two shares make 100 % (a tie counts half to each)
  await expect(page.locator(V2 + ' .v2h2h tbody tr')).toHaveCount(k);
  const cell = (r, c) => page.locator(V2 + ` .v2h2h tbody tr:nth-child(${r}) td:nth-child(${c + 1})`).textContent();
  const num = (t) => parseFloat(t);
  const ab = await cell(1, 2), ba = await cell(2, 1);
  expect(Math.abs(num(ab) + num(ba) - 100)).toBeLessThan(0.15);
  // the standings along the ladder
  await expect(page.locator(V2 + ' .v2view svg.v2chart').last()).toContainText('Comparisons won');
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
  expect(overflow).toBeLessThanOrEqual(0);
  expect(errors).toEqual([]);
});

test('ranks follow the selection: another metric, fewer methods, fewer catalogs', async ({ page }) => {
  await page.goto('/explorer.html?release=2026-09&v=ranks&x=rung&r=16');
  const rows = page.locator(V2 + ' .v2ranktable tbody tr');
  await expect(rows.first()).toBeVisible({ timeout: 15000 });
  const k = await rows.count();
  const laws = () => page.locator(V2 + ' .v2view').textContent().then((t) => +t.match(/on ([\d,]+) problems from/)[1].replace(/,/g, ''));
  const all = await laws();
  await page.locator(V2 + ' button[data-act="phys"]').click();
  await expect.poll(laws).toBeLessThan(all);
  await page.locator(V2 + ' button[data-act="all"]').click();
  if (k > 2) {
    await page.locator(V2 + ' .v2methods input[type=checkbox]:checked').first().uncheck();
    await expect(rows).toHaveCount(k - 1);
  }
  // only metrics that can be ranked are offered, and an exploratory one says so
  await page.locator(V2 + ' .v2viewbar .v2pick').click();
  const offered = await page.locator('.v2picker .v2pickitem').count();
  expect(offered).toBe(await page.evaluate(() => window.RESULTS_V2.rank_keys.length));
  await page.locator('.v2picker .v2pickitem[data-k="mdl_ratio"]').click();
  await expect(page.locator(V2 + ' .v2view svg.v2rankchart')).toHaveAttribute('aria-label', /MDL Ratio/);
  await expect(page.locator(V2 + ' .v2viewbar .v2tag-primary')).toHaveCount(0);
  expect(page.url()).toContain('rm=mdl_ratio');
});

test('ranks read every method at the same time per problem on the reference machine when it exists', async ({ page }) => {
  await page.goto('/explorer.html?release=2026-09&v=ranks&pm=time&pt=10');
  if (!(await hasRefTiming(page))) { test.skip(); }
  const chart = page.locator(V2 + ' .v2view svg.v2rankchart');
  await expect(chart).toBeVisible({ timeout: 20000 });
  await expect(chart).toHaveAttribute('aria-label', /10 s per problem/);
  await expect(page.locator(V2 + ' .v2viewbar .v2posunit')).toHaveText('s');
  // every ranked method sits at 10 s: at a budget timed at 10 s, or between two whose times bracket it
  const cells = await page.locator(V2 + ' .v2ranktable tbody tr td:nth-child(2)').evaluateAll((tds) => tds.map((td) => [...td.querySelectorAll('.v2ci-txt')].map((e) => parseFloat(e.textContent))));
  expect(cells.length).toBeGreaterThanOrEqual(2);
  for (const t of cells) {
    if (t.length === 1) { expect(t[0]).toBeCloseTo(10, 0); } else { expect(t.length).toBe(2); expect(Math.min(t[0], t[1])).toBeLessThanOrEqual(10); expect(Math.max(t[0], t[1])).toBeGreaterThanOrEqual(10); }
  }
  await expect(page.locator(V2 + ' .v2view h3.v2h').last()).toHaveText('By time');   // the chart along the times
  await page.locator(V2 + ' .v2viewbar button[data-set="pm:budget"]').click();
  await expect(chart).toHaveAttribute('aria-label', /budget [\d,]+/);
  await expect(page.locator(V2 + ' .v2view h3.v2h').last()).toHaveText('By budget');
});

test('a pooled number appears only where a method has finished every selected catalog', async ({ page }) => {
  // the release payload, with one more method that has finished a single catalog at budget 16: the one corpus that
  // is four fifths of the laws, which is as close to the whole as a part can come
  await page.route('**/data/2026-09/results.js', async (route) => {
    const res = await route.fetch();
    const add = `;(function () { var D = window.RESULTS_V2;
      var donor = D.methods.filter(function (m) { return D.cells[m.key] && Object.keys(D.cells[m.key]).length > 3; })[0];
      var cat = D.catalogs.slice().sort(function (a, b) { return b.laws - a.laws; }).map(function (c) { return c.key; })
        .filter(function (c) { return D.cells[donor.key][c] && D.cells[donor.key][c]['16']; })[0];
      D.methods.push({ key: 'fixture-begun', label: 'Fixture just begun', param: 'draws', budget: 'candidates', color: '#555555', group: 'baseline', provenance: 'upstream_default', selection: '' });
      D.cells['fixture-begun'] = {}; D.cells['fixture-begun'][cat] = { '16': D.cells[donor.key][cat]['16'] }; D.status['fixture-begun'] = [1, 100];
      window.FIXTURE_CAT = cat; })();`;
    await route.fulfill({ response: res, body: (await res.text()) + add });
  });
  await page.goto('/explorer.html?release=2026-09&v=table&rows=rungs&p=numeric_recovery_val&x=rung');
  await expect(page.locator(V2 + ' .v2methods')).toContainText('Fixture just begun');
  const row16 = page.locator(V2 + ' .v2table tbody tr').filter({ has: page.locator('td:first-child', { hasText: /^16$/ }) });
  await expect(row16).toBeVisible({ timeout: 15000 });
  // the others are still pooled over everything, and the newcomer shows nothing at all
  const all = await page.evaluate(() => window.RESULTS_V2.catalogs.length);
  expect(+(await row16.locator('td:nth-child(2)').textContent()).match(/\((\d+) problem sets\)/)[1]).toBe(all);
  await expect(row16.locator('td').last()).toHaveText('');
  await expect(page.locator(V2 + ' .v2view svg circle[fill="var(--surface)"]')).toHaveCount(0);   // no hollow markers anywhere
  // narrowed to the catalog it HAS finished, it is complete there and gets its number
  const cat = await page.evaluate(() => window.FIXTURE_CAT);
  await page.locator(V2 + ' button[data-act="none"]').click();
  await page.locator(V2 + ` .v2cats input[data-c="${cat}"]`).check();
  await expect(row16.locator('td').last()).not.toHaveText('');
  // and it is ranked there, but not over the whole selection
  await page.goto('/explorer.html?release=2026-09&v=ranks&x=rung&r=16&c=all');
  await expect(page.locator(V2 + ' .v2ranktable')).toBeVisible({ timeout: 15000 });
  await expect(page.locator(V2 + ' .v2ranktable')).not.toContainText('Fixture just begun');
  await expect(page.locator(V2 + ' .v2view')).toContainText(/Fixture just begun is not ranked: (it has not finished all selected problem sets|its values per problem are not published)/);
});


// The chart along the budgets reads the exporter's outcomes at every slot. A method without outcomes against another
// there (an overlay sealed before the other's results changed) sits out of that point instead of emptying it.
const PAIR_AT_16 = `var D = window.RESULTS_V2, full = D.methods.map(function (m) { return m.key; }).filter(function (k) { return D.catalogs.every(function (c) { return D.cells[k] && D.cells[k][c.key] && D.cells[k][c.key]['16']; }); });`;
test('a method without outcomes against another sits out of a point along the budgets instead of emptying it', async ({ page }) => {
  await page.route('**/data/2026-09/ranks/log10_fvu_val.js', async (route) => {
    const res = await route.fetch();
    const cut = `;(function () { ${PAIR_AT_16} var R = window.RESULTS_V2_RANKCELLS['2026-09'].log10_fvu_val;
      var key = Object.keys(R).filter(function (p) { var ab = p.split('|'); return full.indexOf(ab[0]) >= 0 && full.indexOf(ab[1]) >= 0; })[0];
      Object.keys(R[key]).forEach(function (c) { delete R[key][c]['16']; });
      window.FIXTURE_PAIR = key.split('|'); })();`;
    await route.fulfill({ response: res, body: (await res.text()) + cut });
  });
  await page.goto('/explorer.html?release=2026-09&v=ranks&pm=budget&r=16&c=all');
  const ladder = page.locator(V2 + ' .v2view svg.v2chart').last();
  await expect(ladder).toContainText('Comparisons won', { timeout: 20000 });
  const pair = await page.evaluate(() => window.FIXTURE_PAIR.map((k) => window.RESULTS_V2.methods.filter((m) => m.key === k)[0].label));
  const text = await ladder.textContent();
  expect(pair.filter((label) => text.indexOf(label + ' at budget 16: wins') >= 0).length).toBe(1);   // one of the two stays at 16
  expect(pair.every((label) => text.indexOf(label + ' at budget 32: wins') >= 0)).toBe(true);        // and both elsewhere
  await expect(page.locator(V2 + ' .v2ranktable tbody tr')).not.toHaveCount(0);                      // the snapshot computes its own
});

test('outcomes an overlay computed against an older bracket of a release method count as missing', async ({ page }) => {
  await page.route('**/data/2026-09/results.js', async (route) => {
    const res = await route.fetch();
    const stale = `;(function () { ${PAIR_AT_16} var a = full[0], b = full[1]; D.slots.basis[a] = {}; D.slots.basis[a][b] = { '16': '00000000' };
      window.FIXTURE_PAIR = [a, b]; })();`;
    await route.fulfill({ response: res, body: (await res.text()) + stale });
  });
  await page.goto('/explorer.html?release=2026-09&v=ranks&pm=budget&r=16&c=all');
  const ladder = page.locator(V2 + ' .v2view svg.v2chart').last();
  await expect(ladder).toContainText('Comparisons won', { timeout: 20000 });
  const pair = await page.evaluate(() => window.FIXTURE_PAIR.map((k) => window.RESULTS_V2.methods.filter((m) => m.key === k)[0].label));
  const text = await ladder.textContent();
  expect(pair.filter((label) => text.indexOf(label + ' at budget 16: wins') >= 0).length).toBe(1);
  expect(pair.every((label) => text.indexOf(label + ' at budget 32: wins') >= 0)).toBe(true);
});

// ---- design contract (2026-09-20): hints, labels, axes, the pinned column, the header ---------------------------
test('no hint opens empty, in any display', async ({ page }) => {
  test.setTimeout(120_000);   // every distinct hint of eight displays is opened one by one
  for (const view of VIEWS) {
    await page.goto(`/explorer.html?release=2026-09&v=${view}&c=all`);
    await expect(page.locator(V2 + ' .v2tab.active')).toHaveAttribute('data-view', view);
    await expect(page.locator(V2 + ' .v2view')).not.toContainText('Loading', { timeout: 20000 });   // a display still fetching redraws under the clicks
    await page.waitForTimeout(600);
    await page.evaluate(() => document.querySelectorAll('.explorer-v2 details').forEach((d) => { d.open = true; }));   // collapsed sections hold hints too
    // every dotted term and every "?" on screen (the headline, the side panel and the display), each distinct one once
    const hints = page.locator('.explorer-v2 .v2term:visible, .explorer-v2 .v2help:visible');
    const n = await hints.count();
    expect(n, view).toBeGreaterThan(0);
    const seen = new Set();
    for (let i = 0; i < n; i++) {
      const h = hints.nth(i);
      const key = (await h.getAttribute('data-term')) || (await h.getAttribute('data-help')) || '';
      if (seen.has(key)) { continue; }
      seen.add(key);
      await h.scrollIntoViewIfNeeded();
      await h.click();
      const pop = page.locator('.v2pop');
      await expect(pop, `${view}: hint ${i} (${key.slice(0, 40)})`).toBeVisible();
      expect((await pop.textContent()).trim().length, `${view}: hint ${i} (${key.slice(0, 40)})`).toBeGreaterThan(20);
      await page.keyboard.press('Escape');
      await expect(pop).toHaveCount(0);
    }
  }
});

test('the text of an option selects the option: hints never sit inside a label', async ({ page }) => {
  await page.goto('/explorer.html?release=2026-09&v=curves');
  await page.locator(V2 + ' label', { hasText: /^\s*median\s*$/ }).click();
  await expect(page.locator(V2 + ' input[name="v2stat"][value="median"]')).toBeChecked();
  await expect(page.locator('.v2pop')).toHaveCount(0);
  for (const view of VIEWS) {
    await page.goto(`/explorer.html?release=2026-09&v=${view}`);
    await expect(page.locator(V2 + ' .v2tab.active')).toHaveAttribute('data-view', view);
    await expect(page.locator(V2 + ' label .v2term, ' + V2 + ' label .v2help, ' + V2 + ' button .v2term, ' + V2 + ' .v2lab .v2term'), view).toHaveCount(0);
  }
});

test('axis ticks are round values with room between their labels', async ({ page }) => {
  await page.setViewportSize({ width: 1360, height: 1000 });
  for (const view of ['curves', 'years', 'dist', 'ranks', 'paired']) {
    await page.goto(`/explorer.html?release=2026-09&v=${view}&c=all`);
    await expect(page.locator(V2 + ' .v2tab.active')).toHaveAttribute('data-view', view);
    await expect(page.locator('.explorer-v2 svg.v2chart').first()).toBeVisible({ timeout: 15000 });
    await page.waitForTimeout(800);
    const report = await page.evaluate(() => {
      const bad = [], num = (t) => parseFloat(t.replace(/\u2212/g, '-').replace(/[^\d.+-]/g, ''));
      const mant = (v) => { const a = Math.abs(v); return a / Math.pow(10, Math.floor(Math.log10(a) + 1e-9)); };
      const near = (a, b) => Math.abs(a - b) < 1e-6 * Math.max(1, Math.abs(a), Math.abs(b));
      // a round axis: equal steps of 1, 2, 2.5 or 5 times a power of ten, or values that are each 1, 2 or 5 times one, or powers of two
      const round = (vs) => {
        if (vs.length < 2) { return true; }
        const d = vs.slice(1).map((v, i) => v - vs[i]);
        if (d.every((x) => near(x, d[0])) && [1, 2, 2.5, 5].some((m) => near(mant(d[0]), m))) { return true; }
        if (vs.every((v) => v > 0 && near(Math.log2(v), Math.round(Math.log2(v))))) { return true; }
        return vs.every((v) => v === 0 || [1, 2, 5].some((m) => near(mant(v), m)));
      };
      document.querySelectorAll('.explorer-v2 svg.v2chart').forEach((svg, ci) => {
        const ticks = [...svg.querySelectorAll('text.tick')].filter((t) => /^[-+\u2212\u00d7\s]*[\d.,]+\s*(%|s|pp)?$/.test(t.textContent.trim()))
          .map((t) => ({ r: t.getBoundingClientRect(), s: t.textContent.trim(), a: t.getAttribute('text-anchor') }));
        const ys = ticks.filter((t) => t.a === 'end').sort((a, b) => a.r.top - b.r.top), xs = ticks.filter((t) => t.a === 'middle').sort((a, b) => a.r.left - b.r.left);
        for (const [axis, list, gap] of [['y', ys, (a, b) => b.r.top - a.r.bottom], ['x', xs, (a, b) => b.r.left - a.r.right]]) {
          if (!round(list.map((t) => num(t.s.replace(/,/g, ''))).sort((a, b) => a - b))) { bad.push(`chart ${ci} ${axis}: "${list.map((t) => t.s).join(' | ')}" is not a round axis`); }
          for (let i = 1; i < list.length; i++) { if (gap(list[i - 1], list[i]) < 12) { bad.push(`chart ${ci} ${axis}: "${list[i - 1].s}" and "${list[i].s}" are ${Math.round(gap(list[i - 1], list[i]))} px apart`); } }
        }
      });
      return bad;
    });
    expect(report, view).toEqual([]);
  }
});

test('a chart hugs its data: neither a reference line nor a snapped axis leaves it mostly empty', async ({ page }) => {
  await page.setViewportSize({ width: 1360, height: 1000 });
  for (const view of ['curves', 'years', 'paired']) {
    await page.goto(`/explorer.html?release=2026-09&v=${view}&c=all`);
    await expect(page.locator(V2 + ' .v2view svg.v2chart').first()).toBeVisible({ timeout: 15000 });
    await page.waitForTimeout(800);
    const fills = await page.evaluate(() => [...document.querySelectorAll('.explorer-v2 svg.v2chart')].map((svg, ci) => {
      const marks = [...svg.querySelectorAll('circle')].map((c) => c.getBoundingClientRect()).filter((r) => r.width > 0);
      const grid = [...svg.querySelectorAll('line.grid')].map((l) => l.getBoundingClientRect());
      if (marks.length < 4 || !grid.length) { return null; }
      const gx0 = Math.min(...grid.map((r) => r.left)), gx1 = Math.max(...grid.map((r) => r.right)), gy0 = Math.min(...grid.map((r) => r.top)), gy1 = Math.max(...grid.map((r) => r.bottom));
      return { ci, w: (Math.max(...marks.map((r) => r.right)) - Math.min(...marks.map((r) => r.left))) / (gx1 - gx0), h: (Math.max(...marks.map((r) => r.bottom)) - Math.min(...marks.map((r) => r.top))) / (gy1 - gy0) };
    }).filter(Boolean));
    expect(fills.length, view).toBeGreaterThan(2);
    for (const f of fills) { expect(f.w, `${view} chart ${f.ci} width`).toBeGreaterThan(0.8); expect(f.h, `${view} chart ${f.ci} height`).toBeGreaterThan(0.6); }
  }
});

test('the pinned first column of a wide table sits flush left at any scroll position', async ({ page }) => {
  await page.setViewportSize({ width: 900, height: 900 });
  for (const view of ['table', 'matrix', 'ranks']) {
    await page.goto(`/explorer.html?release=2026-09&v=${view}&c=all`);
    const wrap = page.locator(V2 + ' .v2view .v2table-wrap').last();
    await expect(wrap).toBeVisible({ timeout: 15000 });
    const gaps = await wrap.evaluate((w) => {
      const out = [];
      for (const x of [0, 60, w.scrollWidth]) {
        w.scrollLeft = x;
        const box = w.getBoundingClientRect(), left = box.left + w.clientLeft;
        w.querySelectorAll('tbody tr td:first-child, thead tr th:first-child').forEach((c) => { out.push(Math.abs(c.getBoundingClientRect().left - left)); });
      }
      return Math.max(...out);
    });
    expect(gaps, view).toBeLessThanOrEqual(0.5);   // no sliver of the scrolled columns to the left of the pinned one
  }
});

test('the page names itself once: the bar carries the name, the title says what the page is', async ({ page }) => {
  await page.goto('/');
  const name = 'Symbolic Regression Benchmark Framework';
  await expect(page.locator('.site-header .brand')).toContainText(name);
  await expect(page.locator('.site-header .brand .brand-mark')).toHaveCount(0);   // the icon already reads "srbf"
  await expect(page.locator('main h1')).not.toContainText(name);
  await expect(page.locator('main h1')).toHaveText('One standard for comparing symbolic regression methods');
});

test('the guide explains the results from scratch', async ({ page }) => {
  await page.goto('/guide.html');
  for (const h of ['Problems', 'Checking a prediction', 'Budgets and time', 'Why some points are missing', 'Problems without a usable formula', 'Intervals']) {
    await expect(page.locator('#about h3', { hasText: new RegExp('^' + h + '$') })).toBeVisible();
  }
  await expect(page.locator('[data-for]')).toHaveCount(0);   // one release: no text is written for another one
});

// ---- how much of a point is there ---------------------------------------------------------------------------------
// A method that has answered half of the laws at budget 16 and 95 % of them at budget 32, in every catalog. Its
// constant-count ratio exists for 40 laws, of the 42 that have a constant at all.
async function withHalfAnswered(page) {
  await page.route('**/data/2026-09/results.js', async (route) => {
    const res = await route.fetch();
    const add = `;(function () { var D = window.RESULTS_V2;
      // 100 problems, one run each, k of them answered. Its answers have a token F1 of 0.8; the problems it failed are
      // counted at 0, and the answered-only reading ("a") leaves them out. A rate is [problems, sum, sum of squares], any
      // other metric [problems with a value, with a finite value, sum, sum of squares], a ratio on log2.
      var L = Math.log2(1.5), C = Math.log2(1.1);
      var mk = function (k) { return { state: 'complete', n: 100, d: 1, ok: k, e: { n_constants_ratio: 42 }, m: {
        numeric_recovery_val: [100, 10, 10], success: [100, k, k], mdl_ratio: [k, k, L * k, L * L * k], log10_fvu_val: [k, k, -2 * k, 5 * k],
        f1_score: [100, 100, 0.8 * k, 0.64 * k], n_constants_ratio: [40, 40, 40 * C, 40 * C * C] }, a: { f1_score: [k, k, 0.8 * k, 0.64 * k] } }; };
      D.methods.push({ key: 'fixture-half', label: 'Fixture half answered', param: 'draws', budget: 'candidates', color: '#555555', group: 'baseline', provenance: 'upstream_default', selection: '' });
      D.cells['fixture-half'] = {}; D.catalogs.forEach(function (c) { D.cells['fixture-half'][c.key] = { '16': mk(50), '32': mk(95) }; });
      D.status['fixture-half'] = [2, 2]; })();`;
    await route.fulfill({ response: res, body: (await res.text()) + add });
  });
}
const HOLLOW = 'circle[fill="var(--surface)"]';
const HALF = '/explorer.html?release=2026-09&m=fixture-half&x=rung&s=mean&p=rung~mdl_ratio,rung~f1_score,rung~n_constants_ratio,rung~numeric_recovery_val';
async function setThreshold(page, value) {
  await page.locator(V2 + ' .v2valid').fill(String(value));
  await expect(page.locator(V2 + ' .v2validout')).toHaveText(value + ' % of the problems');
}

test('a point that rests on too few problems is drawn hollow, and the reader sets how few', async ({ page }) => {
  const errors = collectErrors(page);
  await withHalfAnswered(page);
  await page.goto(HALF + '&v=curves');
  const plot = (i) => page.locator(V2 + ' .v2plot').nth(i);
  await expect(plot(0).locator('svg circle')).toHaveCount(2);
  // the default threshold is 90 %: half of the laws is too few, 95 % is enough
  await expect(page.locator(V2 + ' .v2valid')).toHaveValue('90');
  await expect(plot(0).locator(HOLLOW)).toHaveCount(1);
  await expect(plot(0).locator(HOLLOW + ' title')).toHaveText(/at budget 16.*50 % of the problems have a value/);
  await expect(page.locator(V2 + ' .v2hollownote')).toContainText('fewer than 90 % of the problems');
  // a metric with a worst value counts every law, and so does a rate: never hollow
  await expect(plot(1).locator('svg circle')).toHaveCount(2);
  await expect(plot(1).locator(HOLLOW)).toHaveCount(0);
  await expect(plot(3).locator(HOLLOW)).toHaveCount(0);
  // 40 of the 42 laws that HAVE a constant: the base is the laws the metric can be defined for
  await expect(plot(2).locator(HOLLOW)).toHaveCount(0);
  await setThreshold(page, 100);
  await expect(plot(0).locator(HOLLOW)).toHaveCount(2);
  await expect(plot(2).locator(HOLLOW)).toHaveCount(2);
  await expect(plot(1).locator(HOLLOW)).toHaveCount(0);
  await expect(plot(3).locator(HOLLOW)).toHaveCount(0);
  expect(page.url()).toContain('ok=100');
  await setThreshold(page, 0);   // off
  await expect(page.locator(V2 + ' .v2view ' + HOLLOW)).toHaveCount(0);
  await expect(page.locator(V2 + ' .v2hollownote')).toHaveCount(0);
  // a link carries the threshold
  await page.goto(HALF + '&v=curves&ok=40');
  await expect(page.locator(V2 + ' .v2valid')).toHaveValue('40');
  await expect(plot(0).locator('svg circle')).toHaveCount(2);
  await expect(plot(0).locator(HOLLOW)).toHaveCount(0);
  // the headline's two fixed charts on the home page do not follow the control: they keep the default
  await page.goto('/');
  await expect(page.locator('#results-headline-v2 ' + HOLLOW).first()).toBeVisible();
  await expect(page.locator('#results-headline-v2')).toContainText('fewer than 90 % of the problems');
  expect(errors, errors.join('\n')).toEqual([]);
});

test('a table marks the same numbers, and a display without such numbers has no threshold', async ({ page }) => {
  await withHalfAnswered(page);
  await page.goto(HALF + '&v=table&rows=rungs');
  const row = (r) => page.locator(V2 + ' .v2table tbody tr').filter({ has: page.locator('td:first-child', { hasText: new RegExp('^' + r + '$') }) });
  await expect(row(16)).toBeVisible();
  await expect(row(16).locator('.v2hollow')).toHaveCount(1);   // the description-length ratio, not the overlap, the ratio of constants or the rate
  await expect(row(32).locator('.v2hollow')).toHaveCount(0);
  await expect(page.locator(V2 + ' .v2view')).toContainText('fewer than 90 % of the problems');
  for (const v of ['dist', 'ranks', 'paired']) {
    await page.locator(V2 + ` .v2tab[data-view="${v}"]`).click();
    await expect(page.locator(V2 + ' .v2valid')).toBeHidden();
  }
  await page.locator(V2 + ' .v2tab[data-view="matrix"]').click();
  await expect(page.locator(V2 + ' .v2valid')).toBeVisible();
});

test('R² has no floor and is read by its median', async ({ page }) => {
  const errors = collectErrors(page);
  const asked = [];
  page.on('request', (r) => { if (r.url().includes('/hist/')) { asked.push(r.url().split('/hist/')[1]); } });
  await page.goto('/explorer.html?release=2026-09&v=curves&x=rung&s=mean&p=rung~r2_val');
  const reg = await page.evaluate(() => { const D = window.RESULTS_V2; const m = D.metrics.filter((x) => x.key === 'r2_val')[0];
    return { label: m.label, via: m.median_via, lo: m.hist.lo, ranks: D.rank_keys, paired: D.paired_keys,
      worst: D.metrics.filter((x) => x.worst !== undefined).map((x) => x.key + '=' + x.worst).sort() }; });
  expect(reg.label).toBe('R², Validation');
  expect(reg.via).toBe('log10_fvu_val');
  expect(reg.lo).toBeLessThan(0);
  expect(reg.ranks).not.toContain('r2_val');   // it orders the answers exactly as the FVU does
  expect(reg.paired).not.toContain('r2_val');
  expect(reg.worst).toEqual(['f1_score=0', 'f1_score_unique_variables=0', 'precision_score=0',
    'precision_unique_variables=0', 'recall_score=0', 'recall_unique_variables=0']);
  // the mean is chosen, the median is drawn, and the axis says so
  const chart = page.locator(V2 + ' .v2plot svg').first();
  await expect(chart.locator('circle').first()).toBeVisible({ timeout: 15000 });
  await expect(chart).toContainText(/R²(, Validation| Val), median/);
  // near 1 the linear bins of R² are too coarse, so the FVU's log bins are read there
  expect(asked).toContain('log10_fvu_val.js');
  expect(asked).toContain('r2_val.js');
  const titles = await chart.locator('circle title').allTextContents();
  const values = titles.map((t) => parseFloat(t.split(': ')[1].replace(/^[≤≥] /, '')));
  expect(values.length).toBeGreaterThan(3);
  for (const v of values) { expect(v).toBeLessThanOrEqual(1); }
  expect(values.some((v) => v > 0.99 && v < 1)).toBe(true);        // resolved next to 1 ...
  expect(new Set(values.filter((v) => v < 0.9)).size).toBeGreaterThan(3);   // ... and not in a handful of coarse steps below it
  // switching the statistic changes nothing for this metric, except that the axis no longer has to say it
  await page.locator(V2 + ' input[name="v2stat"][value="median"]').check();
  await expect(chart).not.toContainText(/, median/);
  expect(await chart.locator('circle title').allTextContents()).toEqual(titles);
  expect(errors, errors.join('\n')).toEqual([]);
});

test('a failed prediction counts the worst value, or is left out: the reader chooses', async ({ page }) => {
  const errors = collectErrors(page);
  await withHalfAnswered(page);
  await page.goto('/explorer.html?release=2026-09&m=fixture-half&x=rung&s=mean&band=0&p=rung~f1_score,rung~mdl_ratio&v=table&rows=rungs');
  const row = (r) => page.locator(V2 + ' .v2table tbody tr').filter({ has: page.locator('td:first-child', { hasText: new RegExp('^' + r + '$') }) });
  const f1 = (r) => row(r).locator('td').nth(2);
  // counted, the default: half of the laws at 0.8 and half at 0
  await expect(page.locator(V2 + ' .v2impute')).toBeChecked();
  await expect(f1(16)).toHaveText('0.400');
  await expect(f1(32)).toHaveText('0.760');
  await expect(row(16).locator('td').nth(3)).toHaveText(/1\.50/);          // a metric without a worst value: answers only, either way
  // left out: the answers that were made, and half of the laws is too few for a solid number
  await page.locator(V2 + ' .v2impute').uncheck();
  await expect(f1(16)).toHaveText(/^○ 0\.800$/);
  await expect(f1(32)).toHaveText('0.800');
  await expect(row(16).locator('td').nth(3)).toHaveText(/1\.50/);
  expect(page.url()).toContain('imp=0');
  // the same in a chart: the marker of the thin point turns hollow
  await page.locator(V2 + ' .v2tab[data-view="curves"]').click();
  const plot = page.locator(V2 + ' .v2plot').first();
  await expect(plot.locator('svg circle')).toHaveCount(2);
  await expect(plot.locator(HOLLOW)).toHaveCount(1);
  await page.locator(V2 + ' .v2impute').check();
  await expect(plot.locator(HOLLOW)).toHaveCount(0);
  // a link carries the choice, and a display without such a metric does not offer it
  await page.goto('/explorer.html?release=2026-09&m=fixture-half&x=rung&s=mean&band=0&p=rung~f1_score&v=table&rows=rungs&imp=0');
  await expect(page.locator(V2 + ' .v2impute')).not.toBeChecked();
  await expect(f1(16)).toHaveText(/0\.800/);
  await page.goto('/explorer.html?release=2026-09&m=fixture-half&x=rung&s=mean&p=rung~mdl_ratio&v=table&rows=rungs');
  await expect(page.locator(V2 + ' .v2impute')).toBeHidden();
  expect(errors, errors.join('\n')).toEqual([]);
});

test('leaving failed predictions out is exact for the median, the distribution and a paired contrast', async ({ page }) => {
  const errors = collectErrors(page);
  // the release's own numbers: for a method that answers under half of the problems, the median overlap is lower when
  // its failures count (at 0) than when they are left out, and left out it rests on too few problems (hollow)
  const low = await page.goto('/explorer.html?release=2026-09&v=table&rows=rungs&x=rung&s=median&band=0&p=rung~f1_score').then(() => page.evaluate(() => {
    const D = window.RESULTS_V2; let best = null;
    D.methods.forEach((m) => { const per = D.cells[m.key] || {}; let n = 0, ok = 0; Object.keys(per).forEach((c) => { const x = per[c]['1']; if (x) { n += x.n; ok += x.ok; } }); if (n && ok / n < 0.45 && (!best || ok / n < best.share)) { best = { key: m.key, share: ok / n }; } });
    return best; }));
  test.skip(!low, 'no method of this release has a prediction for under half of the problems');
  const url = (extra) => '/explorer.html?release=2026-09&rows=rungs&x=rung&s=median&band=0&p=rung~f1_score&m=' + low.key + extra;
  const first = () => page.locator(V2 + ' .v2table tbody tr').first().locator('td').nth(2);
  await page.goto(url('&v=table&imp=1'));
  await expect(first()).toHaveText(/\d/, { timeout: 15000 });
  const counted0 = parseFloat((await first().textContent()).replace(/^[≤≥○ ]+/, ''));
  await page.locator(V2 + ' .v2impute').uncheck();
  await expect(first()).toHaveText(/○/);
  expect(parseFloat((await first().textContent()).replace(/^[≤≥○ ]+/, ''))).toBeGreaterThan(counted0);
  // the distribution loses exactly the laws that were filled in
  await page.goto(url('&v=dist&dm=f1_score&dv=hist&r=1&imp=1'));   // the choice is remembered, so the link states it
  await expect(page.locator(V2 + ' .v2view')).toContainText('All problems: a problem without a usable formula counts as 0', { timeout: 15000 });
  await page.locator(V2 + ' .v2impute').uncheck();
  await expect(page.locator(V2 + ' .v2view')).toContainText("Only problems where the method's formula has a value are counted");
  // a paired contrast is then taken over the laws both methods answered
  const other = await page.evaluate((k) => window.RESULTS_V2.methods.filter((m) => m.key !== k && window.RESULTS_V2.cells[m.key] && Object.keys(window.RESULTS_V2.cells[m.key]).length)[0].key, low.key);
  await page.goto('/explorer.html?release=2026-09&v=paired&x=rung&p=rung~f1_score&m=' + low.key + ',' + other + '&b=' + other + '&imp=1');
  await expect(page.locator(V2 + ' .v2view')).toContainText(/\d/, { timeout: 15000 });
  const counted = await page.locator(V2 + ' .v2view').innerText();
  await page.locator(V2 + ' .v2impute').uncheck();
  await expect(page.locator(V2 + ' .v2view')).not.toHaveText(counted);
  expect(errors, errors.join('\n')).toEqual([]);
});

test('symbolic recovery is asked at three levels of masking, each implying the one before it', async ({ page }) => {
  const errors = collectErrors(page);
  await page.goto('/explorer.html?release=2026-09&v=table&rows=rungs&x=rung&p=rung~symbolic_recovery,rung~symbolic_recovery_mask_fittable,rung~symbolic_recovery_mask_none');
  const seen = await page.evaluate(() => {
    const D = window.RESULTS_V2; let cells = 0, missing = 0, broken = 0, strict = 0;
    Object.keys(D.cells).forEach((m) => Object.keys(D.cells[m]).forEach((c) => Object.keys(D.cells[m][c]).forEach((r) => {
      const x = D.cells[m][c][r].m, all = x.symbolic_recovery, exp = x.symbolic_recovery_mask_fittable, num = x.symbolic_recovery_mask_none;
      cells += 1;
      if (!all || !exp || !num) { missing += 1; return; }
      // a rate is [problems, sum, sum of squares]: the same problems, and each level's hits within the one before it
      if (!(num[1] <= exp[1] && exp[1] <= all[1] && num[1] <= x.numeric_recovery_val[1] && exp[0] === all[0] && num[0] === all[0])) { broken += 1; }
      if (exp[1] < all[1]) { strict += 1; }
    })));
    const labels = D.metrics.filter((m) => m.key.indexOf('symbolic_recovery') === 0).map((m) => m.label);
    return { cells, missing, broken, strict, labels };
  });
  expect(seen.cells).toBeGreaterThan(100);
  expect(seen.missing).toBe(0);
  expect(seen.broken).toBe(0);
  expect(seen.strict).toBeGreaterThan(0);   // the stricter level is a level of its own: somewhere an exponent is not the law's
  expect(seen.labels).toEqual(['Symbolic Recovery: Structure', 'Symbolic Recovery: Structure + Exponents', 'Symbolic Recovery: Structure + All Numbers']);
  // all three are rates over every law, so none of their numbers is marked as resting on too few
  const row = page.locator(V2 + ' .v2table tbody tr').first();
  await expect(row).toBeVisible({ timeout: 15000 });
  await expect(page.locator(V2 + ' .v2table .v2hollow')).toHaveCount(0);
  expect(errors, errors.join('\n')).toEqual([]);
});

test('metric names say Prediction and Ground Truth, in title caps, and single-expression properties sit apart', async ({ page }) => {
  await page.goto('/explorer.html?release=2026-09');
  const reg = await page.evaluate(() => window.RESULTS_V2.metrics.map((m) => ({ key: m.key, label: m.label, short: m.short, group: m.group })));
  const small = ['of', 'the', 'to', 'as', 'a', 'and', 'log10', 'log2', 'vNRR', 'fNRR'];
  for (const m of reg) {
    for (const text of [m.label, m.group, m.short.replace('GT', 'Ground Truth')]) {
      const lowered = text.split(/[^A-Za-z0-9²]+/).filter((w) => w && /^[a-z]/.test(w) && small.indexOf(w) < 0);
      expect(lowered, text).toEqual([]);
      expect(text, text).not.toMatch(/\b(law|answer|pred|GT)\b/i);
    }
  }
  const by = (k) => reg.filter((m) => m.key === k)[0];
  expect(by('success').label).toBe('Successful Prediction Rate');
  expect(by('mdl_ratio').label).toBe('MDL Ratio');
  expect(by('edit_distance').label).toContain('Levenshtein');
  expect(by('edit_distance_norm').label).toContain('Levenshtein');
  expect(['symbolic_recovery', 'symbolic_recovery_mask_fittable', 'symbolic_recovery_mask_none', 'skeleton_match_raw'].map((k) => by(k).short)).toEqual(['SRRs', 'SRRe', 'SRRa', 'SRRr']);
  // a property of one expression is not a comparison: those have a group of their own
  const alone = reg.filter((m) => m.group === 'Expression Properties').map((m) => m.key).sort();
  expect(alone).toEqual(['ground_truth_mdl', 'n_constants', 'n_variables', 'predicted_mdl', 'predicted_n_constants', 'predicted_skeleton_prefix_length',
    'predicted_total_nestedness', 'skeleton_length', 'total_nestedness']);
  expect(reg.filter((m) => /Ground Truth$/.test(m.group)).every((m) => alone.indexOf(m.key) < 0)).toBe(true);
});

// A tablet is wide enough for the desktop layout and has no keyboard until a text field takes the focus. The
// keyboard changes the height of the window, never its width: the picker must survive that, and must not summon it.
test.describe('the picker on a touch tablet', () => {
  test.use({ viewport: { width: 820, height: 1180 }, hasTouch: true, isMobile: true });
  test('opening it does not put the cursor into the search field', async ({ page }) => {
    await page.goto('/explorer.html?release=2026-09&v=curves&p=time~numeric_recovery_val');
    expect(await page.evaluate(() => window.matchMedia('(pointer: coarse)').matches)).toBe(true);   // the premise of this test
    await page.locator(`${V2} .v2plothead .v2pick[data-axis="y"]`).first().tap();
    await expect(page.locator('.v2picker')).toBeVisible();
    expect(await page.evaluate(() => document.activeElement && document.activeElement.className)).not.toContain('v2pickq');
  });
  test('it stays open when the on-screen keyboard takes height away, and closes when the width changes', async ({ page }) => {
    const errors = collectErrors(page);
    await page.goto('/explorer.html?release=2026-09&v=curves&p=time~numeric_recovery_val');
    await page.locator(`${V2} .v2plothead .v2pick[data-axis="y"]`).first().tap();
    const picker = page.locator('.v2picker');
    await expect(picker).toBeVisible();
    await picker.locator('.v2pickq').tap();                      // the reader asks for the keyboard
    await page.setViewportSize({ width: 820, height: 640 });      // ... and it takes the lower half of the window
    await page.waitForTimeout(400);
    await expect(picker).toBeVisible();
    const box = await picker.boundingBox();
    expect(box.y).toBeGreaterThanOrEqual(0);
    await picker.locator('.v2pickq').fill('recovery');
    await expect(picker.locator('.v2pickitem:visible').first()).toBeVisible();
    await picker.locator('.v2pickitem[data-k="symbolic_recovery"]').tap();
    await expect(picker).toHaveCount(0);
    await expect(page.locator(`${V2} .v2plothead .v2pick[data-axis="y"]`).first()).toContainText('Symbolic Recovery');
    await page.locator(`${V2} .v2plothead .v2pick[data-axis="y"]`).first().tap();
    await expect(picker).toBeVisible();
    await page.setViewportSize({ width: 1180, height: 820 });     // the tablet is turned: the layout changes under the menu
    await expect(picker).toHaveCount(0);
    expect(errors).toEqual([]);
  });
});

test('a redraw under an open picker does not close it', async ({ page }) => {
  const errors = collectErrors(page);
  await page.setViewportSize({ width: 1400, height: 900 });
  // a median metric needs its histogram, which arrives late here: the redraw lands while the menu is open
  await page.route('**/data/2026-09/hist/**', async (route) => { await new Promise((r) => setTimeout(r, 1500)); await route.continue(); });
  const arrived = page.waitForResponse((r) => r.url().includes('/hist/') && r.status() === 200);
  await page.goto('/explorer.html?release=2026-09&v=curves&p=time~r2_val', { waitUntil: 'domcontentloaded' });   // `load` would wait for the histogram
  const trigger = page.locator(`${V2} .v2plothead .v2pick[data-axis="y"]`).first();
  await trigger.click();
  const picker = page.locator('.v2picker');
  await expect(picker).toBeVisible();
  await page.evaluate(() => { window.__pickBefore = document.querySelector('#results-explorer-v2 .v2plothead .v2pick[data-axis="y"]'); });
  await arrived;
  await expect.poll(() => page.evaluate(() => document.body.contains(window.__pickBefore))).toBe(false);   // the premise: the redraw replaced the button
  await expect(picker).toBeVisible();
  await expect(page.locator(`${V2} .v2plothead .v2pick[data-axis="y"]`).first()).toHaveAttribute('aria-expanded', 'true');
  await picker.locator('.v2pickitem[data-k="symbolic_recovery"]').click();
  await expect(picker).toHaveCount(0);
  await expect(page.locator(`${V2} .v2plothead .v2pick[data-axis="y"]`).first()).toContainText('Symbolic Recovery');
  expect(errors).toEqual([]);
});

// A plot of two metrics can trade its axes with one control, where "vs" stands on a budget plot.
test('the axis swap trades the two metrics of a plot; a budget plot keeps its plain vs', async ({ page }) => {
  const errors = collectErrors(page);
  await page.setViewportSize({ width: 1400, height: 900 });
  await page.goto('/explorer.html?release=2026-09&v=curves&p=log10_fvu_val~numeric_recovery_val,time~numeric_recovery_val');
  const heads = page.locator(`${V2} .v2plothead`);
  await expect(heads).toHaveCount(2);
  const tradeoff = heads.nth(0), budget = heads.nth(1);
  await expect(tradeoff.locator('.v2swap')).toHaveCount(1);
  await expect(tradeoff.locator('.v2swap')).toHaveText('⇆');
  await expect(tradeoff.locator('.v2vs')).toHaveCount(0);
  await expect(budget.locator('.v2swap')).toHaveCount(0);
  await expect(budget.locator('.v2vs')).toHaveText('vs');
  const yBefore = await tradeoff.locator('.v2pick[data-axis="y"]').getAttribute('data-k');
  const xBefore = await tradeoff.locator('.v2pick[data-axis="x"]').getAttribute('data-k');
  expect([yBefore, xBefore]).toEqual(['numeric_recovery_val', 'log10_fvu_val']);
  await tradeoff.locator('.v2swap').click();
  const head = page.locator(`${V2} .v2plothead`).nth(0);
  await expect(head.locator('.v2pick[data-axis="y"]')).toHaveAttribute('data-k', 'log10_fvu_val');
  await expect(head.locator('.v2pick[data-axis="x"]')).toHaveAttribute('data-k', 'numeric_recovery_val');
  await expect(head.locator('.v2pick[data-axis="y"]')).toContainText('FVU');
  expect(page.url()).toContain('p=numeric_recovery_val%7Elog10_fvu_val%2Ctime%7Enumeric_recovery_val');
  await head.locator('.v2swap').click();                                                    // and back
  await expect(page.locator(`${V2} .v2plothead`).nth(0).locator('.v2pick[data-axis="y"]')).toHaveAttribute('data-k', 'numeric_recovery_val');
  // the control is the quiet grey of the label it replaces, outlined and rounded
  const style = await page.locator(`${V2} .v2swap`).first().evaluate((el) => { const c = getComputedStyle(el); return { color: c.color, border: c.borderTopWidth + ' ' + c.borderTopStyle, radius: c.borderTopLeftRadius }; });
  const faint = await page.locator(`${V2} .v2vs`).first().evaluate((el) => getComputedStyle(el).color);
  expect(style.color).toBe(faint);
  expect(style.border).toBe('1px solid');
  expect(parseFloat(style.radius)).toBeGreaterThan(0);
  expect(errors).toEqual([]);
});

test('the release has one home: a title and its update time in the headline roles, then one line of progress', async ({ page }) => {
  const errors = collectErrors(page);
  // one role each: the title and its caption compute exactly like the headline's on the home page
  const style = (sel) => page.locator(sel).first().evaluate((el) => { const c = getComputedStyle(el); return [c.fontSize, c.fontWeight, c.color, c.textTransform, c.letterSpacing].join(' '); });
  await page.goto('/');
  await expect(page.locator('.headline-v2 .v2hltitle')).toBeVisible();
  const [hlTitle, hlSub] = [await style('.headline-v2 .v2hltitle'), await style('.headline-v2 .v2hlsub')];
  await page.goto('/explorer.html?release=2026-09&v=curves');
  const head = page.locator(V2 + ' .v2relhead');
  await expect(head).toHaveCount(1);
  await expect(head.locator('h2.v2hltitle')).toHaveText(/^Release 2026-09/);
  expect(await style(V2 + ' .v2relhead .v2hltitle')).toBe(hlTitle);
  expect(await style(V2 + ' .v2relhead .v2hlsub')).toBe(hlSub);
  // the update time: the caption of the title, with its offset in the markup and a time zone on screen
  const rel = await page.evaluate(() => window.RESULTS_V2.release);
  const upd = head.locator('.v2hlsub .v2updated');
  await expect(upd).toHaveCount(1);
  await expect(upd).toHaveText(/^Updated /);
  if (rel.updated) {
    expect(rel.updated).toMatch(/^\d{4}-\d\d-\d\dT\d\d:\d\d[+-]\d\d:\d\d$/);
    await expect(head.locator('time.v2updated')).toHaveAttribute('datetime', rel.updated);
    await expect(upd).toHaveText(/\b20\d\d\b.* · (just now|\d+ (minute|minutes|hour|hours|days) ago)$/);
  }
  await expect(page.locator(V2 + ' .v2updated')).toHaveCount(1);                  // one place for the time
  await expect(page.locator(V2)).not.toContainText(/(?<!machine-)generated|benchmark release/i); // the release head above names the release
  // then one line of progress: the counts the exporter decided, and the way to the Progress page
  const line = page.locator(V2 + ' .v2progline');
  const summary = await page.evaluate(() => window.RESULTS_V2.summary);
  if (summary) {
    await expect(line).toHaveCount(1);
    await expect(line.locator('.v2kicker')).toHaveText('Progress');
    for (const [n, word] of [[summary.finished.length, 'finished'], [summary.in_progress.length, 'in progress'], [summary.scheduled.length, 'scheduled']]) {
      if (n) { await expect(line).toContainText(new RegExp(n + ' (methods? )?' + word)); } else { await expect(line).not.toContainText(word); }
    }
    await expect(line.locator('a')).toHaveAttribute('href', 'progress.html');
  } else {
    await expect(line).toHaveCount(0);                                              // data without a summary: no line
  }
  await expect(page.locator(V2 + ' .v2tile')).toHaveCount(0);                       // the details live on the Progress page
  await expect(page.locator(V2 + ' details.v2release')).toHaveCount(0);             // the protocol lives on the guide
  expect(errors).toEqual([]);
});

// Every text the 2026-09 page shows or offers (hints, popovers, tooltips, labels, the protocol), in every view and
// mode, uses the reader's words, not the pipeline's. The same list as copy_lint.py's BANNED_V2, which checks the prose.
const PIPELINE_WORDS = [/\bcatalogs?\b/i, /\brungs?\b/i, /\bdraws? (\d|per\b|of\b)|\b(\d+|two|its|their|one|per|of|over|the) draws?\b/i,
  /\bpooled\b|\bpooling\b/i, /reference[- ]machine/i, /\bladder\b/i, /\bcanon\b|canonical form/i, /\bstrat(um|a)\b|stratified/i,
  /\bmu\b/i];
test('every text of the 2026-09 explorer uses the reader\'s words', async ({ page }) => {
  test.setTimeout(120_000);
  const urls = ['v=curves&x=time', 'v=curves&x=rung', 'v=table&rows=rungs', 'v=table&rows=cats', 'v=matrix', 'v=matrix&r=1448', 'v=table&rows=cats&r=1448', 'v=dist&pm=time&pt=2', 'v=matrix&pm=time&pt=0.5',
    'v=dist&dm=log10_fvu_val&dv=hist', 'v=dist&dm=log10_fvu_val&dv=ecdf', 'v=dist&dm=log10_fvu_val&dv=cats',
    'v=dist&dm=log10_fvu_val&dv=rungs', 'v=dist&dm=numeric_recovery_val&dv=cats', 'v=ranks&x=rung&r=16', 'v=ranks&x=time', 'v=paired', 'v=preds',
    'v=years', 'v=years&pt=0.2&m=e2e,PySR,T8-120M,oracle'];
  const found = [];
  for (const u of [...urls, 'home']) {   // every display of the explorer, then the home page's headline
    if (u === 'home') {
      await page.goto('/');
      await expect(page.locator('#results-headline-v2 svg.v2chart').first()).toBeVisible();
    } else {
      await page.goto('/explorer.html?release=2026-09&' + u);
      await expect(page.locator(V2 + ' .v2view')).toBeVisible();
      await expect(page.locator(V2 + ' .v2view')).not.toContainText('loading', { timeout: 15000 });
    }
    const texts = await page.evaluate(() => {
      const roots = ['#results-headline-v2', '#results-explorer-v2'].map((s) => document.querySelector(s)).filter(Boolean);
      const out = roots.map((r) => r.textContent);
      roots.forEach((r) => r.querySelectorAll('[data-help], [title], [aria-label]').forEach((e) =>
        ['data-help', 'title', 'aria-label'].forEach((a) => { if (e.getAttribute(a)) { out.push(e.getAttribute(a)); } })));
      return out;
    });
    for (const t of texts) {
      for (const w of PIPELINE_WORDS) {
        const m = t.match(w);
        if (m) { found.push(`${u}: ${w} … ${t.slice(Math.max(0, m.index - 50), m.index + 50).replace(/\s+/g, ' ')} …`); }
      }
    }
  }
  expect([...new Set(found)]).toEqual([]);
});

// ---- Predictions: the formulas themselves ---------------------------------------------------------------------------
test('the predictions view shows one problem: its true formula, and one row per method with its formula', async ({ page }) => {
  const errors = collectErrors(page);
  const wrap = (key, obj) => `window.RESULTS_V2_PRED=window.RESULTS_V2_PRED||{};(function(){var R=window.RESULTS_V2_PRED;R["2026-09"]=R["2026-09"]||{};R["2026-09"][${JSON.stringify(key)}]=${JSON.stringify(obj)};})();`;
  const truth = {}, preds = {};
  for (let i = 0; i < 100; i++) { truth[String(i)] = '* x1 x2'; preds[String(i)] = ['+ x1 1.5', 0]; }
  preds['0'] = ['* x1 x2', 3];           // recovered, numerically and in structure
  preds['1'] = null;                     // no usable formula
  preds['2'] = ['sqrt x1 x2', 0];        // a token outside the vocabulary: shown as written, never an error
  await page.route('**/data/2026-09/results.js', async (route) => {
    const res = await route.fetch();
    await route.fulfill({ response: res, body: (await res.text()) + ';(function(){var D=window.RESULTS_V2;D.pred={"T8-20M":{"feynman|16":[1]}};D.pred_block=500;})();' });
  });
  await page.route('**/pred/truth/feynman.0.js', (route) => route.fulfill({ contentType: 'text/javascript', body: wrap('truth|feynman|0', truth) }));
  await page.route('**/pred/T8-20M/feynman/16.1.0.js', (route) => route.fulfill({ contentType: 'text/javascript', body: wrap('T8-20M|feynman|16|1|0', preds) }));
  await page.goto('/explorer.html?release=2026-09&v=preds&ps=feynman&r=16&pr=1&pn=1&m=T8-20M,T8-120M');
  const rows = page.locator(V2 + ' .v2predtable tbody tr');
  await expect(rows).toHaveCount(2, { timeout: 15000 });                                   // one row per shown method
  await expect(page.locator(V2 + ' .v2predtruth .katex')).toHaveCount(1);                  // the true formula, typeset
  await expect(rows.nth(0).locator('td.v2predf .katex')).toHaveCount(1);                   // the method's formula, typeset
  await expect(rows.nth(0).locator('.v2predmark')).toHaveText(['numeric', 'structure']);
  await expect(rows.nth(1)).toContainText(/not finished|not published in this release/);  // a method without this run says so
  await page.locator(V2 + ' .v2viewbar .v2stepbtn[aria-label="next problem"]').click();
  await expect(rows.nth(0).locator('td.v2predf')).toHaveText('no usable formula');
  expect(page.url()).toContain('pn=2');
  await page.locator(V2 + ' .v2predprob').fill('3');
  await page.locator(V2 + ' .v2predprob').press('Enter');
  await expect(rows.nth(0).locator('td.v2predf code')).toHaveText('sqrt x1 x2');
  await expect(page.locator(V2 + ' .v2predof')).toHaveText('of 100');
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
  expect(overflow).toBeLessThanOrEqual(0);
  expect(errors).toEqual([]);
});

test('a power of a power is typeset with its brackets, never as a KaTeX error', async ({ page }) => {
  const wrap = (key, obj) => `window.RESULTS_V2_PRED=window.RESULTS_V2_PRED||{};(function(){var R=window.RESULTS_V2_PRED;R["2026-09"]=R["2026-09"]||{};R["2026-09"][${JSON.stringify(key)}]=${JSON.stringify(obj)};})();`;
  const truth = { 0: '* x1 x2' }, preds = { 0: ['* 0.3989 pow pow 0.6065 x1 x1', 0] };
  await page.route('**/data/2026-09/results.js', async (route) => {
    const res = await route.fetch();
    await route.fulfill({ response: res, body: (await res.text()) + ';(function(){var D=window.RESULTS_V2;D.pred={"T8-20M":{"feynman|16":[1]}};D.pred_block=500;})();' });
  });
  await page.route('**/pred/truth/feynman.0.js', (route) => route.fulfill({ contentType: 'text/javascript', body: wrap('truth|feynman|0', truth) }));
  await page.route('**/pred/T8-20M/feynman/16.1.0.js', (route) => route.fulfill({ contentType: 'text/javascript', body: wrap('T8-20M|feynman|16|1|0', preds) }));
  await page.goto('/explorer.html?release=2026-09&v=preds&ps=feynman&pm=budget&r=16&pr=1&pn=1&m=T8-20M');
  const f = page.locator(V2 + ' .v2predtable tbody tr td.v2predf').first();
  await expect(f.locator('.katex')).toHaveCount(1, { timeout: 15000 });
  await expect(page.locator(V2 + ' .katex-error')).toHaveCount(0);
});

test('the true formula comes with its simplified form: different, the same, or none', async ({ page }) => {
  const errors = collectErrors(page);
  const wrap = (key, obj) => `window.RESULTS_V2_PRED=window.RESULTS_V2_PRED||{};(function(){var R=window.RESULTS_V2_PRED;R["2026-09"]=R["2026-09"]||{};R["2026-09"][${JSON.stringify(key)}]=${JSON.stringify(obj)};})();`;
  const truth = {}, preds = {};
  for (let i = 0; i < 100; i++) { truth[String(i)] = ['* x1 x1', 'pow x1 2']; preds[String(i)] = ['+ x1 1.5', 0]; }
  truth['1'] = ['* x1 x2', '* x1 x2'];   // the canonical form is the stated one
  truth['2'] = ['bad', null];            // the engine cannot read it
  await page.route('**/data/2026-09/results.js', async (route) => {
    const res = await route.fetch();
    await route.fulfill({ response: res, body: (await res.text()) + ';(function(){var D=window.RESULTS_V2;D.pred={"T8-20M":{"feynman|16":[1]}};D.pred_block=500;})();' });
  });
  await page.route('**/pred/truth/feynman.0.js', (route) => route.fulfill({ contentType: 'text/javascript', body: wrap('truth|feynman|0', truth) }));
  await page.route('**/pred/T8-20M/feynman/16.1.0.js', (route) => route.fulfill({ contentType: 'text/javascript', body: wrap('T8-20M|feynman|16|1|0', preds) }));
  await page.goto('/explorer.html?release=2026-09&v=preds&ps=feynman&r=16&pr=1&pn=1&m=T8-20M');
  const canon = page.locator(V2 + ' .v2predcanon');
  await expect(canon.locator('.katex')).toHaveCount(1, { timeout: 15000 });               // x1*x1 -> x1^2, typeset
  await expect(canon.locator('.v2help')).toHaveCount(1);                                  // what the form is, one ? away
  expect(await canon.textContent()).not.toMatch(/\bcanon\b|canonical form/i);           // the reader's words, help included
  await page.locator(V2 + ' .v2viewbar .v2stepbtn[aria-label="next problem"]').click();
  await expect(canon).toContainText('the same as stated');
  await page.locator(V2 + ' .v2viewbar .v2stepbtn[aria-label="next problem"]').click();
  await expect(canon).toContainText('none: the engine cannot read this formula');
  await expect(page.locator(V2 + ' .v2predtruth').first()).toContainText('bad');               // the stated formula is still shown
  expect(errors).toEqual([]);
});

test('without published formulas the predictions view says so', async ({ page }) => {
  await page.route('**/data/2026-09/results.js', async (route) => {
    const res = await route.fetch();
    await route.fulfill({ response: res, body: (await res.text()) + ';(function(){var D=window.RESULTS_V2;D.pred={};})();' });
  });
  await page.goto('/explorer.html?release=2026-09&v=preds');
  await expect(page.locator(V2 + ' .v2view')).toContainText('The formulas are not published in this release yet.');
});

// ---- Correlations: two metrics problem by problem, from every problem's values (pp/) ------------------------------
const CORR = '/explorer.html?release=2026-09&v=corr&m=T8-120M,T8-120M-pysr,PySR&c=all';
// the largest budget at which T8-120M has finished every run of feynman: a single problem set weighs its problems equally
async function feynmanRung(page) {
  await page.goto('/explorer.html');
  return page.evaluate(() => Math.max(...Object.keys(window.RESULTS_V2.pp['T8-120M']).filter((k) => k.startsWith('feynman|')).map((k) => +k.split('|')[1])));
}

test('every display of the Correlations view draws from a link, keeps it in the link and stays inside the page', async ({ page }) => {
  const errors = collectErrors(page);
  for (const [cv, sel] of [['contour', 'svg.v2corr path'], ['heat', 'svg.v2corr image'], ['points', 'svg.v2cpoints image'], ['trend', 'svg.v2corr circle'], ['matrix', 'svg.v2cmatrix .v2ccell'], ['vs', 'svg.v2corr image']]) {
    await page.goto(`${CORR}&cv=${cv}&cx=mdl_ratio&cy=log10_fvu_val`);
    await expect(page.locator(V2 + ' .v2tab.active')).toHaveAttribute('data-view', 'corr');
    await expect(page.locator(V2 + ' ' + sel).first(), cv).toBeAttached({ timeout: 15000 });
    expect(new URL(page.url()).searchParams.get('cv'), cv).toBe(cv);
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    expect(overflow, cv).toBeLessThanOrEqual(0);
  }
  expect(errors).toEqual([]);
});

test('a value at its metric\'s bound sits in a strip, and the strip holds exactly those runs', async ({ page }) => {
  const r = await feynmanRung(page);
  await page.goto(`/explorer.html?release=2026-09&v=corr&cv=contour&cx=log10_fvu_val&cy=log10_fvu_val&m=T8-120M&c=feynman&x=rung&r=${r}`);
  const table = page.locator(V2 + ' table.v2ctable');
  await expect(table).toBeVisible({ timeout: 15000 });
  const heads = await table.locator('thead th').allTextContents(), cells = await table.locator('tbody tr').first().locator('td').allTextContents();
  const col = heads.findIndex((h) => /log10 FVU Val = -15\.65/.test(h));
  expect(col, heads.join(' | ')).toBeGreaterThan(0);
  // the same share counted straight from the files the page loaded, on the exporter's grid: an exact fit is log10 of
  // the float64 epsilon, and it has its byte to itself
  const expected = await page.evaluate((rung) => {
    const D = window.RESULTS_V2, sp = D.metrics.find((m) => m.key === 'log10_fvu_val').pp, floor = Math.log10(Math.pow(2, -52));
    const code = Math.round((floor - sp.lo) / (sp.hi - sp.lo) * 252), draws = D.pp['T8-120M']['feynman|' + rung], P = window.RESULTS_V2_PP['2026-09'];
    let hit = 0, all = 0;
    for (const d of draws) { const b = atob(P[`T8-120M|feynman|${rung}|${d}`].v.log10_fvu_val); for (let i = 0; i < b.length; i++) { all += 1 / draws.length; if (b.charCodeAt(i) === code) { hit += 1 / draws.length; } } }
    return 100 * hit / all;
  }, r);
  expect(expected).toBeGreaterThan(5);   // feynman has exact fits at this budget: the comparison is not vacuous
  expect(Math.abs(parseFloat(cells[col]) - expected)).toBeLessThan(0.051);
});

test('a run picked in the points display shows its formulas and opens in Predictions', async ({ page }) => {
  const r = await feynmanRung(page);
  await page.goto(`/explorer.html?release=2026-09&v=corr&cv=points&cx=mdl_ratio&cy=log10_fvu_val&m=T8-120M&c=feynman&x=rung&r=${r}`);
  const svg = page.locator(V2 + ' svg.v2cpoints');
  await expect(svg).toBeVisible({ timeout: 15000 });
  // the strip of exact fits along the bottom is the widest strip and dense with runs: a tap along it lands on one
  await svg.scrollIntoViewIfNeeded();
  const strips = await svg.locator('rect.v2cstrip').evaluateAll((rs) => rs.map((e) => { const b = e.getBoundingClientRect(); return { x: b.x, y: b.y, w: b.width, h: b.height }; }));
  const bottom = strips.sort((a, b) => b.w - a.w || b.y - a.y)[0];
  let found = false;
  for (let k = 1; k < 40 && !found; k++) {
    await page.mouse.click(bottom.x + bottom.w * k / 40, bottom.y + bottom.h / 2);
    found = await page.locator(V2 + ' .v2csel').waitFor({ state: 'visible', timeout: 400 }).then(() => true, () => false);
  }
  expect(found).toBe(true);
  const sel = page.locator(V2 + ' .v2csel');
  await expect(sel).toContainText('feynman, problem');
  await expect(sel).toContainText('exactly -15.65');
  await expect(sel.locator('.v2predtruthf').first()).not.toHaveText('');
  const n = (await sel.locator('h3').textContent()).match(/problem (\d+), run (\d)/);
  await sel.locator('[data-act="corr-open"]').click();
  await expect(page.locator(V2 + ' .v2tab.active')).toHaveAttribute('data-view', 'preds');
  await expect.poll(() => { const q = new URL(page.url()).searchParams; return [q.get('ps'), q.get('pn'), q.get('pr'), q.get('r')]; }).toEqual(['feynman', n[1], n[2], String(r)]);
});

test('a cell of the matrix of rank correlations draws its two metrics', async ({ page }) => {
  await page.goto(`${CORR}&cv=matrix`);
  const cell = page.locator(V2 + ' .v2ccell').nth(40);
  await expect(cell).toBeAttached({ timeout: 15000 });
  const tip = await cell.locator('title').textContent();
  expect(tip).toMatch(/ρ = -?\d\.\d\d \[-?\d\.\d\d, -?\d\.\d\d\]/);   // every correlation comes with its interval
  const [cx, cy] = [await cell.getAttribute('data-cx'), await cell.getAttribute('data-cy')];
  await cell.click();
  const q = new URL(page.url()).searchParams;
  expect([q.get('cv'), q.get('cx'), q.get('cy')]).toEqual(['contour', cx, cy]);
  await expect(page.locator(V2 + ' svg.v2corr').first()).toBeVisible();
});

test('one metric under two methods: the diagonal, and the problems both solve exactly in the corner', async ({ page }) => {
  await page.goto(`${CORR}&cv=vs&cy=log10_fvu_val&ca=PySR&cb=T8-120M`);
  const svg = page.locator(V2 + ' svg.v2corr');
  await expect(svg).toBeVisible({ timeout: 15000 });
  await expect(svg.locator('line.zero')).toHaveCount(1);
  const corners = await svg.locator('rect.v2ccorner title').allTextContents();
  expect(corners.some((t) => /% of the run pairs in both strips/.test(t))).toBe(true);
  await expect(page.locator(V2 + ' .v2view')).toContainText('Paired differences');
});


// ---- Over the years: every method at one time per problem, against the date it was first made public ---------------
// data/publication_dates.js dates the published methods; the view reads every method at the time set on its bar (the
// same reading as every display at a position: between two budgets by blending them, nothing outside its timed budgets,
// only once every selected problem set is finished), one point per method and plot.
const ALL_PUBLIC = 'e2e,nesymres-100M,PySR,operon,gpgomea,dsr,udsr,rilsrols,qlattice,T8-3M,T8-20M,T8-120M,T8-120M-pysr,oracle';
const YEARS = '/explorer.html?release=2026-09&v=years&m=' + ALL_PUBLIC;
// the first word of a point's tooltip is its method's name, then ", first made public"
const pointNames = (svg) => svg.locator('circle title').evaluateAll((ts) => ts.map((t) => t.textContent.split(', first made public')[0]));
const notDrawn = (page) => page.locator(V2 + ' .v2view > p.v2hint').allTextContents();

test('Over the years: the tab opens a view whose x axis is the publication date, one point per dated method', async ({ page }) => {
  const errors = collectErrors(page);
  await page.goto('/explorer.html?release=2026-09&v=curves&m=' + ALL_PUBLIC + '&pm=time&pt=9');
  const tab = page.locator(V2 + ' .v2tab[data-view="years"]');
  await expect(tab).toHaveText('Over the years');
  await tab.click();
  await expect(page.locator(V2 + ' .v2tab.active')).toHaveAttribute('data-view', 'years');
  expect(new URL(page.url()).searchParams.get('v')).toBe('years');
  const charts = page.locator(V2 + ' .v2view svg.v2yearschart');
  await expect(charts.first()).toBeVisible({ timeout: 15000 });
  const dates = await page.evaluate(() => window.PUBLICATION_DATES);
  const labels = await page.evaluate(() => Object.fromEntries(window.RESULTS_V2.methods.map((m) => [m.key, m.label])));
  expect(Object.keys(dates).length).toBe(13);
  expect(dates.oracle).toBeUndefined();   // a reference, not a published method
  for (const [k, e] of Object.entries(dates)) {
    expect(labels[k], k).toBeTruthy();
    expect(e.date, k).toMatch(/^\d{4}-\d{2}(-\d{2})?$/); expect(e.precision, k).toBe(e.date.length === 10 ? 'day' : 'month');
    expect(e.event.length, k).toBeGreaterThan(5); expect(e.url, k).toMatch(/^https:\/\//);
  }
  const first = charts.first();
  const texts = await first.locator('text').allTextContents();
  expect(texts.some((t) => /first made public/.test(t)), 'x label').toBe(true);   // never a budget or a time
  expect(texts.some((t) => /budget|time per problem|\(s/.test(t)), 'no budget or time axis').toBe(false);
  const years = texts.filter((t) => /^20\d\d$/.test(t)).map(Number);
  expect(years.length).toBeGreaterThanOrEqual(3);
  expect(years).toEqual([...years].sort((a, b) => a - b));
  expect(years[0]).toBeLessThanOrEqual(2019); expect(years[years.length - 1]).toBeGreaterThanOrEqual(2025);
  // every dated method that has an answer at this time is exactly one point on every chart; every other one is named
  const notes = (await notDrawn(page)).join(' ');
  expect(notes).toContain('Oracle is a reference that is given the true formula, not a published method, so it has no publication date and is not drawn.');
  const n = await charts.count();
  expect(n).toBe(await page.evaluate(() => window.RESULTS_V2.metrics.filter((m) => m.tier === 'main').length));
  for (let i = 0; i < n; i++) {
    const names = await pointNames(charts.nth(i));
    const card = page.locator(V2 + ' .v2plot').nth(i), gone = (await card.locator('.v2yearsgone').allTextContents()).join(' ');
    expect(new Set(names).size, `chart ${i}: one point per method`).toBe(names.length);
    expect(names).not.toContain('Oracle');
    for (const k of Object.keys(dates)) {
      const drawn = names.includes(labels[k]);
      expect(drawn || notes.includes(labels[k] + ' ha') || notes.includes(labels[k] + ',') || gone.includes(labels[k]), `chart ${i}: ${labels[k]} drawn or named`).toBe(true);
    }
  }
  // at 9 s per problem every dated method of this release has an answer (E2E's budgets take up to 9.75 s, uDSR*'s from 8.54 s)
  const names0 = await pointNames(first);
  expect(names0.length).toBe(13);
  for (const k of Object.keys(dates)) { expect(names0, k).toContain(labels[k]); }
  const tip = await first.locator('circle title').first().textContent();
  expect(tip).toMatch(/, first made public (\d{1,2} )?[A-Z][a-z]+ 20\d\d \(.+\), at 9 s per problem \((budget [\d,]+|≈ interpolated between budgets [\d,]+ and [\d,]+)\): [\d.]+ % \(95 % interval [\d.]+ % to [\d.]+ %/);
  expect(tip).toMatch(/From [\d,]+ problems in 29 benchmarks/);
  // the x of a point is its date: the earliest method sits furthest left
  const xOf = (label) => first.evaluate((svg, lab) => { const t = [...svg.querySelectorAll('circle title')].find((x) => x.textContent.startsWith(lab + ', first')); return t ? +t.parentElement.getAttribute('cx') : null; }, label);
  expect(await xOf('GP-GOMEA')).toBeLessThan(await xOf('PySR'));
  expect(await xOf('PySR')).toBeLessThan(await xOf('E2E 93M'));
  expect(await xOf('E2E 93M')).toBeLessThan(await xOf('Flash-ANSR T8-120M'));
  // where each date comes from: a table, oldest first, each event linked
  await page.locator(V2 + ' .v2dates summary').click();
  const rows = page.locator(V2 + ' .v2dates tbody tr');
  await expect(rows).toHaveCount(13);
  await expect(rows.first()).toContainText('GP-GOMEA');
  expect(await rows.locator('a[href^="https://"]').count()).toBe(13);
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
  expect(overflow).toBeLessThanOrEqual(0);
  expect(errors).toEqual([]);
});

test('Over the years reads every method at the time set on its bar, never at a budget', async ({ page }) => {
  const errors = collectErrors(page);
  await page.goto(YEARS + '&yp=numeric_recovery_val&pm=time&pt=9');
  const chart = page.locator(V2 + ' .v2view svg.v2yearschart').first(), val = page.locator(V2 + ' .v2viewbar .v2posval');
  await expect(chart).toBeVisible({ timeout: 15000 });
  await expect(val).toHaveValue('9');
  await expect(page.locator(V2 + ' .v2viewbar .v2posunit')).toHaveText('s');
  await expect(page.locator(V2 + ' .v2viewbar button[data-set^="pm:"]')).toHaveCount(0);   // budgets are not comparable between methods
  const tips = async () => Object.fromEntries((await chart.locator('circle title').allTextContents()).map((t) => [t.split(', first made public')[0], t]));
  const before = await tips();
  await page.locator(V2 + ' .v2viewbar .v2stepbtn[aria-label="longer time"]').click();
  await expect(val).toHaveValue('10');
  expect(new URL(page.url()).searchParams.get('pt')).toBe('10');
  await expect.poll(async () => Object.values(await tips()).every((t) => t.includes('at 10 s per problem'))).toBe(true);
  const after = await tips();
  const value = (t) => t.match(/\): ([\d.]+ %)/)[1];
  const moved = Object.keys(after).filter((k) => before[k] && value(before[k]) !== value(after[k]));
  expect(moved.length, 'values move with the time').toBeGreaterThan(5);
  // E2E's budgets take at most 9.75 s per problem: at 10 s it has no answer, and the view says so
  expect(Object.keys(after)).not.toContain('E2E 93M');
  expect((await notDrawn(page)).join(' ')).toMatch(/E2E 93M has no value at 10 s per problem \(its budgets take [\d.]+ to [\d.]+ s per problem\)\./);
  // a time between two budgets is read by blending them, and the view names the two
  await expect(page.locator(V2 + ' .v2view')).toContainText(/≈ Interpolated: .*PySR between budgets [\d,]+ and [\d,]+/);
  // a link that asks for a budget still opens this display at a time
  await page.goto(YEARS + '&yp=numeric_recovery_val&pm=budget&r=64');
  await expect(chart).toBeVisible({ timeout: 15000 });
  await expect(page.locator(V2 + ' .v2viewbar .v2posunit')).toHaveText('s');
  expect(new URL(page.url()).searchParams.get('pm')).toBe('time');
  expect(+new URL(page.url()).searchParams.get('pt')).toBeGreaterThan(0);
  expect(errors).toEqual([]);
});

test('Over the years: plots are added, removed and given another metric, and the link carries them', async ({ page }) => {
  const errors = collectErrors(page);
  await page.goto(YEARS + '&yp=numeric_recovery_val&pt=3');
  const cards = page.locator(V2 + ' .v2plot'), yp = () => new URL(page.url()).searchParams.get('yp');
  await expect(cards).toHaveCount(1, { timeout: 15000 });
  await expect(cards.first().locator('.v2ysel')).toHaveAttribute('data-k', 'numeric_recovery_val');
  await expect(cards.first().locator('.v2xfix')).toHaveText('publication date');
  await expect(cards.first().locator('.v2xsel')).toHaveCount(0);   // the x axis is always the date
  await page.locator(V2 + ' .v2addplot').click();
  await expect(cards).toHaveCount(2);
  expect(yp().split(',').length).toBe(2);
  await pick(page, cards.nth(1).locator('.v2ysel'), 'mdl_ratio');
  await expect(cards.nth(1).locator('.v2ysel')).toHaveAttribute('data-k', 'mdl_ratio');
  expect(yp()).toBe('numeric_recovery_val,mdl_ratio');
  await expect(cards.nth(1).locator('svg.v2yearschart')).toContainText(/MDL/);
  await page.locator(V2 + ' .v2rmplot').first().click();
  await expect(cards).toHaveCount(1);
  expect(yp()).toBe('mdl_ratio');
  // the link opens the same view, plots and time; the Curves plots are left as they were
  const p = new URL(page.url()).searchParams.get('p');
  await page.goto(YEARS + '&yp=log10_fvu_val,mdl_ratio&pm=time&pt=3');
  await expect(cards).toHaveCount(2, { timeout: 15000 });
  await page.reload();
  await expect(page.locator(V2 + ' .v2tab.active')).toHaveAttribute('data-view', 'years');
  await expect(cards).toHaveCount(2, { timeout: 15000 });
  expect([await cards.nth(0).locator('.v2ysel').getAttribute('data-k'), await cards.nth(1).locator('.v2ysel').getAttribute('data-k')]).toEqual(['log10_fvu_val', 'mdl_ratio']);
  await expect(page.locator(V2 + ' .v2viewbar .v2posval')).toHaveValue('3');
  expect(new URL(page.url()).searchParams.get('p')).toBe(p);
  // the last plot removed: the tile to add one stays
  await page.locator(V2 + ' .v2rmplot').first().click();
  await page.locator(V2 + ' .v2rmplot').first().click();
  await expect(cards).toHaveCount(0);
  await expect(page.locator(V2 + ' .v2addplot')).toBeVisible();
  await expect(page.locator(V2 + ' .v2view')).toContainText('No plot yet');
  expect(yp()).toBe('');
  await page.reload();
  await expect(page.locator(V2 + ' .v2addplot')).toBeVisible();
  await expect(cards).toHaveCount(0);
  // another display's link carries no plots of this one
  await page.locator(V2 + ' .v2tab[data-view="curves"]').click();
  expect(new URL(page.url()).searchParams.has('yp')).toBe(false);
  expect(errors).toEqual([]);
});

test('Over the years names every method it does not draw, and why', async ({ page }) => {
  const errors = collectErrors(page);
  await page.goto(YEARS + '&yp=numeric_recovery_val&pm=time&pt=0.2');
  const chart = page.locator(V2 + ' .v2view svg.v2yearschart').first();
  await expect(chart).toBeVisible({ timeout: 15000 });
  const notes = (await notDrawn(page)).join(' ');
  expect(notes).toMatch(/E2E 93M has no value at 0\.2 s per problem \(its budgets take [\d.]+ to [\d.]+ s per problem\)\./);
  expect(notes).toMatch(/PySR has no value at 0\.2 s per problem/);
  expect(notes).toContain('Oracle is a reference that is given the true formula, not a published method, so it has no publication date and is not drawn.');
  const names = await pointNames(chart);
  for (const gone of ['E2E 93M', 'PySR', 'Oracle']) { expect(names).not.toContain(gone); }
  expect(names.length).toBeGreaterThan(0);
  // a method without an entry in the dates (here a fixture added to the release) is named, not drawn
  await withHalfAnswered(page);
  await page.goto('/explorer.html?release=2026-09&v=years&m=fixture-half,T8-120M&yp=numeric_recovery_val&pt=3');
  await expect(page.locator(V2 + ' .v2view svg.v2yearschart').first()).toBeVisible({ timeout: 15000 });
  expect((await notDrawn(page)).join(' ')).toContain('Fixture half answered has no publication date here, so it is not drawn.');
  expect(await pointNames(page.locator(V2 + ' .v2view svg.v2yearschart').first())).toEqual(['Flash-ANSR T8-120M']);
  // no problem set selected: nothing to average, and the view says what to do
  await page.locator(V2 + ' button[data-act="none"]').click();
  await expect(page.locator(V2 + ' .v2view')).toContainText('Select at least one problem set in the side panel.');
  await expect(page.locator(V2 + ' .v2view svg.v2yearschart')).toHaveCount(0);
  expect(errors).toEqual([]);
});

test('Over the years carries only the controls it can use, and its points follow the interval switches', async ({ page }) => {
  const shown = () => page.evaluate(() => [...document.querySelectorAll('#results-explorer-v2 [data-uses]')]
    .filter((e) => !e.hidden).flatMap((e) => e.dataset.uses.split(' ')));
  await page.goto(YEARS + '&yp=numeric_recovery_val&pt=9&band=1&cross=0');
  const chart = page.locator(V2 + ' .v2view svg.v2yearschart').first();
  await expect(chart).toBeVisible({ timeout: 15000 });
  const uses = await shown();
  for (const k of ['stat', 'ci', 'valid']) { expect(uses, k).toContain(k); }
  for (const k of ['plots', 'xaxis', 'focus', 'rung', 'base', 'rows']) { expect(uses, k).not.toContain(k); }
  const n = await chart.locator('circle').count();
  expect(await chart.locator('rect[opacity]').count()).toBe(n);   // a band: one shaded bar per point
  await page.locator(V2 + ' .v2cross').check();
  await expect(chart.locator('line[stroke-opacity]')).toHaveCount(n);   // a cross: one line per point
  await page.locator(V2 + ' .v2band').uncheck();
  await expect(chart.locator('rect[opacity]')).toHaveCount(0);
  await page.locator(V2 + ' .v2cross').uncheck();
  await expect(chart.locator('line[stroke-opacity]')).toHaveCount(0);
  await expect(chart.locator('circle')).toHaveCount(n);
});
