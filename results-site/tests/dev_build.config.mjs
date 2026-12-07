// The suite of the built /dev tree (tools/build_dev_site.py): DEV_SITE names the tree, served on a port of its own.
import base from './playwright.config.mjs';

const SITE = process.env.DEV_SITE;
if (!SITE) { throw new Error('DEV_SITE: the built /dev tree (tools/build_dev_site.py)'); }

export default {
  ...base,
  testMatch: /dev_build\.check\.mjs$/,
  webServer: { command: `python3 -m http.server 8124 --bind 127.0.0.1 --directory "${SITE}"`, port: 8124, reuseExistingServer: false },
  use: { ...base.use, baseURL: 'http://localhost:8124' },
};
