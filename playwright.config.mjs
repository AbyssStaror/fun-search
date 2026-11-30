import { defineConfig } from "@playwright/test";

const baseURL = "http://127.0.0.1:8765/fun-search/";

export default defineConfig({
  testDir: "./tests",
  testMatch: "**/*.spec.mjs",
  use: { baseURL, browserName: "chromium", channel: process.env.PLAYWRIGHT_CHROMIUM_CHANNEL },
  webServer: {
    command: "python -m mkdocs serve --no-livereload -a 127.0.0.1:8765",
    url: baseURL,
    reuseExistingServer: !process.env.CI,
    timeout: 60_000,
  },
});
