const fs = require("node:fs/promises");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const { chromium } = require("playwright");

const root = path.resolve(__dirname, "..");
const documents = {
  "full-paper": "UC_AutoMaiL_Alpha_Full_Paper.pdf",
  "tech-note": "UC_AutoMaiL_Alpha_Tech_Note_Overview.pdf",
};

async function main() {
  const output = path.join(root, "output", "pdf");
  await fs.mkdir(output, { recursive: true });
  const browser = await chromium.launch({ executablePath: process.argv[2] });
  try {
    const page = await browser.newPage();
    for (const [name, filename] of Object.entries(documents)) {
      const source = path.join(root, "docs", "alpha", name + ".html");
      await page.goto(pathToFileURL(source).href);
      await page.locator("main > .sheet h1").waitFor();
      await page.evaluate(() => document.fonts.ready);
      await page.pdf({
        path: path.join(output, filename),
        preferCSSPageSize: true,
        printBackground: true,
        tagged: true,
        outline: true,
      });
    }
  } finally {
    await browser.close();
  }
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
