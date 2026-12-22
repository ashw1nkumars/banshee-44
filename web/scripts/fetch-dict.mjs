// Download the CMU Pronouncing Dictionary as a static asset for the page.
// The dictionary is not committed; see the attribution in the README and the page footer.
import { mkdir, stat, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const URL_ = "https://raw.githubusercontent.com/cmusphinx/cmudict/master/cmudict.dict";
const out = join(dirname(fileURLToPath(import.meta.url)), "..", "public", "cmudict.dict");

try {
  await stat(out);
  console.log(`${out} already exists`);
  process.exit(0);
} catch {
  // not there yet
}

const response = await fetch(URL_);
if (!response.ok) throw new Error(`download failed: ${response.status}`);
const text = await response.text();
if (text.length < 1_000_000 || !text.includes("hello ")) {
  throw new Error("downloaded file does not look like CMUdict");
}
await mkdir(dirname(out), { recursive: true });
await writeFile(out, text);
console.log(`wrote ${out} (${(text.length / 1e6).toFixed(1)} MB)`);
