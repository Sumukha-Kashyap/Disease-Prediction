import { cp, mkdir, writeFile } from "node:fs/promises";
import { resolve } from "node:path";

const root = resolve(import.meta.dirname, "..");
const source = resolve(root, "frontend");
const output = resolve(root, "dist");
const apiBaseUrl = process.env.API_BASE_URL || process.env.VITE_API_BASE_URL || "";

await mkdir(output, { recursive: true });
await cp(source, output, { recursive: true, force: true });
await writeFile(
  resolve(output, "config.js"),
  `window.APP_CONFIG = ${JSON.stringify({ API_BASE_URL: apiBaseUrl })};\n`,
  "utf8",
);

console.log(`Built frontend to dist with API_BASE_URL=${apiBaseUrl || "(relative /api)"}`);
