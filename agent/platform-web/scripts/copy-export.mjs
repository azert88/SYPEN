// Copies the static export (out/) into the folder the agent service serves at /platform.
// Only the entries of this export are replaced, so a renamed chunk never lingers and nothing else in the folder is touched.
import { cpSync, existsSync, readdirSync, rmSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const from = join(root, "out");
const to = resolve(root, "..", "energymind_agent", "service", "static", "platform");
if (!existsSync(join(from, "index.html"))) throw new Error(`no export at ${from}: run next build first`);
for (const name of readdirSync(from)) {
  rmSync(join(to, name), { recursive: true, force: true });
  cpSync(join(from, name), join(to, name), { recursive: true });
}
console.log(`export copied to ${to}`);
