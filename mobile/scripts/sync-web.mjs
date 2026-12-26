import fs from "node:fs";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const mobileDir = path.resolve(__dirname, "..");
const frontendDir = path.resolve(mobileDir, "..", "frontend");
const wwwDir = path.resolve(mobileDir, "www");

const EXCLUDED_EXACT = new Set([
  ".DS_Store",
  "Thumbs.db",
  "desktop.ini",
  ".git",
  "node_modules",
]);

const EXCLUDED_PATTERNS = [
  /\.bak($|\.)/i,
  /\.tmp$/i,
  /\.swp$/i,
  /~$/,
];

function shouldExclude(name) {
  if (EXCLUDED_EXACT.has(name)) {
    return true;
  }
  return EXCLUDED_PATTERNS.some((pattern) => pattern.test(name));
}

function copyTree(srcDir, dstDir, stats) {
  fs.mkdirSync(dstDir, { recursive: true });
  const entries = fs.readdirSync(srcDir, { withFileTypes: true });

  for (const entry of entries) {
    if (shouldExclude(entry.name)) {
      stats.skipped += 1;
      continue;
    }

    const srcPath = path.join(srcDir, entry.name);
    const dstPath = path.join(dstDir, entry.name);

    if (entry.isDirectory()) {
      copyTree(srcPath, dstPath, stats);
    } else if (entry.isFile()) {
      fs.copyFileSync(srcPath, dstPath);
      const fileStat = fs.statSync(dstPath);
      stats.files += 1;
      stats.bytes += fileStat.size;
    }
  }
}

function main() {
  if (!fs.existsSync(frontendDir) || !fs.statSync(frontendDir).isDirectory()) {
    console.error(`[sync-web] Source frontend directory not found: ${frontendDir}`);
    process.exit(1);
  }

  fs.rmSync(wwwDir, { recursive: true, force: true });
  fs.mkdirSync(wwwDir, { recursive: true });

  const stats = { files: 0, bytes: 0, skipped: 0 };
  copyTree(frontendDir, wwwDir, stats);

  const kb = (stats.bytes / 1024).toFixed(1);
  console.log(
    `[sync-web] Synced ${stats.files} file(s) (${kb} KB) from ${frontendDir} -> ${wwwDir}` +
      (stats.skipped > 0 ? ` (skipped ${stats.skipped} excluded item(s))` : "")
  );

  // Export offline question bank bundle into mobile/www/offline-bank.json (gitignored)
  const exporter = path.join(__dirname, "export-offline-bank.py");
  if (fs.existsSync(exporter)) {
    const repoRoot = path.resolve(mobileDir, "..");
    const venvPy = path.join(repoRoot, ".venv", "Scripts", "python.exe");
    const pyExe = fs.existsSync(venvPy) ? venvPy : "python";
    const res = spawnSync(pyExe, [exporter], { cwd: repoRoot, stdio: "inherit" });
    if (res.status !== 0) {
      console.error("[sync-web] Failed to export offline-bank.json");
      process.exit(res.status || 1);
    }
  }
}

main();
