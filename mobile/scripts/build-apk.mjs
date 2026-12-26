import fs from "node:fs";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const mobileDir = path.resolve(__dirname, "..");
const androidDir = path.resolve(mobileDir, "android");

const DEFAULT_ANDROID_ROOT = "D:\\Android";
const DEFAULT_JAVA_HOME = "D:\\Android\\jdk-21";
const DEFAULT_ANDROID_HOME = "D:\\Android\\Sdk";
const DEFAULT_GRADLE_USER_HOME = "D:\\Android\\.gradle";

function formatBytes(bytes) {
  const mb = (bytes / (1024 * 1024)).toFixed(2);
  return `${mb} MB (${bytes.toLocaleString("en-US")} bytes)`;
}

function hasValidJavaHome(dir) {
  if (!dir) return false;
  const exe = process.platform === "win32" ? "java.exe" : "java";
  return fs.existsSync(path.join(dir, "bin", exe));
}

function buildEnv() {
  const env = { ...process.env };

  if (!hasValidJavaHome(env.JAVA_HOME) && hasValidJavaHome(DEFAULT_JAVA_HOME)) {
    env.JAVA_HOME = DEFAULT_JAVA_HOME;
  }

  if (!env.ANDROID_HOME || !fs.existsSync(env.ANDROID_HOME)) {
    if (env.ANDROID_SDK_ROOT && fs.existsSync(env.ANDROID_SDK_ROOT)) {
      env.ANDROID_HOME = env.ANDROID_SDK_ROOT;
    } else if (fs.existsSync(DEFAULT_ANDROID_HOME)) {
      env.ANDROID_HOME = DEFAULT_ANDROID_HOME;
    }
  }

  if (env.ANDROID_HOME && (!env.ANDROID_SDK_ROOT || !fs.existsSync(env.ANDROID_SDK_ROOT))) {
    env.ANDROID_SDK_ROOT = env.ANDROID_HOME;
  }

  if (!env.GRADLE_USER_HOME && fs.existsSync(DEFAULT_ANDROID_ROOT)) {
    env.GRADLE_USER_HOME = DEFAULT_GRADLE_USER_HOME;
  }

  if (env.JAVA_HOME) {
    const javaBin = path.join(env.JAVA_HOME, "bin");
    const pathKey =
      Object.keys(env).find((key) => key.toLowerCase() === "path") || "PATH";
    const currentPath = env[pathKey] || "";
    const parts = currentPath.split(path.delimiter).filter(Boolean);
    const alreadyPresent = parts.some(
      (part) => part.toLowerCase() === javaBin.toLowerCase()
    );
    if (!alreadyPresent) {
      env[pathKey] = currentPath ? `${javaBin}${path.delimiter}${currentPath}` : javaBin;
    }
  }

  return env;
}

function findApk(variant) {
  const apkDir = path.join(androidDir, "app", "build", "outputs", "apk", variant);
  if (!fs.existsSync(apkDir)) {
    return null;
  }

  const preferred =
    variant === "release"
      ? ["app-release.apk", "app-release-unsigned.apk"]
      : ["app-debug.apk"];

  for (const name of preferred) {
    const candidate = path.join(apkDir, name);
    if (fs.existsSync(candidate)) {
      return candidate;
    }
  }

  const anyApk = fs
    .readdirSync(apkDir)
    .find((entry) => entry.toLowerCase().endsWith(".apk"));
  return anyApk ? path.join(apkDir, anyApk) : null;
}

function main() {
  const rawVariant = (process.argv[2] || "debug").trim().toLowerCase();
  if (rawVariant !== "debug" && rawVariant !== "release") {
    console.error(
      `[build-apk] Unsupported build variant "${rawVariant}". Expected "debug" or "release".`
    );
    process.exit(1);
  }

  if (!fs.existsSync(androidDir)) {
    console.error(`[build-apk] Android project directory not found: ${androidDir}`);
    process.exit(1);
  }

  const isWindows = process.platform === "win32";
  const gradlewFile = isWindows ? "gradlew.bat" : "gradlew";
  const gradlewPath = path.join(androidDir, gradlewFile);
  if (!fs.existsSync(gradlewPath)) {
    console.error(`[build-apk] Gradle wrapper not found: ${gradlewPath}`);
    process.exit(1);
  }

  const gradleTask = rawVariant === "release" ? "assembleRelease" : "assembleDebug";
  const env = buildEnv();

  console.log(`[build-apk] Variant:          ${rawVariant} (${gradleTask})`);
  console.log(`[build-apk] Android project:  ${androidDir}`);
  console.log(`[build-apk] JAVA_HOME:        ${env.JAVA_HOME || "(not set)"}`);
  console.log(`[build-apk] ANDROID_HOME:     ${env.ANDROID_HOME || "(not set)"}`);
  console.log(`[build-apk] GRADLE_USER_HOME: ${env.GRADLE_USER_HOME || "(default)"}`);

  const command = isWindows ? process.env.ComSpec || "cmd.exe" : gradlewPath;
  const args = isWindows ? ["/c", gradlewFile, gradleTask] : [gradleTask];

  const result = spawnSync(command, args, {
    cwd: androidDir,
    env,
    stdio: "inherit",
  });

  if (result.error) {
    console.error(`[build-apk] Failed to invoke Gradle: ${result.error.message}`);
    process.exit(1);
  }

  if (typeof result.status === "number" && result.status !== 0) {
    console.error(`[build-apk] Gradle exited with code ${result.status}`);
    process.exit(result.status);
  }

  const apkPath = findApk(rawVariant);
  if (!apkPath) {
    console.error(
      `[build-apk] Build succeeded, but no APK was found under ${path.join(
        androidDir,
        "app",
        "build",
        "outputs",
        "apk",
        rawVariant
      )}`
    );
    process.exit(1);
  }

  const apkStat = fs.statSync(apkPath);
  console.log("");
  console.log("[build-apk] APK build succeeded!");
  console.log(`[build-apk] Path: ${apkPath}`);
  console.log(`[build-apk] Size: ${formatBytes(apkStat.size)}`);
}

main();
