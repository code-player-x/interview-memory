# 安卓手机 App 与多端进度同步指南

本项目通过 **Capacitor 7** 将现有 Web 前端打包为原生 Android APK（包名：`com.interviewmemory.app`，应用名：**面试八股文**），并与 FastAPI 后端配合实现 **电脑版 ↔ 安卓手机版实时进度同步**。

---

## 1. 多端同步工作原理

- **单一数据源**：作答记录、错题本、艾宾浩斯/SM-2 复习计划、热力图、个人笔记、番茄专注、待办清单、面经与成长目标全部存储在同一套后端数据库中。
- **学习断点同步**：新增 `study_progress` 表与 `GET/PUT /api/sync/progress`，自动同步背题模式当前分类、难度与看到的具体题目，电脑背到一半拿起手机直接接着看。
- **自动刷新**：App 从后台切回前台时自动拉取最新进度，也可点击顶栏的同步状态胶囊一键刷新。

---

## 2. 三种连接电脑/云端的方式

在手机 App 的 **「设置 → 多端同步与服务器连接」** 中可以随时切换服务器地址：

### 方式 A：USB 数据线直连（默认，零配置）
适合在电脑旁调试或桌面同步：
1. 电脑后端运行在 `http://127.0.0.1:8000`；
2. 数据线连手机并执行一次 `adb reverse tcp:8000 tcp:8000`（或运行 `.\scripts\start_mobile_sync.ps1`）；
3. 手机 App 服务器地址保持默认 **`http://127.0.0.1:8000`** 即可。

### 方式 B：拔掉数据线 · 同 Wi-Fi 局域网 / Tailscale 异地组网（免费）
1. 在电脑运行：
   ```powershell
   .\scripts\start_mobile_sync.ps1 -Lan
   ```
   （首次运行若 Windows 防火墙弹窗，勾选允许专用网络访问 8000 端口）
2. 终端会打印你电脑的局域网 IP（如 `http://192.168.1.20:8000`）或 Tailscale 组网 IP（如 `http://100.x.y.z:8000`）；
3. 在手机 App「设置 → 多端同步」填入该地址，点击 **「测试连接并保存」**。

### 方式 C：云服务器部署（推荐长期使用，电脑关机也能随时同步）
1. 按 [`docs/deploy.md`](deploy.md) 将后端部署到云服务器并开启 HTTPS 及 `APP_AUTH_USER` / `APP_AUTH_PASSWORD`；
2. 手机 App 填入 `https://你的域名`，输入用户名和密码点击 **「测试连接并保存」**；
3. App 会通过 `POST /api/mobile/login` 获取 30 天有效的 Bearer Token 并安全缓存，无需重复弹窗输入密码。

---

## 3. 本地重新编译与安装 APK

本机工具链位于 `D:\Android`（不占用 C 盘空间）：
- JDK 21：`D:\Android\jdk-21`
- Android SDK：`D:\Android\Sdk`
- Gradle 缓存：`D:\Android\.gradle`

修改前端代码后，一键同步资源并编译 Debug APK：

```powershell
cd mobile
npm run build:debug
```

生成的 APK 位于：
`mobile\android\app\build\outputs\apk\debug\app-debug.apk`

通过数据线直接覆盖安装到已连接手机（保留本地登录配置）：

```powershell
D:\Android\Sdk\platform-tools\adb.exe install -r mobile\android\app\build\outputs\apk\debug\app-debug.apk
```
