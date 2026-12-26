# 工程化与 DevOps

> 题目数量：**102** ｜ 渲染时间：自动 ｜ 源：authored/engineering.jsonl

---

## 1. docker技术的三大核心概念是什么？

> 原题 ID：`q0885`

**高频程度**：★★★★★

**考察点**：面试官考察容器化原理：namespace 隔离、cgroup 资源限制、镜像分层与 Copy-on-Write、Dockerfile 最佳实践，以及容器与虚拟机的本质区别；重点看你是否理解‘轻量、可移植、隔离’背后的实现。

**回答框架**：

镜像打包只读文件层和配置，容器是基于镜像创建的运行实例，镜像仓库由 Registry 托管以供存储和分发。

**参考回答**：

- **镜像**：镜像是一种轻量级、可执行的独立软件包，它包含运行某个软件所需的所有内容。我们把应用程序和配置依赖打包好形成一个可交付的运行环境（包括代码、运行时需要的库、环境变量和配置文件等），这个打包好的运行环境就是image镜像文件。
- **容器**：容器是基于镜像创建的，是镜像运行起来之后的一个实例。容器才是真正运行业务程序的地方。如果把镜像比作程序里面的类，那么容器就是对象。
- **镜像仓库**：存放镜像的地方。研发工程师打包好镜像之后需要把镜像上传到镜像仓库中去，然后有仓库权限的人就可以运行拉取镜像来运行容器了。

**常见追问**：Docker 网络模式（bridge/host/none）分别在什么场景用？

---

## 2. docker中是如何实现容器隔离的？

> 原题 ID：`q0886`

**高频程度**：★★★★★

**考察点**：面试官考察容器化原理：namespace 隔离、cgroup 资源限制、镜像分层与 Copy-on-Write、Dockerfile 最佳实践，以及容器与虚拟机的本质区别；重点看你是否理解‘轻量、可移植、隔离’背后的实现。

**回答框架**：

按资源视图区分命名空间，补充控制组限额和进程权限约束。

**参考回答**：

容器是使用宿主内核运行的进程组合。Linux namespaces 改变进程能观察到的资源视图。

- PID、Network、Mount 分别隔离进程编号、网络栈和挂载点视图。
- IPC 隔离系统 V IPC 等资源，UTS 隔离主机名和 NIS 域名。
- User 可映射容器内外的用户与组 ID。Cgroup namespace 隔离进程看到的控制组根视图，本身不负责限额。

控制组负责资源计量和限制。能力集、seccomp 与安全模块可限制操作范围。实际隔离取决于运行参数，使用宿主网络或共享命名空间会改变边界。

**常见追问**：Docker 网络模式（bridge/host/none）分别在什么场景用？

---

## 3. Docker的工作原理是什么？

> 原题 ID：`q0887`

**高频程度**：★★★★★

**考察点**：面试官考察容器化原理：namespace 隔离、cgroup 资源限制、镜像分层与 Copy-on-Write、Dockerfile 最佳实践，以及容器与虚拟机的本质区别；重点看你是否理解‘轻量、可移植、隔离’背后的实现。

**回答框架**：

① 命名空间(Namespaces)：实现进程、网络、文件系统等资源的隔离，使每个容器拥有独立的运行环境
2. 控制组(Cgroups)：限制和隔离容器对CPU、内存等系统资源的使用
3. 联合文件系统(UnionFS)：通过分层镜像实现高效的文件系统管理，容器层可读写，镜像层只读
4. 容器运行时(如runc)：负责容器生命周期的管理，与操作系统内核交互
5. Docker引擎：包含守护进程(dockerd)、REST API和CLI接口，管理镜像、容器、网络等

**参考回答**：

Docker是一个开源的应用容器引擎，它允许开发者将应用及其依赖打包到一个可移植的容器中，然后发布到任何流行的Linux或Windows机器上。它的运行原理主要涉及以下几个关键概念：

1. **镜像（Image）**：这是构建容器的基础，可以理解为一个只读模板，包含了创建容器所需的文件系统和运行环境。通常从Dockerfile构建而来，其中包含了一系列命令，用于定义如何组装该镜像。
2. **容器（Container）**：是镜像的一个运行实例。你可以通过Docker CLI或者API来启动、停止、移动、删除容器等操作。每个容器都是相互隔离的，并拥有自己的文件系统、网络配置、进程空间等。
3. **命名空间(Namespaces)**：实现进程、网络、文件系统等资源的隔离，使每个容器拥有独立的运行环境
4. **控制组(Cgroups)**：限制和隔离容器对CPU、内存等系统资源的使用
5. **联合文件系统(UnionFS)**：通过分层镜像实现高效的文件系统管理，容器层可读写，镜像层只读
6. **容器运行时(如runc)**：负责容器生命周期的管理，与操作系统内核交互
7. **Docker引擎**：包含守护进程(dockerd)、REST API和CLI接口，管理镜像、容器、网络等

总结来说，Docker利用Linux的命名空间和控制组功能为应用程序提供了一个隔离的运行环境，并通过联合文件系统实现高效、快速的部署和分发。这种设计使得开发者能够专注于应用程序本身的开发，而无需担心部署环境的差异性问题。

以典型 Linux 环境的 `docker run` 为例，CLI 通过 API 请求 dockerd。镜像和配置就绪后，dockerd 通过 containerd 管理容器任务，常见的 containerd-shim 调用 runc 等 OCI 运行时创建隔离环境并启动进程。runc 完成启动后可以退出，shim 继续衔接进程生命周期、标准流与退出状态。具体组件由平台和运行时配置决定。

**常见追问**：如何把一个几 G 的镜像瘦身到几百 M？多阶段构建怎么写？

---

## 4. Cgroup和命名空间的区别？

> 原题 ID：`q0888`

**高频程度**：★★★★★

**考察点**：面试官考察容器化原理：namespace 隔离、cgroup 资源限制、镜像分层与 Copy-on-Write、Dockerfile 最佳实践，以及容器与虚拟机的本质区别；重点看你是否理解‘轻量、可移植、隔离’背后的实现。

**回答框架**：

比较资源视图与配额，分别给出 PID 隔离和 CPU、内存限制示例。

**参考回答**：

Namespace 解决进程能看到什么。例如 PID namespace 让进程在容器内拥有独立编号，Network namespace 提供独立网络视图，Mount、UTS、IPC 和 User 分别涉及挂载点、主机名、进程间通信和身份映射。

Cgroup 负责按进程组统计、分配和限制资源。例如在 cgroup v2 下可用 cpu.max 限制 CPU 带宽，用 memory.max 控制内存上限，用 pids.max 限制任务数。CPU 配额用尽可能受到节流，内存回收不足时可能触发组内 OOM。

两者可独立使用。Cgroup namespace 只是改变进程看到的控制组路径，不会自动设置资源上限。

**常见追问**：如何把一个几 G 的镜像瘦身到几百 M？多阶段构建怎么写？

---

## 5. docker与传统虚拟机的区别？

> 原题 ID：`q0890`

**高频程度**：★★★★★

**考察点**：比较容器与虚拟机的内核边界、资源、启动和隔离。

**回答框架**：

比较容器与虚拟机的内核边界、资源、启动和隔离。

**参考回答**：

常见 Linux 容器把应用及用户态依赖打包，进程共享运行环境的 Linux 内核，通过命名空间隔离进程、文件和网络视图，用 cgroup 计量并限制资源。传统虚拟机由虚拟化层提供虚拟硬件，每台客户机运行自己的内核和用户空间。

容器通常启动快、额外内存开销小，适合一致交付和弹性扩缩。虚拟机需要启动客户机系统，能提供不同内核环境和独立的内核故障边界。实际性能还受 I/O、资源争用及配置影响。

容器内 UID 0 的实际权限取决于用户命名空间、能力、挂载和安全策略。默认配置下数值可能对应宿主 root，但权限受限制。用户映射或 rootless 模式又有不同边界。虚拟机也需要更新和隔离。多租户可在虚拟机内再运行容器，桌面系统运行 Linux 容器也可能依赖虚拟机。

**常见追问**：容器内 UID 为 0 时，哪些配置决定它对宿主文件的访问权限？

---

## 6. 为什么 CentOS 安装镜像和同一发行版的容器镜像体积差异很大？

> 原题 ID：`q0891`

**高频程度**：★★★★★

**考察点**：面试官考察容器化原理：namespace 隔离、cgroup 资源限制、镜像分层与 Copy-on-Write、Dockerfile 最佳实践，以及容器与虚拟机的本质区别；重点看你是否理解‘轻量、可移植、隔离’背后的实现。

**回答框架**：

比较安装介质与用户态文件，说明共享内核、依赖裁剪和不同体积口径。

**参考回答**：

完整发行版安装镜像可能包含内核、引导和安装工具，以及大量可选软件包。普通 Linux 容器共享运行环境的内核，镜像只需打包应用所需的用户态根文件系统与配置，所以精简镜像通常更小。

这取决于实际打包内容。加入编译工具链、模型或大型依赖后，容器镜像也可能很大。比较时还要区分压缩传输体积、解压后的大小和本机去除共享层后的增量占用。

**常见追问**：Docker 网络模式（bridge/host/none）分别在什么场景用？

---

## 7. 讲一下镜像的分层结构以及为什么要使用镜像的分层结构？

> 原题 ID：`q0892`

**高频程度**：★★★★★

**考察点**：面试官考察容器化原理：namespace 隔离、cgroup 资源限制、镜像分层与 Copy-on-Write、Dockerfile 最佳实践，以及容器与虚拟机的本质区别；重点看你是否理解‘轻量、可移植、隔离’背后的实现。

**回答框架**：

① alpine：（最小化镜像）基于 Alpine Linux，体积极小（仅 5MB 左右），适合生产环境。示例：nginx:alpine、python:3.9-alpine
2. slim 或 buster-slim/bullseye-slim：（平衡大小和兼容性）基于 Debian 的精简版，比完整版更小，但比 Alpine 兼容性更好。示例：node:18-slim、python:3.9-slim
3. 有多个镜像都从相同的 base 镜像构建而来，那么 Docker Host 只需在磁盘上保存一份 base 镜像；同时内存中也只需加载一份 base 镜像，就可以为所有容器服务了。而且镜像的每一层都可以被共享。
4. 写时复制（Copy-on-Write, CoW）：
5. 如果容器需要修改文件（如编辑 /etc/hosts），Docker 会先从镜像层复制该文件到容器层，再修改。
6. 原始镜像层的文件保持不变，修改仅存在于容器层。
7. 生命周期：容器层随容器删除而销毁（除非通过 docker commit 持久化为新镜像）

**参考回答**：

**镜像的分层结构**

一个新的镜像是从 `base` 镜像一层一层叠加生成的。每安装一个软件，在 `Dockerfile` 中使用 `RUN` 指令，就会在现有镜像的基础上增加一层。这样一层一层的叠加最后构成整个镜像。

因此，当我们使用 `docker pull` 拉取一个镜像时，会看到 Docker 是一层层拉取的。

> - **`alpine`**：（最小化镜像）基于 Alpine Linux，**体积极小**（仅 5MB 左右），适合生产环境。示例：`nginx:alpine`、`python:3.9-alpine`
> - **`slim` 或** `buster-slim`**/**`bullseye-slim`：（平衡大小和兼容性）基于 Debian 的精简版，比完整版更小，但比 Alpine 兼容性更好。示例：`node:18-slim`、`python:3.9-slim`

**使用镜像分层结构的好处**

分层结构最大的好处是共享资源。例如：

- 有多个镜像都从相同的 `base` 镜像构建而来，那么 Docker Host 只需在磁盘上保存一份 `base` 镜像；同时内存中也只需加载一份 `base` 镜像，就可以为所有容器服务了。而且镜像的每一层都可以被共享。

> 1. **镜像层（Image Layers）**
>
> **只读（Read-Only）**：镜像由多个**只读层**叠加组成，`RUN`、`COPY` 和 `ADD` 通常产生文件系统差异，`ENV`、`CMD` 等主要修改镜像配置，不一定增加文件系统层。
>
> 1. **容器层（Container Layer）**
>
> **可写层（Writable Layer）**：当通过镜像启动容器时，Docker 会在所有镜像层之上添加一个**唯一的可写层**（称为“容器层”）。
>
> - **写时复制（Copy-on-Write, CoW）**：
>
>   - 如果容器需要修改文件（如编辑 镜像内的普通文件 `/etc/nginx/nginx.conf`（未被挂载覆盖时）），Docker 会先从镜像层复制该文件到容器层，再修改。
>   - 原始镜像层的文件保持不变，修改仅存在于容器层。
> - **生命周期**：容器层随容器删除而销毁（除非通过 `docker commit` 持久化为新镜像）
> - **只有最上层是可写的**，其他所有层均为只读。
> - **并非交替存在**，而是镜像层在下，容器层在上。

**总结**

- **分层结构**：通过逐层叠加的方式构建镜像，每层包含特定的变更（如安装软件）。
- **资源共享**：相同的基础镜像可以被多个容器共享，减少存储和内存的占用。
- **高效利用资源**：避免重复存储相同的数据，提高资源利用率。

这种分层结构使得 Docker 镜像更加轻量级和高效，同时便于管理和更新。

**常见追问**：容器和宿主机共享内核，如何防止容器逃逸和 resource 抢占？

---

## 8. 讲一下容器的Copy-on-Write特性，修改容器里面的内容会修改镜像吗？

> 原题 ID：`q0893`

**高频程度**：★★★★★

**考察点**：容器镜像只读层与可写层。

**回答框架**：

按读取、首次可写访问、后续修改和删除解释联合挂载与性能代价。

**参考回答**：

以 Linux OverlayFS 为例，镜像层提供一个或多个只读 lowerdir，容器的可写层为 upperdir，合并视图展示最终路径。相同路径通常优先看上层。

- 只读访问下层文件可直接读下层，不需要复制文件数据。

- 仅在下层存在的普通文件第一次需要可写访问时，通常发生 copy_up。内核准备上层父目录并复制文件及所需元数据，之后的写操作落在上层。仅修改少量内容也可能导致大文件复制。使用 metacopy 等特性时，仅修改元数据可能推迟数据复制。

- 删除下层文件时，上层以 whiteout 隐藏它。常见表示有设备号 0/0 的字符设备或带特定扩展属性的零长度普通文件。下层镜像仍然存在，目录还可标记为 opaque。

容器共享镜像层，各自写入相互隔离。大文件频繁修改及需持久化的数据库数据通常放在卷中，减少复制和可写层生命周期带来的影响。

**常见追问**：删除容器再创建时哪些修改仍会保留？

---

## 9. 简单描述一下Dockerfile的整个构建镜像过程？

> 原题 ID：`q0894`

**高频程度**：★★★★★

**考察点**：按构建上下文、分阶段依赖、缓存和导出解释镜像生成。

**回答框架**：

按构建上下文、分阶段依赖、缓存和导出解释镜像生成。

**参考回答**：

现代 Docker 常用 BuildKit。构建命令指定 Dockerfile 与上下文，.dockerignore 排除无需传入的文件。Dockerfile 前端解析阶段和指令，将依赖表示为构建图。FROM 指定基础阶段，COPY 可以从上下文或其他阶段获取产物。

构建器按依赖执行可达步骤，独立阶段可并行。缓存键受指令、输入及挂载等影响，命中时复用已有结果。RUN 在构建环境中执行命令，文件系统变化形成快照。ENV、CMD、ENTRYPOINT 等可以主要修改镜像配置，不应机械地把每行都算成一个新的文件层。

多阶段构建通常仅把必要产物复制到运行阶段。最终导出镜像层、配置和清单，按构建器和输出选项加载到本地或推送。CMD 和 ENTRYPOINT 定义容器启动时的行为，不会在构建时启动业务服务。

**常见追问**：为什么先复制依赖清单、安装依赖，再复制业务代码，常能提高缓存命中率？

---

## 10. Dockerfile 中 ADD 和 COPY 的区别是什么？

> 原题 ID：`q0895`

**高频程度**：★★★★★

**考察点**：按本地复制、归档解包和远程输入区分 COPY 与 ADD。

**回答框架**：

按本地复制、归档解包和远程输入区分 COPY 与 ADD。

**参考回答**：

两者都能把构建上下文中的文件或目录加入镜像。只需复制时优先用 COPY，需要 ADD 的额外行为时再选 ADD。

| 能力 | COPY | ADD |
|---|---|---|
| 普通文件和目录 | 按构建上下文路径复制 | 同样支持 |
| 多阶段构建 | 可用 `--from` 从先前阶段、镜像或命名上下文复制 | 不提供相同的 `--from` 参数 |
| 本地 tar 归档 | 原样复制文件 | 默认按内容识别可解包的 tar 归档并解包，普通单文件 gzip 并不等同于 tar |
| 远程来源 | 不能直接指定 HTTP URL 为文件源 | 可从 HTTP(S) URL 或 Git 仓库获取内容，远程 tar 文件默认不自动解包 |

假定构建上下文中的 app.tar.gz 是有效的 gzip 压缩 tar 归档：

```dockerfile
FROM scratch
# 保留原始归档
COPY app.tar.gz /archives/
# 把归档中的文件展开到 /app/
ADD app.tar.gz /app/
```

本地归档的识别依据是内容，不能只凭扩展名判断。若需要远程材料，应固定版本或校验摘要，避免同一份 Dockerfile 随时间得到不同内容。

**常见追问**：将本地 tar 换成远程 URL 后，产物目录可能有什么变化？

---

## 11. Dockerfile构建镜像出现异常，如何排查？

> 原题 ID：`q0896`

**高频程度**：★★★★★

**考察点**：从构建阶段、输入、缓存和平台定位 Docker 构建异常。

**回答框架**：

从构建阶段、输入、缓存和平台定位 Docker 构建异常。

**参考回答**：

先保留完整命令、构建器、目标平台和首次报错。可用 docker buildx build --progress=plain . 查看具体步骤。区分 Dockerfile 解析失败、基础镜像解析失败、COPY 找不到输入、RUN 命令退出异常和导出失败。

检查上下文根、.dockerignore、大小写、WORKDIR、构建参数的作用域和多阶段复制路径。下载失败再看网络、证书、仓库权限和依赖版本。执行格式错误检查架构和可执行权限，资源异常检查磁盘空间和内存。

用 --target 构建已命名的前置阶段，必要时增加临时诊断阶段观察文件和版本，避免打印凭据。BuildKit 失败不保证留下能直接 docker exec 的运行中容器。可对照关闭缓存的结果验证缓存假设，注意重新拉取基础镜像是另一个选项。修正后恢复正常缓存与正式构建并做运行验证。

**常见追问**：怎样分辨文件被 .dockerignore 排除和 COPY 路径写错？

---

## 12. 容器中什么是tty？

> 原题 ID：`q0897`

**高频程度**：★★★★★

**考察点**：面试官考察容器化原理：namespace 隔离、cgroup 资源限制、镜像分层与 Copy-on-Write、Dockerfile 最佳实践，以及容器与虚拟机的本质区别；重点看你是否理解‘轻量、可移植、隔离’背后的实现。

**回答框架**：

区分保持输入和分配终端，比较 -i、-t、-it 对交互与标准流的影响。

**参考回答**：

在 Docker 中，`-t` 为容器进程分配伪终端（PTY），让程序按终端环境处理提示符、行编辑、颜色和缓冲。`-i` 控制标准输入保持打开。

- 仅用 `-i` 适合管道输入，程序未必检测到终端。
- 仅用 `-t` 会分配终端，但不保证用户能持续输入。
- `-it` 常用于交互式 shell，例如 `docker exec -it app sh`，前提是镜像里存在 sh。

分配 TTY 后，程序的标准输出与标准错误通常通过同一个终端流返回。需要脚本分别处理两路日志时，通常不分配 TTY。

**常见追问**：如何把一个几 G 的镜像瘦身到几百 M？多阶段构建怎么写？

---

## 13. 如何进入容器？使用哪个命令？

> 原题 ID：`q0898`

**高频程度**：★★★★★

**考察点**：面试官考察容器化原理：namespace 隔离、cgroup 资源限制、镜像分层与 Copy-on-Write、Dockerfile 最佳实践，以及容器与虚拟机的本质区别；重点看你是否理解‘轻量、可移植、隔离’背后的实现。

**回答框架**：

exec 启动独立进程，attach 连接原进程。说明镜像与交互条件、退出和脱离的区别。

**参考回答**：

通常用 `docker exec -it app sh` 在运行中的 app 容器内新建进程。镜像有 Bash 时也可用 bash。退出这个 shell 通常不会终止容器主进程。极简镜像不一定带 shell。

`docker attach app` 连接已有主进程的标准流，不会自动启动 shell。对于以交互 TTY 启动的容器，可依次按 Ctrl+P、Ctrl+Q 脱离而保留进程。Ctrl+C 可能影响主进程。非 TTY 附着时可用 `--sig-proxy=false` 关闭客户端的信号代理，不应把它当成通用的终端按键屏蔽。

**常见追问**：容器和宿主机共享内核，如何防止容器逃逸和 resource 抢占？

---

## 14. k8s中，pod是什么？

> 原题 ID：`q0901`

**高频程度**：★★★★★

**考察点**：面试官考察你对 Kubernetes 核心抽象（Pod/Deployment/Service/PV-PVC）、调度与自愈机制、以及生产级运维（探针、滚动更新、资源限制、网络与服务发现）的掌握；能否把‘声明式 API + 控制器调谐’的思想讲清楚是关键。

**回答框架**：

① 容器集合：Pod 通常包含一个或多个容器，这些容器是协同工作的，例如一个主应用程序容器和一个或多个辅助容器
2. 共享存储：Pod 可以定义一组共享存储卷，这些存储卷可以被 Pod 中的所有容器访问。这使得容器间可以方便地共享数据。
3. 网络：每个 Pod 都会被分配一个唯一的 IP 地址，Pod 内的所有容器共享这个 IP 地址和端口空间，并通过 localhost 相互通信。Pod 之间的通信则需要使用服务
4. 生命周期：Pod 是临时性的实体。一旦 Pod 被创建，它将被调度到某个节点上运行，直到它被终止或删除。如果节点发生故障，Pod 不会自动重新调度到其他节点，而是通常由控制器
5. 重启策略：Pod 定义了重启策略
6. 亲密性应用：由于 Pod 中的容器共享相同的上下文和资源，因此非常适合那些需要紧密协作的应用程序组件。
7. 管理方式：尽管可以直接创建 Pod，但在实践中，通常是通过更高层次的控制器

**参考回答**：

在K8s中，Pod 是最小的可部署单元，是一个容器组，是 Kubernetes 中应用程序运行的基本执行环境。一个 Pod 可以包含一个或多个紧密相关的容器，这些容器共享存储、网络和规范化的配置，如 IP 地址和端口空间，并且它们之间可以通过 localhost 进行通信。

以下是关于 Kubernetes Pod 的一些关键点：

1. **容器集合**：Pod 通常包含一个或多个容器，这些容器是协同工作的，例如一个主应用程序容器和一个或多个辅助容器（如日志处理或者监控工具）。所有容器在同一个 Pod 中共享资源和环境。
2. **共享存储**：Pod 可以定义一组共享存储卷，这些存储卷可以被 Pod 中的所有容器访问。这使得容器间可以方便地共享数据。
3. **网络**：普通 Pod 通常分配自己的 IP 地址（使用宿主网络等情形例外），Pod 内的所有容器共享这个 IP 地址和端口空间，并通过 localhost 相互通信。网络和策略允许时可直接通过 Pod IP 通信。Pod 重建后地址可能改变，通常用 Service 提供稳定服务名和访问入口，并将流量分配到可用后端。
4. **生命周期**：Pod 是临时性的实体。一旦 Pod 被创建，它将被调度到某个节点上运行，直到它被终止或删除。如果节点发生故障，Pod 不会自动重新调度到其他节点，而是通常由控制器（如 ReplicaSet、Deployment 等）根据定义的策略来管理 Pod 的重新创建。
5. **重启策略**：Pod 定义了重启策略（`restartPolicy`），它可以是 `Always`、`OnFailure` 或者 `Never`。此策略应用于 Pod 中的所有容器。
6. **亲密性应用**：由于 Pod 中的容器共享相同的上下文和资源，因此非常适合那些需要紧密协作的应用程序组件。
7. **管理方式**：尽管可以直接创建 Pod，但在实践中，通常是通过更高层次的控制器（如 Deployment、StatefulSet 或 DaemonSet）来管理和控制 Pod 的生命周期，这样可以提供更好的自愈能力和扩展性。

总之，Pod 在 Kubernetes 中扮演着核心角色，它是容器化应用的封装单元，支持容器间的资源共享和紧密协作。

**常见追问**：Deployment 滚动更新中途出问题，如何快速回滚并保证流量无损？

---

## 15. k8s中pod中的pause容器是什么？

> 原题 ID：`q0903`

**高频程度**：★★★★★

**考察点**：Pod 沙箱、共享命名空间及容器重启的影响。

**回答框架**：

先说明 Pod sandbox 的生命周期，再分清运行时、网络插件、kubelet 和业务容器的责任。

**参考回答**：

在常见 Linux Kubernetes 实现中，kubelet 通过 CRI 请求容器运行时创建 Pod sandbox。pause 容器常用来持有共享的命名空间，使其生命周期独立于任意一个业务容器。实现可以采用其他沙箱形式。

同一普通 Pod 的容器通常共享网络命名空间，包括 IP、端口空间和回环接口，因此可以通过 localhost 互访，也可能发生端口冲突。网络接口、路由及 IP 由运行时协调网络插件配置。业务容器单独重启时，只要原沙箱还在，Pod 网络通常不变；重建沙箱或替换 Pod 时 IP 可能变化。hostNetwork 则使用宿主机网络。

Pod 定义的卷可由不同容器按需挂载。卷准备和挂载涉及 kubelet、存储插件与运行时，各容器仍有各自的根文件系统。默认不共享进程命名空间，启用 shareProcessNamespace 后容器才可在 Pod 的共享 PID 命名空间中看到彼此进程，沙箱进程通常作为 PID 1 负责回收孤儿进程。

**常见追问**：只重启业务容器和重建 Pod 沙箱，对 IP 与进程树分别有何影响？

---

## 16. Kubernetes 控制器如何工作？常见的工作负载控制器分别负责什么？

> 原题 ID：`q0904`

**高频程度**：★★★★★

**考察点**：面试官考察你对 Kubernetes 核心抽象（Pod/Deployment/Service/PV-PVC）、调度与自愈机制、以及生产级运维（探针、滚动更新、资源限制、网络与服务发现）的掌握；能否把‘声明式 API + 控制器调谐’的思想讲清楚是关键。

**回答框架**：

先讲调谐循环，再按长期副本、有状态服务、节点守护和批任务举例。

**参考回答**：

Kubernetes 控制器观察 API 中的期望状态和实际状态，在两者不一致时采取动作，再持续观察和重试。资源对象描述期望，控制器负责调谐，最终能否达到目标还取决于调度、配额、镜像和节点等条件。

- Deployment 控制器通过调整 ReplicaSet 实现滚动更新和回滚。ReplicaSet 控制器增删 Pod 以逼近期望副本数。
- StatefulSet 控制器为副本提供稳定的序号和身份，可配合卷声明模板使用独立持久卷。默认有序管理，也可为扩缩容配置并行策略。
- DaemonSet 控制器在每个符合条件的节点上安排守护 Pod，常用于日志和监控代理。
- Job 控制器负责一次性任务的完成数与失败重试。CronJob 控制器按计划创建 Job，任务本身要考虑重复执行。

以删除一个受管 Pod 为例，ReplicaSet 观察到副本不足后会创建替代 Pod，调度器选择节点，kubelet 在该节点启动容器。期间可用副本数可能短暂低于目标。

**常见追问**：Pod 一直 Pending 或 CrashLoopBackOff，你的排查思路是什么？

---

## 17. 如果把Deployment里的 replicas 字段设置成0会有什么效果？有什么意义呢？

> 原题 ID：`q0905`

**高频程度**：★★★★★

**考察点**：面试官考察你对 Kubernetes 核心抽象（Pod/Deployment/Service/PV-PVC）、调度与自愈机制、以及生产级运维（探针、滚动更新、资源限制、网络与服务发现）的掌握；能否把‘声明式 API + 控制器调谐’的思想讲清楚是关键。

**回答框架**：

解释缩至零时 Pod、Deployment 与 Service 的状态，说明 HPA 暂停条件及恢复步骤。

**参考回答**：

将 Deployment 的 `spec.replicas` 设为 0，控制器会把所管 ReplicaSet 缩至 0，已有 Pod 进入终止流程。Deployment 对象和 Pod 模板仍在，恢复时可重新调高期望副本数。

- 这适用于计划停服和节约资源。若 Service 没有其他可用后端，请求将无法正常处理，需事先安排流量切换和请求排空。
- 若目标期望副本已为 0 且 HPA 的 `minReplicas` 大于 0，HPA 会进入隐式维护状态并暂停调节。手动把目标副本数恢复到非零后，它可以继续工作。支持缩至零的特殊配置应另行核对。
- GitOps 或其他控制器仍可能按自身声明改回副本数，需要确认管理副本数的来源。

**常见追问**：Deployment 滚动更新中途出问题，如何快速回滚并保证流量无损？

---

## 18. 你觉得Deployment能够应用在哪些场景里？有没有什么缺点或者不足呢？

> 原题 ID：`q0906`

**高频程度**：★★★★★

**考察点**：面试官考察你对 Kubernetes 核心抽象（Pod/Deployment/Service/PV-PVC）、调度与自愈机制、以及生产级运维（探针、滚动更新、资源限制、网络与服务发现）的掌握；能否把‘声明式 API + 控制器调谐’的思想讲清楚是关键。

**回答框架**：

① 滚动更新：当你需要在不停机的情况下更新应用程序的新版本时，可以使用Deployment来执行滚动更新。这允许逐步替换旧版本的Pod与新版本，从而确保服务的持续可用性。
2. 回滚：如果新的部署出现了问题，Deployment支持快速回滚到之前的稳定版本，这对于保持系统稳定性和减少故障时间非常有用。
3. 扩展和缩减：通过调整replicas字段，你可以轻松地水平扩展或缩减应用程序实例的数量，以适应流量的变化。这对于应对高并发访问或者节省资源都非常有效。
4. 管理状态一致的应用程序：对于那些不需要持久化存储的应用
5. 蓝绿部署和金丝雀发布：虽然Kubernetes本身并不直接支持这些高级部署策略，但是可以通过结合使用Deployment与其他工具和服务网格技术实现蓝绿部署或金丝雀发布等复杂部署模式。
6. 不适合有状态应用：Deployment主要用于管理无状态应用。如果你的应用程序需要持久化存储或其他形式的状态管理，StatefulSet可能是更合适的选择。
7. 滚动更新期间的服务中断：虽然滚动更新旨在最小化停机时间，但在某些情况下

**参考回答**：

Deployment的应用场景

Kubernetes的Deployment控制器为管理和部署应用提供了强大的功能，它适用于多种不同的场景：

1. **滚动更新**：当你需要在不停机的情况下更新应用程序的新版本时，可以使用Deployment来执行滚动更新。这允许逐步替换旧版本的Pod与新版本，从而确保服务的持续可用性。
2. **回滚**：如果新的部署出现了问题，Deployment支持快速回滚到之前的稳定版本，这对于保持系统稳定性和减少故障时间非常有用。
3. **扩展和缩减**：通过调整`replicas`字段，你可以轻松地水平扩展或缩减应用程序实例的数量，以适应流量的变化。这对于应对高并发访问或者节省资源都非常有效。
4. **管理无状态且副本可互换的应用程序**：对于那些不需要持久化存储的应用（即无状态应用），Deployment提供了一种简单而可靠的方式来维护所需数量的副本，并确保它们按照预期运行。
5. **蓝绿部署和金丝雀发布**：虽然Kubernetes本身并不直接支持这些高级部署策略，但是可以通过结合使用Deployment与其他工具和服务网格技术实现蓝绿部署或金丝雀发布等复杂部署模式。

**缺点或不足**

尽管Deployment是非常强大和灵活的，但它也存在一些限制和挑战：

1. **不适合有状态应用**：Deployment主要用于管理无状态应用。如果你的应用程序需要持久化存储或其他形式的状态管理，StatefulSet可能是更合适的选择。
2. **滚动更新期间的服务中断**：虽然滚动更新旨在最小化停机时间，但在某些情况下（例如，当新版本存在问题时），可能会导致短暂的服务不可用或性能下降。
3. **资源开销**：频繁地进行滚动更新、扩缩容等操作可能会增加集群的资源消耗，包括CPU、内存以及网络带宽等。
4. **复杂性的增加**：随着应用规模的增长和部署策略变得越来越复杂，管理和监控多个Deployment及其关联对象（如Service、ConfigMap等）也会变得更加困难。

总的来说，Deployment是一个非常适合于部署、管理和更新**无状态应用**的强大工具，但针对特定需求和场景时，可能还需要考虑其他类型的控制器（如DaemonSet、StatefulSet）或是额外的配置和策略来弥补其局限性。

Deployment 不为每个副本提供稳定序号和主机名，也没有按副本生成独立 PVC 的 volumeClaimTemplates。需要稳定网络身份、独立存储和有序变更时，可评估 StatefulSet。

**常见追问**：Deployment 滚动更新中途出问题，如何快速回滚并保证流量无损？

---

## 19. 什么是污点（taint）和容忍度（toleration）？

> 原题 ID：`q0907`

**高频程度**：★★★★★

**考察点**：说明污点的排斥效果、容忍匹配和主动选点条件。

**回答框架**：

说明污点的排斥效果、容忍匹配和主动选点条件。

**参考回答**：

污点设在节点上，容忍设在 Pod 上。调度时先忽略已被容忍的污点，再看剩余污点。NoSchedule 阻止不容忍的新 Pod 正常调度到该节点。PreferNoSchedule 是软偏好。NoExecute 还会使不容忍的现有 Pod 被驱逐，匹配的容忍可用 tolerationSeconds 指定暂留时间。

Equal 要求相应键和值匹配，Exists 不比较值，effect 也要按规则匹配。控制平面节点常见 node-role.kubernetes.io/control-plane:NoSchedule，老集群可能使用 master 键，按实际配置判断。

容忍只解除对应排斥条件，仍受资源、亲和性和其他约束影响。若要让某类工作负载只跑在专用节点，还需使用标签和节点选择器或必需的节点亲和性。

**常见追问**：怎样同时让专用节点拒绝普通业务、又让专用业务只运行在这些节点上？

---

## 20. 怎样用污点、容忍度与节点亲和性管理专用节点池？

> 原题 ID：`q0908`

**高频程度**：★★★★★

**考察点**：面试官考察你对 Kubernetes 核心抽象（Pod/Deployment/Service/PV-PVC）、调度与自愈机制、以及生产级运维（探针、滚动更新、资源限制、网络与服务发现）的掌握；能否把‘声明式 API + 控制器调谐’的思想讲清楚是关键。

**回答框架**：

用污点限制准入，用标签和必需亲和性限制去向，区分三种效果并检查驱逐风险。

**参考回答**：

污点在节点上排斥没有匹配容忍度的 Pod。容忍只解除该项限制，不能保证 Pod 一定调度到该节点。

1. 为 GPU 池加 `dedicated=gpu:NoSchedule`，同时设置对应节点标签。GPU 工作负载添加匹配容忍度，再用 nodeSelector 或必需的节点亲和性限定目标池，并声明实际 GPU 资源请求。
2. `NoSchedule` 主要阻止新调度，`PreferNoSchedule` 是软限制。`NoExecute` 还会驱逐已运行但不容忍的 Pod，匹配的 tolerationSeconds 可限定继续停留的时间。
3. 上线前检查系统守护进程、可替代容量和 Pod 的其他约束。节点维护时结合排空流程和可用性预算，不把污点当成完整的高可用方案。

**常见追问**：生产环境如何做资源 request/limit 和 HPA，避免雪崩或资源浪费？

---

## 21. 怎么让DaemonSet在Master节点（或者任意其他节点）上运行？

> 原题 ID：`q0909`

**高频程度**：★★★★★

**考察点**：用 DaemonSet 模板的容忍和节点选择条件控制运行范围。

**回答框架**：

用 DaemonSet 模板的容忍和节点选择条件控制运行范围。

**参考回答**：

先核对节点的实际标签与 taints。要让 DaemonSet 也能运行在带控制平面污点的节点上，可在 spec.template.spec 下配置匹配的容忍。若只想运行在控制平面，还要加节点选择条件。

```yaml
spec:
  template:
    spec:
      tolerations:
        - key: node-role.kubernetes.io/control-plane
          operator: Exists
          effect: NoSchedule
      nodeSelector:
        node-role.kubernetes.io/control-plane: ""
```

这是模板片段，假设目标节点具有值为空字符串的同名标签。若只要求额外允许控制平面节点，移除此处的 nodeSelector。旧集群可能使用 master 键，其他节点则按它们实际的污点和标签配置。还需确认是否有其他未容忍污点、资源短缺或亲和性限制。用 DaemonSet 期望实例数和 Pod 调度事件核验。

**常见追问**：只写 tolerations 和同时写 nodeSelector，实际部署范围有什么不同？

---

## 22. 什么是静态Pod？一般有什么用？

> 原题 ID：`q0910`

**高频程度**：★★★★★

**考察点**：区分 kubelet 管理的静态 Pod 与 API 中的镜像 Pod。

**回答框架**：

区分 kubelet 管理的静态 Pod 与 API 中的镜像 Pod。

**参考回答**：

静态 Pod 由特定节点的 kubelet 根据本地清单等配置直接管理，通常从 staticPodPath 指定目录读取。不需要调度器为它选节点，容器故障时由本节点 kubelet 处理，节点故障后不会自动迁移到别处。

kubelet 在能够访问 API 且权限允许时会尝试创建 mirror Pod，因此在 kubectl 中可能看见它。只删除这个 API 对象不会移除底层静态 Pod，kubelet 可能重新创建镜像记录。真正变更要更新节点上的清单。

常见用途是 kubeadm 部署的控制平面组件。静态 Pod 不能像普通 Pod 一样引用 ServiceAccount、ConfigMap 或 Secret 等 API 对象。需要跨节点副本、滚动更新与调度治理的业务通常用工作负载控制器。

**常见追问**：为什么删除 mirror Pod 后它可能重新出现？

---

## 23. 你觉得DaemonSet和Deployment在用法上还有哪些不同？它们分别适用于哪些场景？

> 原题 ID：`q0911`

**高频程度**：★★★★★

**考察点**：按副本目标、节点变化、更新方式和场景比较两种控制器。

**回答框架**：

按副本目标、节点变化、更新方式和场景比较两种控制器。

**参考回答**：

Deployment 通过 ReplicaSet 维持指定数量的副本，调度器可把多个副本放在同一节点。可通过亲和性或拓扑分布约束控制分布，常用于无状态接口和可水平扩缩的服务。支持 RollingUpdate 和 Recreate 更新策略。

DaemonSet 的目标是在每个符合条件的节点上运行一个副本，节点增减或标签改变时控制器相应调整。适合日志采集、节点监控和网络插件。支持 RollingUpdate 和 OnDelete，后者需要旧 Pod 被删除后才按新模板补建。更新过程的临时副本数还取决于滚动参数。

两者都使用 Pod 模板，也都受到调度约束。判断依据是需要一组可替换的服务副本，还是需要节点级覆盖。

**常见追问**：新加入一个满足条件的节点后，两种控制器的目标副本数分别怎样变化？

---

## 24. ConfigMap和Secret的区别？

> 原题 ID：`q0912`

**高频程度**：★★★★★

**考察点**：配置与凭据的编码、分发、权限和更新时机。

**回答框架**：

按内容、字段、容量、权限及更新方式比较两类配置对象。

**参考回答**：

ConfigMap 存非敏感配置，data 存 UTF-8 字符串，binaryData 存二进制数据。Secret 存密码、令牌、证书等，type 可区分 Opaque、TLS 等类型。Secret 的 data 在清单中用 Base64 表示，可用只写的 stringData 提交明文，由 API 服务端合并转换。Base64 只是编码。

两类对象的数据都受 1 MiB 量级的单对象限制，不适合大文件。频繁更新大对象会增加 API 服务、存储和监听客户端的负担。大数据可改用卷或对象存储，敏感材料可由专用凭据管理系统提供。

敏感配置要限制 RBAC 读取和创建可挂载该 Secret 的 Pod 的权限，启用静态加密，避免把明文写入日志和仓库。

两者都可作为环境变量或文件挂载。环境变量在容器启动时确定，更新通常需要重建容器。普通投射卷中的文件可能在同步延迟后更新，应用需重新读取。subPath 挂载不会自动获得新内容，immutable 对象也不能原地变更其数据。

**常见追问**：更新 Secret 后，为什么某些 Pod 仍在使用旧凭据？

---

## 25. PV 和 PVC 如何申请、绑定、挂载与回收？

> 原题 ID：`q0914`

**高频程度**：★★★★★

**考察点**：沿申请、绑定、挂载和回收解释 PV、PVC 与 StorageClass。

**回答框架**：

沿申请、绑定、挂载和回收解释 PV、PVC 与 StorageClass。

**参考回答**：

PersistentVolume 是集群级存储资源，描述后端卷、容量、访问模式、卷模式和回收策略等。PersistentVolumeClaim 是命名空间内的存储申请，指定容量、访问模式和存储类等要求。Pod 通过同命名空间的 claim 名称引用卷。

静态供应时管理员预建 PV，控制器寻找匹配项并与 PVC 一对一绑定。动态供应时由 StorageClass 指定供应器和参数，后端按申请创建卷。WaitForFirstConsumer 模式可把绑定或供应推迟到有使用者并能考虑节点拓扑时。

挂载后，Pod 生命周期和存储生命周期可分离。ReadWriteOnce 通常限制为单节点可写挂载，同一节点仍可能有多个 Pod 使用。删除 PVC 后，PV 和底层数据的处理取决于保护机制、回收策略与驱动，例如 Retain 或 Delete。

**常见追问**：PVC 长期 Pending 时，怎样区分缺少匹配卷和等待首个消费者？

---

## 26. Kubernetes HostPath 在路径不存在时如何受 type 配置影响？

> 原题 ID：`q0915`

**高频程度**：★★★★★

**考察点**：节点本地卷的路径类型、创建规则及权限风险。

**回答框架**：

从节点路径语义和类型检查出发，说明创建规则、挂载失败与生产风险。

**参考回答**：

hostPath 把当前节点上的文件系统路径暴露给容器。同一路径在另一节点上可能指向完全不同的内容。type 决定 kubelet 在挂载前如何检查宿主机路径。

- 留空或空字符串，挂载前不做类型检查，实际能否挂载取决于后续运行时操作。
- DirectoryOrCreate 要求目录，不存在时创建，初始权限 0755，属主和属组与 kubelet 相同。Directory 要求目录已经存在。
- FileOrCreate 要求普通文件，不存在时创建空文件，初始权限 0644，属主和属组与 kubelet 相同。它不创建父目录。File 要求普通文件已存在。
- Socket、CharDevice、BlockDevice 分别要求现有 UNIX 套接字、字符设备和块设备。

下例是 Pod 的 spec 片段，只读挂载节点上已经存在的日志目录。

```yaml
spec:
  containers:
    - name: reader
      image: busybox:1.36
      command: ["sh", "-c", "ls /logs"]
      volumeMounts:
        - name: logs
          mountPath: /logs
          readOnly: true
  volumes:
    - name: logs
      hostPath:
        path: /var/log
        type: Directory
```

类型不符或必需路径缺失时，Pod 常处于 Pending，容器可能显示 ContainerCreating，可在事件中查找 FailedMount。创建文件不代表容器用户自动有权限写入。生产中限制允许的路径和读写权限，避免暴露运行时套接字或敏感系统目录。需要可迁移的持久数据时优先考虑合适的持久卷。

**常见追问**：FileOrCreate 指向不存在的父目录时应如何排查？

---

## 27. 什么是K8s？说说你的理解？

> 原题 ID：`q0917`

**高频程度**：★★★★★

**考察点**：面试官考察你对 Kubernetes 核心抽象（Pod/Deployment/Service/PV-PVC）、调度与自愈机制、以及生产级运维（探针、滚动更新、资源限制、网络与服务发现）的掌握；能否把‘声明式 API + 控制器调谐’的思想讲清楚是关键。

**回答框架**：

1) 解释声明式期望状态。2) 用 Deployment、Pod 和 Service 走一遍部署流程。3) 说明自愈能力边界。

**参考回答**：

Kubernetes 是容器编排平台。用户通过 API 声明期望状态，控制器持续比较实际状态并执行调整。

例如 Deployment 声明应用需要三个副本，相关控制器通过 ReplicaSet 维护 Pod 数量，调度器选择合适节点，节点上的 kubelet 协调容器运行时启动容器。Service 提供稳定访问入口，通常只把新流量发给就绪的后端。

Pod 故障后控制器可补建副本，也能按策略滚动更新。应用仍需自行处理请求幂等、持久数据恢复和依赖故障，副本数量恢复不等于业务数据已经恢复。

**常见追问**：Pod 一直 Pending 或 CrashLoopBackOff，你的排查思路是什么？

---

## 28. Pod 如何使用 ServiceAccount 凭据访问 Kubernetes API Server？端口和 Service 如何配置？

> 原题 ID：`q0918`

**高频程度**：★★★★★

**考察点**：集群内 API 发现、服务账号令牌、TLS 和 RBAC。

**回答框架**：

说明 Pod 如何定位 API、校验证书、携带身份并通过授权。

**参考回答**：

Pod 内通常用官方客户端的集群内配置。例如 Go 的 rest.InClusterConfig() 可从 KUBERNETES_SERVICE_HOST 和 KUBERNETES_SERVICE_PORT 发现 API 服务，并加载挂载的服务账号材料。通常经集群内 HTTPS 服务端口 443 访问，实际端口按集群注入的配置读取。API Server 自身监听的安全端口常为 6443，两者不必相同。调用方不需要为了出站请求再创建业务 Service。集群通常也提供 default 命名空间的 kubernetes Service，可通过 kubernetes.default.svc 解析，使用时仍须确认 TLS 证书覆盖所用名称。

默认允许自动挂载时，现代 Kubernetes 通常把短期 ServiceAccount 令牌、CA 和命名空间投射到 /var/run/secrets/kubernetes.io/serviceaccount/ 下的 token、ca.crt、namespace。用 CA 验证服务端身份，用 Bearer 令牌认证客户端。令牌会轮转，客户端应能重新读取。若禁用自动挂载，需显式配置所需身份与信任材料。

认证通过后，请求仍须获得授权。采用 RBAC 时给专用 ServiceAccount 绑定所需命名空间、资源和动词的最小权限。排查时区分网络连通性、TLS 校验、401 身份失败和 403 权限不足。不要在日志中打印令牌。

**常见追问**：Pod 内访问 API 遇到 401 与 403，分别先核对什么？

---

## 29. K8s中命名空间的作用是什么？

> 原题 ID：`q0919`

**高频程度**：★★★★★

**考察点**：面试官考察你对 Kubernetes 核心抽象（Pod/Deployment/Service/PV-PVC）、调度与自愈机制、以及生产级运维（探针、滚动更新、资源限制、网络与服务发现）的掌握；能否把‘声明式 API + 控制器调谐’的思想讲清楚是关键。

**回答框架**：

① 资源隔离：命名空间为集群中的资源提供了一种逻辑隔离的方式。不同命名空间中的资源名称可以相同而不冲突，这对于多租户的资源隔离特别有用，因为它允许不同的项目、团队或环境在同一集群中共存。
2. 资源分配与限制：通过命名空间，管理员可以更容易地对资源使用进行管理，比如设置每个命名空间的资源配额
3. 权限管理：结合K8s的角色访问控制
4. 简化管理和搜索：对于拥有大量资源的大规模集群来说，命名空间可以帮助简化资源的查找和管理。例如，可以通过指定命名空间来快速过滤和定位感兴趣的资源。

**参考回答**：

在Kubernetes（常简写为K8s）中，命名空间（Namespace）是一种用于**组织和划分集群资源**的方法。它主要提供了以下几个作用：

1. **资源隔离**：命名空间为集群中的资源提供了一种逻辑隔离的方式。不同命名空间中的资源名称可以相同而不冲突，这对于多租户的资源隔离特别有用，因为它允许不同的项目、团队或环境在同一集群中共存。
2. **资源分配与限制**：通过命名空间，管理员可以更容易地对资源使用进行管理，比如设置每个命名空间的资源配额（Resource Quotas）和限制范围（Limit Ranges），确保一个命名空间下的资源使用不会影响到其他命名空间。
3. **权限管理**：结合K8s的角色访问控制（RBAC），命名空间可以用来限制用户或者服务账户只能访问特定命名空间内的资源，增强了安全性。
4. **简化管理和搜索**：对于拥有大量资源的大规模集群来说，命名空间可以帮助简化资源的查找和管理。例如，可以通过指定命名空间来快速过滤和定位感兴趣的资源。

总之，命名空间是Kubernetes中一种重要的组织工具，有助于资源管理、安全性和操作效率的提升。在Go语言后端开发岗位面试中提到这一点，显示了你对Kubernetes基础概念的理解以及如何在实际开发中利用这些特性来优化应用部署和管理。

Pod、Service、Deployment 等资源按命名空间区分。Node、PersistentVolume、Namespace 和 ClusterRole 属于集群范围。命名空间本身默认不隔离网络，需使用受网络插件支持的 NetworkPolicy 明确允许的流量，并结合 RBAC 和配额控制权限与资源。

**常见追问**：生产环境如何做资源 request/limit 和 HPA，避免雪崩或资源浪费？

---

## 30. k8s提供了大量的REST接口，其中有一个是Kubernetes Proxy API接口，简述一下这个Proxy接口的作用，以及怎么使用？

> 原题 ID：`q0920`

**高频程度**：★★★★★

**考察点**：说明 API Server 资源代理的路径、访问控制、使用场景和数据面区别。

**回答框架**：

说明 API Server 资源代理的路径、访问控制、使用场景和数据面区别。

**参考回答**：

Kubernetes Proxy API 通过 kube-apiserver 的 proxy 子资源，把经过认证和授权的请求转发到指定 Service、Pod 或 Node 的服务端点。适合受控诊断和管理工具。常见路径形态如下，名称与端口的写法依资源和协议而定。

```text
/api/v1/namespaces/{ns}/services/{name}/proxy/{path}
/api/v1/namespaces/{ns}/pods/{name}/proxy/{path}
/api/v1/nodes/{name}/proxy/{path}
```

Service、Pod 是命名空间资源，Node 是集群资源。授权要单独考虑对应的 proxy 子资源和请求动词，尤其不应给普通账号宽泛的节点代理权限。访问失败时分别核对身份、授权、目标服务、后端就绪与 API Server 到目标的连通性。

kubectl proxy 是在本地代理 API 请求的客户端工具，kube-proxy 负责常规 Service 转发规则。生产业务流量通常经 Service、Ingress 或 Gateway 等路径，不宜让控制平面持续转发业务负载。

**常见追问**：kubectl proxy、API 的 proxy 子资源和 kube-proxy 各处在哪一层？

---

## 31. K8s中创建一个控制器，比如Deployment，后台的具体流程是怎样的？

> 原题 ID：`q0921`

**高频程度**：★★★★★

**考察点**：面试官考察你对 Kubernetes 核心抽象（Pod/Deployment/Service/PV-PVC）、调度与自愈机制、以及生产级运维（探针、滚动更新、资源限制、网络与服务发现）的掌握；能否把‘声明式 API + 控制器调谐’的思想讲清楚是关键。

**回答框架**：

① 职责分离：ReplicaSetController 只关注副本数量，kube-scheduler 专注调度，kubelet 专注运行。各组件职责单一，通过 API Server 解耦。
2. 事件驱动：Pod 的创建、调度、运行是异步流程，通过状态变更触发后续操作（Watch 机制）。

**参考回答**：

在 Kubernetes 中创建一个 `Deployment` 时，其核心流程如下（简要回答，适合面试场景）：

**1. 用户提交 Deployment 配置**：用户通过 `kubectl apply -f deployment.yaml` 提交 YAML 文件，定义 `Deployment` 的期望状态（如副本数、镜像版本、标签等）。

**2. API Server 接收请求并写入 Etcd**：请求发送到 `apiserver`（K8s 的中央管理端点）。API Server 完成认证、授权与准入处理，对对象做相应的默认值填充和校验。配置的期望状态（Desired State）被持久化存储到 etcd（分布式键值数据库）。

**3. Deployment Controller 监听变化**：**Deployment Controller**（控制平面组件）通过 Watch 机制检测到新的 `Deployment` 对象。根据配置创建对应的 `ReplicaSet`（记录版本和副本数）。

**4. ReplicaSet Controller 创建 Pod**：`ReplicaSetController`确保实际运行的 Pod 数量与期望一致。当 `ReplicaSetController` 检测到当前运行的 Pod 数 **不足** 时，会直接 **创建新的 Pod 资源**（此时 Pod 处于 `Pending` 状态）。

**随后**，这些新创建的、未调度的 Pod 才会被 `kube-scheduler` 发现并分配节点（即调度）。

**5. kube-scheduler 调度 Pod**：**Scheduler** 根据资源、亲和性等规则选择合适节点，将 Pod 绑定到节点（更新 Pod 的 `nodeName` 字段）。

**6. kubelet 运行 Pod**：目标节点的 **kubelet** 监听到新 Pod 任务，通过 CRI 请求 containerd 或 CRI-O 等运行时拉取镜像并启动容器。

**7. 状态反馈**：Pod 状态由 `kubelet`上报给 `APIServer`，最终更新至 `Deployment` 和 `ReplicaSet` 的状态字段。

**为什么这样设计？**（面试加分点）

- **职责分离**：`ReplicaSetController` 只关注副本数量，`kube-scheduler` 专注调度，`kubelet` 专注运行。各组件职责单一，通过 API Server 解耦。
- **事件驱动**：Pod 的创建、调度、运行是异步流程，通过状态变更触发后续操作（Watch 机制）。

在已移除内置 dockershim 的 Kubernetes 版本中，若使用 Docker Engine，需要额外的 CRI 适配器，例如 cri-dockerd。

**常见追问**：Deployment 滚动更新中途出问题，如何快速回滚并保证流量无损？

---

## 32. pod的镜像拉取策略有哪几种？

> 原题 ID：`q0923`

**高频程度**：★★★★★

**考察点**：镜像拉取策略、默认时机与内容可复现性。

**回答框架**：

先区分拉取行为，再判断默认值和修改镜像时的注意点。

**参考回答**：

Always 在每次启动容器时请求解析镜像引用，解析到的内容若本地已有可复用缓存层，并不要求每次都重新下载。IfNotPresent 在本地存在镜像时使用本地副本，缺少时拉取。Never 只使用本地镜像，缺少则启动失败。

省略 imagePullPolicy 时，在常规默认规则下，指定 digest 或非 latest 的明确标签通常取 IfNotPresent。使用 latest 标签或既无标签也无 digest 时通常取 Always。准入策略可以影响结果。

默认值在对象最初创建时确定。后续只把镜像标签改成 latest，已有策略不一定变化。生产中宜用不可变版本或 digest 锁定内容，显式设置符合部署要求的策略，检查私有仓库访问权限和节点缓存。

**常见追问**：把已有 Deployment 的镜像标签改为 latest，已有拉取策略会改变吗？

---

## 33. 就绪探针的属性参数有哪些？

> 原题 ID：`q0926`

**高频程度**：★★★★★

**考察点**：Kubernetes 就绪探针参数、探测阈值及 Service 流量变化。

**回答框架**：

1) 选择探测方式。2) 配置初始延迟、周期和超时。3) 区分成功与失败阈值。4) 说明就绪失败的流量影响。

**参考回答**：

readinessProbe 由 kubelet 执行，可选择 httpGet、tcpSocket、exec 或 gRPC 等方式之一。它用于判断容器是否适合接收流量。

- initialDelaySeconds 是开始探测前的延迟，默认 0 秒。如果配置了 startupProbe，先等启动探针成功。
- periodSeconds 是探测周期，默认 10 秒，最小 1 秒。容器尚未就绪时，实际探测可能更频繁。
- timeoutSeconds 是单次探测超时，默认 1 秒，最小 1 秒。
- failureThreshold 是连续失败多少次后判定失败，默认 3，最小 1。
- successThreshold 是失败后恢复成功所需的连续成功次数，默认 1，最小 1。

就绪探针持续失败时，Pod 将不再就绪，普通 Service 通常停止向该端点分配新流量。单纯就绪失败不会触发容器重启。

**常见追问**：就绪失败与存活失败的后果有何不同？启动慢的容器为什么要单独设置 startupProbe？

---

## 34. 就绪探针与存活探针区别是什么？

> 原题 ID：`q0929`

**高频程度**：★★★★★

**考察点**：面试官考察你对 Kubernetes 核心抽象（Pod/Deployment/Service/PV-PVC）、调度与自愈机制、以及生产级运维（探针、滚动更新、资源限制、网络与服务发现）的掌握；能否把‘声明式 API + 控制器调谐’的思想讲清楚是关键。

**回答框架**：

比较失败动作和恢复方式，说明慢启动与外部依赖的处理。

**参考回答**：

readinessProbe 判断是否适合接收流量。连续失败达到阈值后，Pod 会变为未就绪，通常不再作为 Service 的就绪后端接收新流量。容器继续运行，探测成功可恢复。已有连接不一定马上断开。

livenessProbe 判断容器是否进入需要重启才能恢复的状态。达到失败阈值后 kubelet 终止该容器，再按适用的重启策略处理。避免把数据库等共享依赖故障直接设为存活失败，以免引发重启风暴。

启动较慢时配置 startupProbe，成功之前不执行存活与就绪探测。

**常见追问**：Deployment 滚动更新中途出问题，如何快速回滚并保证流量无损？

---

## 35. pod的初始化容器是干什么的？

> 原题 ID：`q0933`

**高频程度**：★★★★★

**考察点**：说明顺序初始化、失败重试与原生 sidecar 的差别。

**回答框架**：

说明顺序初始化、失败重试与原生 sidecar 的差别。

**参考回答**：

普通 init 容器按声明顺序逐个运行，前一个成功退出后才启动下一个。全部完成后，kubelet 才启动普通应用容器。常用于生成共享配置、准备目录或等待必要依赖，通过共享卷传递结果。

失败时 kubelet 通常退避重试，若 Pod 的 restartPolicy 为 Never，普通 init 容器失败会使 Pod 失败。restartPolicy 表示策略，不是重试次数上限。Job 的退避限制、截止时间和 Pod 重建属于不同层面的控制。初始化可能重复运行，应保证幂等并设置合理超时。

支持原生 sidecar 的版本中，initContainers 内可把单个容器的 restartPolicy 设置为 Always。此类可重启 init 容器满足启动条件后，后续容器就可以继续启动，不要求它先成功退出。

**常见追问**：等待外部依赖的 init 容器卡住时，怎样避免整个发布无限等待？

---

## 36. pod的资源请求、限制如何定义？

> 原题 ID：`q0934`

**高频程度**：★★★★★

**考察点**：说明容器级 requests、limits 的配置、调度和执行语义。

**回答框架**：

说明容器级 requests、limits 的配置、调度和执行语义。

**参考回答**：

最常见配置在 Pod 的 spec.containers[].resources。下面是单个容器的示例片段。

```yaml
spec:
  containers:
    - name: api
      image: example.invalid/api:v1
      resources:
        requests:
          cpu: "250m"
          memory: "256Mi"
        limits:
          cpu: "1"
          memory: "512Mi"
```

调度器主要按请求量和节点可分配资源判断能否放置，还需计算 init 容器和 Pod 开销等。250m CPU 等于四分之一个 CPU。请求量不会阻止容器在资源充足时使用更多。CPU 超过限制通常会被节流，内存超限可能触发 OOM 杀进程。只配 limit 时要注意准入默认值和 request 的推导。

支持并启用 PodLevelResources 的版本也可以为部分资源配置 Pod 级预算，不能把这种能力当成所有集群通用的容器配置语法。

**常见追问**：CPU 节流和内存 OOM 在监控及容器状态上分别如何体现？

---

## 37. 标签及标签选择器是什么，如何使用？

> 原题 ID：`q0935`

**高频程度**：★★★★★

**考察点**：区分标签、等值与集合选择器以及缺失键的匹配规则。

**回答框架**：

区分标签、等值与集合选择器以及缺失键的匹配规则。

**参考回答**：

标签是对象上的键值元数据，用于分组和选择。等值选择器可用 =、==、!=。集合选择器可用 in、notin，另有只判断键存在与否的写法。逗号连接的多个条件都要满足。

例如 environment in (prod,staging),tier=api 会匹配生产或预发的 API 对象。environment 表示键存在，!environment 表示键不存在，不是键存在但内容为空。!= 和 notin 还可能匹配没有该键的对象；若要求必须有键，应再加存在条件。

普通 Service 的 spec.selector 是等值映射，多个键为与关系。Deployment 的 spec.selector 可组合 matchLabels 和 matchExpressions，必须与模板标签匹配。apps/v1 Deployment 的选择器创建后不能直接修改。

**常见追问**：如何选择显式标记了环境且值不是 test 的所有 Pod？

---

## 38. Service 如何通过标签和 EndpointSlice 找到可用 Pod？

> 原题 ID：`q0936`

**高频程度**：★★★★★

**考察点**：Service 选择器与后端端点的维护。

**回答框架**：

区分后端发现、端口映射、就绪状态及节点数据平面。

**参考回答**：

有 selector 的 Service 按标签选择同一命名空间的 Pod，多个键值条件通常同时满足。控制平面的 EndpointSlice 控制器跟踪匹配的 Pod、地址、端口与就绪状态，维护关联的 EndpointSlice。Service 不创建 Pod，调度器也不负责挑选每次请求的目标。

例如 port 为 80，targetPort 为 8080，客户端访问 Service 的 80 端口，后端接收 Pod IP 的 8080 端口。targetPort 可以是对应的命名容器端口，省略时通常等于 port。

常规 ClusterIP 服务由 kube-proxy 或其他数据平面监听 Service 与 EndpointSlice，在节点上维护转发规则。请求通常只路由到符合就绪条件的端点，publishNotReadyAddresses、终止处理和流量策略可能影响选择。就绪变化不等于一定要把记录从切片删除。

无选择器 Service 可以配合手动或其他控制器维护的 EndpointSlice 指向外部后端。ExternalName 主要通过 DNS 别名解析。Headless Service 则通常直接通过 DNS 返回后端地址。

**常见追问**：没有选择器的 Service 如何提供后端地址？

---

## 39. 一个应用pod是如何发现service的，或者说，pod里面的容器是如何连接service的？

> 原题 ID：`q0938`

**高频程度**：★★★★★

**考察点**：比较 DNS、SRV、环境变量与实际 Service 转发路径。

**回答框架**：

比较 DNS、SRV、环境变量与实际 Service 转发路径。

**参考回答**：

集群内通常使用 DNS。同命名空间可用 Service 短名，跨命名空间可用 service.namespace 或完整域名 service.namespace.svc.<集群域>。普通 Service 的 A 或 AAAA 记录通常解析到 ClusterIP，客户端连接 Service 端口，由数据平面转发到后端目标端口。Headless Service 则可直接解析出后端地址，由客户端处理多个结果。

命名端口还可以查询 SRV，格式为 _端口名._协议.service.namespace.svc.<集群域>，例如 _grpc._tcp.api.default.svc.cluster.local，前提是集群域确为 cluster.local。

启用服务环境变量注入时，kubelet 也会为适用的已有 Service 设置如 API_SERVICE_HOST 和 API_SERVICE_PORT 的环境变量。此方式受创建顺序和配置影响，容器运行期间不会持续刷新。排查要区分 DNS、端口映射、就绪端点和网络策略。

**常见追问**：为什么能解析到 ClusterIP 仍可能连接不上后端？

---

## 40. Kubernetes Service 如何通过 EndpointSlice 与数据平面把流量转发给后端 Pod？

> 原题 ID：`q0940`

**高频程度**：★★★★★

**考察点**：区分 Service 声明、EndpointSlice 维护和实际数据平面转发。

**回答框架**：

1) Service 定义入口与选择器
2) 控制器维护 EndpointSlice
3) 数据平面消费端点并转发
4) 说明无 selector 和 headless 的例外

**参考回答**：

以带 selector 的普通 ClusterIP Service 为例，过程可以分成三层。

1. **Service 定义入口**：声明稳定的虚拟 IP、服务端口、targetPort 和 Pod 选择器。Pod 重建后地址可以变化，客户端仍访问 Service 入口。
2. **控制平面维护 EndpointSlice**：EndpointSlice 控制器根据匹配的 Pod 及其状态，维护后端地址、端口和 ready 等条件；多个切片通过标签关联同一个 Service。它保存端点信息，不负责逐个转发请求。
3. **数据平面执行转发**：kube-proxy 监听 Service 与 EndpointSlice，并按其工作模式配置节点上的转发规则；也可以由替代的数据平面实现此职责。流量经节点网络规则选择合适后端，而不是让 API Server 代理每次请求。

**两个边界**

- 没有 selector 的 Service 不会自动获得按 Pod 选择器生成的端点，需要另外维护相应 EndpointSlice。
- Headless Service 不提供普通 ClusterIP 虚拟入口，通常由 DNS 返回后端地址，不能照搬上述虚拟 IP 转发路径。

旧 Endpoints 资源与 EndpointSlice 不是同一个 API；解释当前题目应围绕 EndpointSlice，旧实现只作为历史背景。

**常见追问**：Pod 变为 NotReady 后，哪个组件更新端点，哪个组件改变转发行为？

**核验资料**：[Kubernetes EndpointSlices](https://kubernetes.io/docs/concepts/services-networking/endpoint-slices/)；[Kubernetes Service](https://kubernetes.io/docs/concepts/services-networking/service/)

---

## 41. RS和RC的区别？

> 原题 ID：`q0941`

**高频程度**：★★★★★

**考察点**：面试官考察你对 Kubernetes 核心抽象（Pod/Deployment/Service/PV-PVC）、调度与自愈机制、以及生产级运维（探针、滚动更新、资源限制、网络与服务发现）的掌握；能否把‘声明式 API + 控制器调谐’的思想讲清楚是关键。

**回答框架**：

比较 API 版本、选择器能力和 Deployment 的版本编排职责。

**参考回答**：

ReplicationController 是早期的副本控制器，使用核心 API 组的 v1。ReplicaSet 使用 apps/v1。两者都通过选择器匹配 Pod，协调副本数量。

RC 主要用等值标签选择。RS 还支持 matchExpressions 表示集合条件。一般由 Deployment 创建和管理多个版本的 RS，在不同版本间逐步调整副本数，完成滚动更新和回滚。单独使用 RS 不会自动提供这套发布流程。

**常见追问**：Deployment 滚动更新中途出问题，如何快速回滚并保证流量无损？

---

## 42. deployment怎么扩容或缩容？

> 原题 ID：`q0942`

**高频程度**：★★★★★

**考察点**：面试官考察你对 Kubernetes 核心抽象（Pod/Deployment/Service/PV-PVC）、调度与自愈机制、以及生产级运维（探针、滚动更新、资源限制、网络与服务发现）的掌握；能否把‘声明式 API + 控制器调谐’的思想讲清楚是关键。

**回答框架**：

① 直接修改yaml文件的replicas字段数值，然后 kubectl apply -f xxx.yaml 来实现更新；
2. 使用 kubectl edit deployment xxx 修改replicas来实现在线更新；
3. 使用 kubectl scale --replicas=5 deployment/deployment-nginx 命令来扩客缩容。

**参考回答**：

答：直接修改pod副本数即可，可以通过下面的方式来修改pod副本数：

1. 直接修改yaml文件的`replicas`字段数值，然后 `kubectl apply -f xxx.yaml` 来实现更新；
2. 使用 `kubectl ``edit`` deployment xxx` 修改replicas来实现在线更新；
3. 使用 `kubectl ``scale`` --replicas=5 deployment/deployment-nginx` 命令来扩客缩容。

例如 `kubectl patch deployment web --type=merge -p '{"spec":{"replicas":3}}'` 可局部调整副本数。HPA 按指标自动调整，GitOps 会按声明状态对账。手动修改前先确认谁管理副本数，避免持续互相覆盖。

**常见追问**：生产环境如何做资源 request/limit 和 HPA，避免雪崩或资源浪费？

---

## 43. deployment的更新升级策略有哪些？

> 原题 ID：`q0943`

**高频程度**：★★★★★

**考察点**：面试官考察你对 Kubernetes 核心抽象（Pod/Deployment/Service/PV-PVC）、调度与自愈机制、以及生产级运维（探针、滚动更新、资源限制、网络与服务发现）的掌握；能否把‘声明式 API + 控制器调谐’的思想讲清楚是关键。

**回答框架**：

比较 RollingUpdate 与 Recreate 的替换顺序、可用性和兼容代价。

**参考回答**：

Deployment 默认策略是 `spec.strategy.type: RollingUpdate`。控制器通过新旧 ReplicaSet 的副本变化逐步替换，具体并发幅度由 `spec.strategy.rollingUpdate` 下的 maxUnavailable 与 maxSurge 控制。新旧版本会短暂共存，接口和数据要兼容。

设置 `type: Recreate` 时，版本更新先停掉旧 Pod，再创建新版本，可能出现服务中断。这里只描述更新过程，手动删除单个 Pod 后控制器仍可能立即补副本。

**常见追问**：Deployment 滚动更新中途出问题，如何快速回滚并保证流量无损？

---

## 44. deployment的滚动更新策略有两个特别重要的参数，解释一下它们是什么意思？

> 原题 ID：`q0944`

**高频程度**：★★★★★

**考察点**：面试官考察你对 Kubernetes 核心抽象（Pod/Deployment/Service/PV-PVC）、调度与自愈机制、以及生产级运维（探针、滚动更新、资源限制、网络与服务发现）的掌握；能否把‘声明式 API + 控制器调谐’的思想讲清楚是关键。

**回答框架**：

① maxUnavailable：最大不可用数，maxUnavailable 用于指定deployment在更新的过程中不可用状态的pod的最大数量，maxUnavailable 的值可以是一个整数值，也可以是pod期望副本的百分比，如25%，
2. maxSurge：最大激增数，maxSurge 指定deployment在更新的过程中pod的总数量最大能超过pod副本数多少个，maxSurge 的值可以是一个整数值，也可以是pod期望副本的百分比，如25%，计算时向上取整。

**参考回答**：

答：deployment的滚动更新策略，`rollingUpdate` 策略，主要有两个参数，`maxUnavailable`、`maxSurge`。

- **maxUnavailable**：最大不可用数，`maxUnavailable` 用于指定deployment在更新的过程中不可用状态的pod的最大数量，`maxUnavailable` 的值可以是一个整数值，也可以是pod期望副本的百分比，如25%，计算时向下取整。
- **maxSurge**：最大激增数，`maxSurge` 指定`deployment`在更新的过程中pod的总数量最大能超过pod副本数多少个，`maxSurge` 的值可以是一个整数值，也可以是pod期望副本的百分比，如25%，计算时向上取整。

默认两者均为 25%，不能同时设置为 0。按（最大不可用数，最大额外数）计算，期望副本为 3、4、5 时依次为 (0,1)、(1,1)、(1,2)。处于终止宽限期的 Pod 可能继续消耗资源，实际峰值可暂时高于 replicas + maxSurge。

**常见追问**：Pod 一直 Pending 或 CrashLoopBackOff，你的排查思路是什么？

---

## 45. deployment更新的命令有哪些？

> 原题 ID：`q0945`

**高频程度**：★★★★★

**考察点**：面试官考察你对 Kubernetes 核心抽象（Pod/Deployment/Service/PV-PVC）、调度与自愈机制、以及生产级运维（探针、滚动更新、资源限制、网络与服务发现）的掌握；能否把‘声明式 API + 控制器调谐’的思想讲清楚是关键。

**回答框架**：

① 直接修改yaml文件的镜像版本，然后 kubectl apply -f xxx.yaml 来实现更新；
2. 使用 kubectl edit deployment xxx 实现在线更新；
3. 使用 kubectl set image deployment/nginx busybox=busybox nginx=nginx:1.9.1 命令来更新。

**参考回答**：

答：可以通过三种方式来实现更新deployment。

1. 直接修改yaml文件的镜像版本，然后 `kubectl `**`apply`**` -f xxx.yaml` 来实现更新；
2. 使用 `kubectl ``edit`` deployment xxx` 实现在线更新；
3. 使用 `kubectl set image deployment/nginx busybox=busybox nginx=nginx:1.9.1` 命令来更新。

`kubectl rollout restart deployment/web` 可通过改变模板注解触发滚动重启。`kubectl patch` 可局部修改 Pod 模板，`kubectl rollout status deployment/web` 用于观察进度。仅改副本数不会触发新模板发布。使用 GitOps 时应同步声明来源。

**常见追问**：Deployment 滚动更新中途出问题，如何快速回滚并保证流量无损？

---

## 46. 怎样选择 Deployment 的目标历史版本、执行回滚并确认结果？

> 原题 ID：`q0947`

**高频程度**：★★★★★

**考察点**：通过修订历史、回滚命令、发布状态和业务指标验证恢复。

**回答框架**：

通过修订历史、回滚命令、发布状态和业务指标验证恢复。

**参考回答**：

先确认集群、命名空间、目标工作负载及需要回退的 Pod 模板版本。以下是示意命令，具体名称和 revision 按实际历史选择。

```bash
kubectl -n demo rollout history deployment/api
kubectl -n demo rollout history deployment/api --revision=3
kubectl -n demo rollout undo deployment/api --to-revision=3
kubectl -n demo rollout status deployment/api
```

省略 --to-revision 通常回退到上一可用修订。Deployment 要保留相应历史 ReplicaSet，暂停状态应先按发布流程处理。Pod 模板变更触发修订，单纯调整副本数通常不会生成新模板版本。变更原因可记录在 kubernetes.io/change-cause 注解和发布系统内。

回滚不会自动还原独立配置、数据库变更和外部依赖。完成后核对就绪副本、错误率和关键业务路径，并同步声明式配置源，防止被再次覆盖。

**常见追问**：回退 Pod 模板后业务仍异常，哪些外部状态不会自动恢复？

---

## 47. Service是什么？有啥用？

> 原题 ID：`q0948`

**高频程度**：★★★★★

**考察点**：面试官考察你对 Kubernetes 核心抽象（Pod/Deployment/Service/PV-PVC）、调度与自愈机制、以及生产级运维（探针、滚动更新、资源限制、网络与服务发现）的掌握；能否把‘声明式 API + 控制器调谐’的思想讲清楚是关键。

**回答框架**：

① ClusterIP：默认类型，提供一个集群内部的虚拟 IP 地址。
2. NodePort：在每个节点的 IP 上开放一个特定端口，并将该端口上的流量转发给 Service。
3. LoadBalancer：为需要外部访问的服务提供云提供商的负载均衡器支持。
4. ExternalName：通过返回 CNAME 记录直接指向外部服务。

**参考回答**：

**定义**：Service 是一种抽象机制，用于定义一组逻辑上相关的 Pods 以及访问这些 Pods 的策略。它提供了一个固定的 IP 地址和 DNS 名称，使得其他 Pods 或外部客户端可以方便地找到并连接到提供特定功能的服务。

**功能**：Service 主要用于负载均衡、服务发现及稳定地访问后端 Pods。它可以基于标签选择器自动发现匹配的 Pods，并将请求路由到这些 Pods。

**类型**：

- ClusterIP：默认类型，提供一个集群内部的虚拟 IP 地址。
- NodePort：在每个节点的 IP 上开放一个特定端口，并将该端口上的流量转发给 Service。
- LoadBalancer：为需要外部访问的服务提供云提供商的负载均衡器支持。
- ExternalName：通过返回 CNAME 记录直接指向外部服务。

标准 ClusterIP 服务通常有虚拟 IP。无头服务设置 `clusterIP: None`，对于带选择器的普通场景，DNS 返回后端就绪 Pod 的地址，由客户端选址。ExternalName 通过 DNS 别名指向其他名称，不由 Service 代理流量，使用 HTTP 和 TLS 时需注意主机名匹配。

**常见追问**：生产环境如何做资源 request/limit 和 HPA，避免雪崩或资源浪费？

---

## 48. Ingress是什么?有啥用？

> 原题 ID：`q0949`

**高频程度**：★★★★★

**考察点**：解释 Ingress 资源、控制器、路由规则和 Gateway API 的关系。

**回答框架**：

解释 Ingress 资源、控制器、路由规则和 Gateway API 的关系。

**参考回答**：

Ingress 是声明 HTTP/HTTPS 外部访问规则的 Kubernetes API 资源。通常按主机名和路径把请求路由到后端 Service 及其端口，也可引用 TLS Secret 配置证书。它需要匹配的 Ingress Controller 实际配置代理或负载均衡器。只创建资源不会自动提供可工作的入口。

例如同一域名下 /api 交给后端服务，其余路径交给前端服务。应明确 ingressClassName、pathType、域名解析、证书和 Service 后端是否就绪。具体转发到 Service IP 还是端点取决于控制器。普通 Ingress 不提供任意 TCP 或 UDP 路由的通用标准接口。

Ingress API 已冻结但仍受支持。新功能重点转向 Gateway API，是否迁移要结合控制器实现、协议和团队权限管理需求。

**常见追问**：已有 Ingress 对象却没有外部地址时，你先排查哪几个环节？

---

## 49. 审查技术方案时，如何把问题诊断落实为可验证的修改建议？

> 原题 ID：`q1695`

**高频程度**：★★★

**考察点**：把审查结论写成有触发条件、可落地改动与验收证据的建议。

**回答框架**：

把审查结论写成有触发条件、可落地改动与验收证据的建议。

**参考回答**：

先定位到具体接口或调用路径，给出能复现问题的输入和基线，解释根因如何影响正确性或资源。再提出可执行的修改、风险和对照测试，避免只写“建议优化”。

例如列表接口在循环里逐条查数据库，记录 SQL 次数和尾延迟后，可按租户与权限范围去重 ID，分批查回再按原顺序组装。以下是 Java 示意片段，假设 ids 已通过校验，批量接口在服务端检查租户。

```java
if (ids.isEmpty()) return List.of();
List<Long> unique = new ArrayList<>(new LinkedHashSet<>(ids));
Map<Long, User> found = new HashMap<>();
for (int i = 0; i < unique.size(); i += 200) {
    int end = Math.min(i + 200, unique.size());
    for (User u : dao.findVisible(tenant, unique.subList(i, end))) {
        found.put(u.id(), u);
    }
}
return ids.stream().map(id -> Optional.ofNullable(found.get(id))).toList();
```

这里假设 Java 16 以上，方法返回 List<Optional<User>>，缺失项与不可见项均按空值处理。批大小应核对数据库参数限制。若加缓存，按权限与版本分键，使用有界缓存和同键加载合并，避免共享可变数据。验收时覆盖空输入、重复项、越权、跨批、缺失和并发，比较结果顺序、查询次数和尾延迟。

**常见追问**：只减少 SQL 次数却使单次查询变慢时，如何决定批次大小？

---

## 50. 实际工程中如何做技术选型？

> 原题 ID：`q1767`

**高频程度**：★★★★

**考察点**：考察工程技术选型时识别业务约束、量化权衡、PoC 验证与演进设计的能力。

**回答框架**：

明确目标，筛硬约束，比较候选，验证成本与风险，形成决策并灰度，按线上数据复评。

**参考回答**：

1. 明确业务目标、延迟与可用性底线、预算、合规要求和上线时间。
2. 根据当前流量、数据规模、团队能力和未来增长，先排除违反硬性约束的方案。
3. 列出可比的替代方案，包括维持现状，并统一测试数据与负载。
4. 评估研发、迁移、运维成本和失效风险。对关键假设做小规模验证，观察尾延迟、吞吐与资源占用。
5. 记录决定和被放弃的方案，约定灰度、回退及验收标准。
6. 上线后定期复查指标，在容量、成本或可靠性接近边界时重新评估。

例如数据库选型，先用真实查询与数据分布验证单库索引、读写拆分能否满足目标，再决定是否承担分片路由和跨分片事务的复杂度。

**常见追问**：上线半年后发现原方案不再适用，你会如何评估迁移成本并安排双轨验证？

---

## 51. 多机部署怎么做？

> 原题 ID：`q1814`

**高频程度**：★★★★

**考察点**：多机部署中的负载均衡、状态管理、故障转移与滚动发布。

**回答框架**：

① 无状态服务（API/Worker）：最容易多机部署。任意实例可处理任意请求，直接水平扩容，前面挂 L4/L7 负载均衡（Nginx、HAProxy、云 LB、K8s Service）。
2. 有状态服务（数据库、缓存、消息队列、定时任务）：不能简单复制。需要主从/集群/分片方案，如 MySQL 主从 + MHA/Orchestrator、Redis Cluster/Sentinel、Kafka 多副本、Etcd/Raft。
3. 负载均衡：四层按连接、七层按路径/Header 分流；要处理会话保持（sticky session）或干脆把 session 外置到 Redis。
4. 服务发现：服务实例动态上下线，用 Consul、Etcd、Nacos、K8s DNS/Service 维护地址列表，避免硬编码 IP。
5. 健康检查：liveness/readiness 探针，LB 摘除不健康节点；注意 readiness 要检查依赖（DB、Redis）而不是只返回 200。
6. 配置管理：配置中心（Apollo、Nacos、Consul KV）统一管理，环境隔离，支持热更新；敏感信息走 Secret/Vault。
7. 日志与监控：多机后必须集中式日志（ELK/Loki）和指标（Prometheus + Grafana），否则排障靠 SSH 逐台看日志会崩溃。

**参考回答**：

多机部署的核心是把无状态服务做成可水平扩展、把有状态部分交给外部共享存储或分片，并用负载均衡、服务发现、健康检查、配置与版本一致性来保证整体可用。多机部署不是简单把同一份代码复制到多台机器，而是围绕“状态、流量、发布、故障”四个维度设计。 1) 先区分服务类型

- 无状态服务（API/Worker）：最容易多机部署。任意实例可处理任意请求，直接水平扩容，前面挂 L4/L7 负载均衡（Nginx、HAProxy、云 LB、K8s Service）。
- 有状态服务（数据库、缓存、消息队列、定时任务）：不能简单复制。需要主从/集群/分片方案，如 MySQL 主从 + MHA/Orchestrator、Redis Cluster/Sentinel、Kafka 多副本、Etcd/Raft。 2) 关键组件
- 负载均衡：四层按连接、七层按路径/Header 分流；要处理会话保持（sticky session）或干脆把 session 外置到 Redis。
- 服务发现：服务实例动态上下线，用 Consul、Etcd、Nacos、K8s DNS/Service 维护地址列表，避免硬编码 IP。
- 健康检查：liveness/readiness 探针，LB 摘除不健康节点；注意 readiness 要检查依赖（DB、Redis）而不是只返回 200。
- 配置管理：配置中心（Apollo、Nacos、Consul KV）统一管理，环境隔离，支持热更新；敏感信息走 Secret/Vault。
- 日志与监控：多机后必须集中式日志（ELK/Loki）和指标（Prometheus + Grafana），否则排障靠 SSH 逐台看日志会崩溃。 3) 发布与一致性
- 滚动发布/蓝绿/金丝雀：滚动发布要保证新旧版本兼容，接口向后兼容，数据库变更用 expand-contract（先加字段、双写、再切读、最后删旧字段）。
- 版本一致性：镜像 tag 用不可变 digest，避免“同 tag 不同代码”；配置和代码版本绑定。
- 分布式锁/幂等：多实例并发处理同一任务时，用 Redis/ZK/Etcd 分布式锁或数据库唯一约束保证幂等；定时任务要么选主（Leader Election），要么用分布式调度框架（XXL-JOB、ElasticJob）。 4) 典型部署形态 - 物理机/虚拟机 + Ansible/SaltStack 批量部署；
- 容器 + K8s：Deployment 管无状态，StatefulSet 管有状态，Service/Ingress 管流量，ConfigMap/Secret 管配置；
- 云托管：ECS + SLB + RDS + Redis + MQ，减少自运维。 5) 工程权衡
- 性能 vs 一致性：多副本强一致会牺牲延迟，读多写少可用读写分离/最终一致；
- 可维护性 vs 成本：K8s 抽象强但学习运维成本高，小团队用云托管更划算；
- 可用性 vs 复杂度：多机房/多活能抗机房故障，但数据同步和冲突解决复杂，多数业务同城双活 + 异地备份即可。 例子：一个 Spring Boot API 多机部署：打包 Docker 镜像推仓库 -> K8s Deployment 3 副本 -> Service 负载均衡 -> readiness 探针检查 /health（含 DB ping）-> 配置从 Nacos 拉取 -> 日志送 Loki -> 滚动更新 maxSurge=1 maxUnavailable=0。

无状态副本可逐台摘流，等待在途请求完成再停机，启动通过就绪检查后逐步接回。会话与文件要外置或明确路由策略。有状态服务还需规划复制、故障域、主从切换、写入隔离和恢复演练。

**常见追问**：怎样验证滚动发布时在途请求不丢失，长连接能平滑迁移？

---

## 52. 如果多个接口并发请求，其中一个失败，但其他成功结果仍然要展示，你怎么处理？

> 原题 ID：`q1868`

**高频程度**：★★★

**考察点**：面试官考察你对这一主题的体系化理解与工程落地能力，是否既能讲清原理，也能结合真实场景说清取舍与排障。

**回答框架**：

明确必需项与可降级项，逐路捕获异常并限时，汇总保留状态，按业务策略决定取消或部分展示。

**参考回答**：

先区分必需项与可选项。对允许独立失败的接口，给每路设置超时，将结果记录为成功、失败或超时，保留来源和错误原因。一次性聚合通常要等各路结束，若需要先展示已完成项，则逐项推送进度。

- JavaScript 可用 `Promise.allSettled`，按输入顺序处理各项状态。RxJS 的有限请求仍可用 `forkJoin`，在每个内部 Observable 内用 `catchError` 转成可识别的结果并完成。每路都要发出值，不能仅用空流替代。
- Java 可先在各个 CompletableFuture 上用 handle 转为结果对象，再用 allOf 等待。否则任何异常都会让聚合阶段异常完成。
- Go 可用 WaitGroup 加限并发机制，按索引分别收集结果。若使用 errgroup.WithContext，首个非空错误会取消派生上下文，因此可降级的错误先记录，再让相应任务返回 nil。必需项失败时再按策略取消其余任务。

最终区分“没有数据”和“请求失败”，只为可安全重试的调用设置有限重试。

**常见追问**：一个依赖永远不结束时，如何保证聚合接口能在总截止时间前返回？

---

## 53. CI/CD了解吗？

> 原题 ID：`q2534`

**高频程度**：★★★★

**考察点**：面试官考察工程协作与交付：Git 分支模型、代码回滚与冲突处理、CI/CD 流水线设计；看重你对‘快速且安全上线’的工程实践。

**回答框架**：

区分持续集成、持续交付与持续部署。按提交、构建、测试和扫描设置门禁，晋升同一不可变制品，最后灰度发布、观测与回滚。

**参考回答**：

CI/CD 是通过自动化流水线把代码提交、构建、测试、部署串起来，让软件能小步、频繁、可靠地交付。CI（Continuous Integration，持续集成）指开发者频繁把代码合并到主干，每次合并都自动触发构建和测试，尽早发现集成错误。CD 有两种常见含义：Continuous Delivery（持续交付）指每次通过流水线的代码都可自动发布到类生产环境，但上线到生产通常需要人工点一下；Continuous Deployment（持续部署）则连生产发布也全自动，无需人工审批。

通俗类比：CI 像餐厅后厨每做完一道菜就立刻试吃、检查卫生；CD 像把菜按标准打包好，随时可以端给客人（持续交付），或者自动送到客人桌上（持续部署）。 典型流水线阶段：代码提交/PR -> 静态检查与单元测试 -> 构建镜像/制品 -> 集成测试 -> 安全扫描 -> 部署到测试/预发 -> 生产发布（灰度/蓝绿/金丝雀）-> 监控与回滚。

常用工具：Jenkins、GitLab CI、GitHub Actions、CircleCI、Argo CD、Tekton 等。

适用场景：需要频繁迭代、多人协作、微服务多、发布风险高的团队。核心价值是缩短反馈周期、降低发布风险、提高交付效率。

**常见追问**：主干开发 vs GitFlow，你们怎么选，回滚怎么做？

---

## 54. 线上大量用户无法提交请求，如何止损、定位和恢复？

> 原题 ID：`q2542`

**高频程度**：★★★

**考察点**：面试官考察你对这一主题的体系化理解与工程落地能力，是否既能讲清原理，也能结合真实场景说清取舍与排障。

**回答框架**：

确认影响和分级，按条件止损，定位原因，恢复与对账，复盘防复发。

**参考回答**：

先核实失败比例、受影响入口、租户、地域和起始时间。按团队事故标准分级，指定协调人和同步渠道，冻结无关变更。

1. 先止损。近期发布相关且数据兼容时回滚或降级。依赖故障可切流、限流，保留核心写入能力。数据库切只读只能保护读取，不能恢复提交。写入不可用时应明确告知用户，只有具备持久队列、幂等和状态查询能力时才接收待处理请求。
2. 对照变更时间与错误分布，借助请求 ID、链路和日志逐层排查网关、应用、连接池、数据库锁和外部依赖。不可逆的数据变更不能靠回退应用版本恢复，应评估前向修复和数据订正。
3. 用受控请求验证正常提交，逐步恢复流量。核对失败期间是否出现丢单、重复提交和积压，必要时对账补偿。
4. 复盘影响、根因和各阶段耗时，明确告警、容量、回滚演练与责任人。

**常见追问**：若数据库已执行不向后兼容的变更，如何判断还能否回滚服务？

---

## 55. 使用过git吗？常用指令？

> 原题 ID：`q2568`

**高频程度**：★★★★

**考察点**：面试官考察工程协作与交付：Git 分支模型、代码回滚与冲突处理、CI/CD 流水线设计；看重你对‘快速且安全上线’的工程实践。

**回答框架**：

① 初始化与克隆：git init、git clone <url>。
2. 日常提交：git status 看状态；git add <file> / git add . 加入暂存；git commit -m "msg" 提交；git commit --amend 修改最后一次提交。
3. 查看历史：git log --oneline --graph、git diff
4. 分支与合并：git branch、git checkout -b / git switch -c 新建并切换；git merge <branch> 合并；git rebase 变基使历史线性。
5. 远程协作：git remote -v、git fetch、git pull
6. 撤销与回退：git restore <file> 丢弃工作区改动；git reset --soft/--mixed/--hard <commit> 回退；git revert <commit> 生成反向提交
7. 暂存现场：git stash / git stash pop。

**参考回答**：

Git 是分布式版本控制系统，常用指令围绕「工作区→暂存区→本地仓库→远程仓库」四层流转，核心是 add/commit/push/pull/branch/merge 等。Git 是 Linus 为管理 Linux 内核开发的分布式版本控制系统（DVCS）。与 SVN 这类集中式不同，每个开发者本地都有完整的仓库副本（含全部历史），因此提交、查看历史、切分支都在本地完成，无需联网，只有同步时才和远程交互。

用类比理解：把 Git 想成「游戏存档系统」。工作区是你正在玩的场景，暂存区（index/staging）是「准备存哪些改动」的勾选框，commit 是一次存档快照，分支是并行的存档线，远程仓库（如 GitHub/GitLab）是云存档。 四层数据流：工作区 --git add--> 暂存区 --git commit--> 本地仓库 --git push--> 远程仓库；反向 git pull/fetch 拉取，git checkout/restore 从仓库恢复到工作区。

常用指令按场景：

1) 初始化与克隆：git init、git clone <url>。
2) 日常提交：git status 看状态；git add <file> / git add . 加入暂存；git commit -m "msg" 提交；git commit --amend 修改最后一次提交。
3) 查看历史：git log --oneline --graph、git diff（工作区 vs 暂存区）、git diff --staged、git show <commit>。
4) 分支与合并：git branch、git checkout -b / git switch -c 新建并切换；git merge <branch> 合并；git rebase 变基使历史线性。
5) 远程协作：git remote -v、git fetch、git pull（获取后按配置合并、变基或仅快进）、git push、git push -u origin main。
6) 撤销与回退：git restore <file> 丢弃工作区改动；git reset --soft/--mixed/--hard <commit> 回退；git revert <commit> 生成反向提交（安全，适合已推送）。
7) 暂存现场：git stash / git stash pop。

适用场景：多人协作、需要分支并行开发、需要完整历史追溯与回滚的工程，几乎成为现代软件开发的事实标准。

按提交回退时，`reset --soft` 移动当前分支指针，保留暂存区和工作区。`--mixed` 还重置暂存区，`--hard` 还覆盖已跟踪的工作区内容，可能丢失改动。误移分支后可用 `git reflog` 找到旧提交并新建救援分支，未提交内容未必能恢复。

共享历史通常用 revert。确需改写个人远端分支时，带明确预期提交的 `--force-with-lease` 能在远端已改变时拒绝更新。普通强推缺少这项检查。

**常见追问**：误把本地分支移回上周的提交，怎样在不覆盖工作区的情况下找回原提交？

---

## 56. 哪些场景不适合使用流式响应？

> 原题 ID：`q3141`

**高频程度**：★★★★

**考察点**：判断 SSE、WebSocket、普通响应与异步任务的边界，说明事务语义、重放与代理缓冲。

**回答框架**：

从部分结果价值、提交语义、重放要求、网络环境和资源开销选传输方式。

**参考回答**：

流式响应的收益来自部分结果能被及时消费。以下情形要优先评估一次性返回或异步任务。

1. 支付、下单等操作只能以服务端最终状态为准。可以推送进度，但不能把进度消息当作事务已提交的凭证。
2. 整体校验、排序、脱敏或审批完成前不能展示，提前发送的内容难以收回。
3. 结果小、处理快，长连接和分段解析的成本可能大于收益。
4. 需要断点续传或审计但没有事件序号、持久记录和去重机制。SSE 可结合事件 ID 和 Last-Event-ID 恢复，服务端仍要保存并重放缺失事件。WebSocket 通常需要应用自定义恢复协议。
5. 中间代理缓冲、空闲超时、连接额度有限或存在慢消费者。应验证端到端到达时间、背压、取消与资源释放。

长耗时、必须可靠查询的操作可先返回任务 ID，再用轮询、回调或事件流通知，最终状态保存在服务端。

**常见追问**：流式输出中途客户端断开，服务端如何优雅取消并释放资源？

---

## 57. 项目中的性能优化如何定位、实施和验证？

> 原题 ID：`q3250`

**高频程度**：★★★★

**考察点**：考察基于指标定位系统瓶颈，并按缓存、并发、批处理、异步与架构分层优化的能力。

**回答框架**：

1) 定义用户可感知的目标和性能基线；2) 通过指标、trace、profile 与压测定位瓶颈；3) 用最窄的措施解决已证实的瓶颈；4) 校验一致性、容量、错误率与成本等副作用；5) 灰度验证并持续监控回归。

**参考回答**：

性能优化应是“度量—定位—假设—验证—固化”的闭环。先定义用户可感知的目标和基线，例如成功率、p95/p99、吞吐、资源成本与数据正确性；再用指标、分布式追踪、profile、日志和压测判断瓶颈是在 CPU、锁、IO、数据库、缓存、网络还是下游依赖，避免凭感觉改代码。

方案应针对已证实的瓶颈选择最窄的一层：减少重复计算或序列化、修复索引和查询模式、批处理、连接复用、缓存、异步化、限流/背压或容量扩展。每种方案都有副作用，例如缓存的一致性、批处理的等待时间、并发的排队和异步化的失败补偿，因此需要同时检查错误率、正确性、容量和成本。

最后在接近真实的负载下回归验证，灰度发布并持续监控。如果指标没有改善，就撤回假设并继续定位；一次优化不能只报告局部耗时下降，而要说明端到端结果和取舍。

服务先看 RED（请求速率、错误、耗时），资源看 USE（利用率、饱和度、错误）。Go 可结合 CPU、heap、mutex 和 block profile，数据库看慢查询和执行计划。对照测试固定数据分布、并发、硬件与缓存状态，预热后重复多轮，比较吞吐、P95/P99、错误率和成本。

**常见追问**：如果单个 SQL 已很快但接口 p99 仍高，你会怎样用 trace 和线程池指标继续定位？

---

## 58. 如何进行git的分支管理？

> 原题 ID：`q3319`

**高频程度**：★★★★

**考察点**：面试官考察工程协作与交付：Git 分支模型、代码回滚与冲突处理、CI/CD 流水线设计；看重你对‘快速且安全上线’的工程实践。

**回答框架**：

① 拉分支：git switch -c feature/login main
2. 同步主干：git fetch && git rebase origin/main（保持线性历史）或 git merge origin/main（保留合并记录）
3. 合并：PR/MR 中 squash merge 可把 feature 压成一个提交，保持 main 干净；merge commit 保留完整历史；rebase 后 fast-forward 得到线性历史。
4. 保护分支：main/develop 禁止直接 push，必须 PR + 至少一人 review + CI 通过。
5. 命名与生命周期：feature/xxx、bugfix/xxx、hotfix/xxx，合并后删除，避免分支堆积。

**参考回答**：

Git 分支管理本质是用轻量分支隔离开发线，通过约定分支模型（如 Git Flow、GitHub Flow、Trunk-Based）和合并策略（merge/rebase）控制代码集成节奏与发布风险。Git 分支不是复制目录，而是一个指向提交对象的可变指针，创建/切换成本极低，因此鼓励频繁开分支。

常见模型：

1) Git Flow：长期分支 main（生产）和 develop（集成），短期分支 feature/*、release/*、hotfix/*。适合有明确版本发布周期的项目，但分支多、合并复杂。
2) GitHub Flow：main 永远可部署，任何改动从 main 拉 feature 分支，PR + CI 后合并回 main，再部署。适合持续交付的 Web 服务。
3) Trunk-Based：所有人尽量在主干（trunk）上小步提交，配合短生命周期分支和特性开关。适合高频发布、强 CI/CD 团队。 核心操作与策略：

- 拉分支：git switch -c feature/login main
- 同步主干：git fetch && git rebase origin/main（保持线性历史）或 git merge origin/main（保留合并记录）
- 合并：PR/MR 中 squash merge 可把 feature 压成一个提交，保持 main 干净；merge commit 保留完整历史；rebase 后 fast-forward 得到线性历史。
- 保护分支：main/develop 禁止直接 push，必须 PR + 至少一人 review + CI 通过。
- 命名与生命周期：feature/xxx、bugfix/xxx、hotfix/xxx，合并后删除，避免分支堆积。

通俗类比：main 是已上架的商品，develop 是装配线，feature 是零件加工区；零件在加工区做好、质检（CI/review）后再装到装配线，最后上架。分支就是不同工位，互不干扰。

选择依据：发布节奏慢、多版本并行选 Git Flow；持续部署选 GitHub Flow；追求极速集成选 Trunk-Based。关键不是模型名字，而是团队约定统一、自动化门禁和短分支。

不要擅自变基其他人已依赖的历史。个人分支需要变基并更新远端时，先确认远端预期提交，再用带明确期望值的 `--force-with-lease` 保护其他人的提交。受保护分支按团队流程走合并请求。

**常见追问**：如果同事已经基于你的分支开发，变基会带来哪些协作问题？

---

## 59. php fast-cgi是什么？并发管理？

> 原题 ID：`q3391`

**高频程度**：★★★

**考察点**：面试官考察你对这一主题的体系化理解与工程落地能力，是否既能讲清原理，也能结合真实场景说清取舍与排障。

**回答框架**：

FastCGI 通信，PHP-FPM 主从职责，三种进程模式，并发容量与超时排队。

**参考回答**：

FastCGI 是 Web 服务器与常驻应用进程交换请求参数、请求体和响应的协议。PHP-FPM 是常见的 PHP FastCGI 进程管理器。Nginx 可经 Unix socket 或 TCP 把请求交给 FPM，master 管理池和 worker，通常每个 worker 一次处理一个请求。

- static 固定进程数。
- dynamic 根据启动数与空闲进程上下限调整。
- ondemand 在请求到来时启动进程，空闲超时后回收。

pm.max_children 限制一个池同时处理的请求数。请求可能先在监听队列等待，排队过长才可能超时或失败。容量可由可用内存减去共享区、系统开销及余量，再除以实测单进程增量占用进行估算。还要受 CPU、数据库连接和下游配额约束。

pm.max_requests 可周期回收 worker。request_terminate_timeout、上游读取超时与业务超时需要协调，观察忙进程数、队列长度和慢日志后再调整。

**常见追问**：CPU 仍有余量但 FPM 监听队列持续增长，你会先查哪些指标？

---

## 60. 讲一下你对中间件的理解，可以分成哪些类别？

> 原题 ID：`q3434`

**高频程度**：★★★

**考察点**：面试官考察你对这一主题的体系化理解与工程落地能力，是否既能讲清原理，也能结合真实场景说清取舍与排障。

**回答框架**：

① 消息中间件：Kafka、RabbitMQ、RocketMQ、Pulsar，解决异步、削峰、解耦、最终一致性。
2. RPC/服务治理中间件：Dubbo、gRPC、Thrift、Spring Cloud、Nacos、Sentinel，解决服务发现、负载均衡、熔断限流、远程调用。
3. 缓存中间件：Redis、Memcached、本地缓存 Caffeine，解决热点数据低延迟访问。
4. 数据库访问/分库分表中间件：MyBatis、ShardingSphere、Vitess、ProxySQL，解决 ORM、连接池、读写分离、分片路由。
5. Web/网关中间件：Nginx、Apache、Spring Cloud Gateway、Kong、Envoy，解决反向代理、路由、鉴权、限流、TLS 终止。
6. 任务调度/协调中间件：XXL-JOB、Quartz、Elastic-Job、ZooKeeper、etcd，解决定时任务、分布式锁、选主、配置同步。
7. 日志/监控/链路中间件：ELK、Prometheus、SkyWalking、OpenTelemetry，解决可观测性。

**参考回答**：

中间件是位于操作系统/网络与业务应用之间的通用软件层，用于屏蔽底层复杂性、提供可复用的横切能力，按功能可分为消息、RPC/服务治理、缓存、数据库访问、Web/网关、任务调度、日志监控等类别。可以把中间件理解成‘应用和底层资源之间的插座/适配层’：应用不需要直接跟操作系统、网络协议、数据库驱动、磁盘文件打交道，而是通过中间件提供的统一接口完成通信、存储、调度、治理等通用能力。

它的核心价值是解耦、复用、标准化和可观测。 按常见维度可分为：

1. 消息中间件：Kafka、RabbitMQ、RocketMQ、Pulsar，解决异步、削峰、解耦、最终一致性。
2. RPC/服务治理中间件：Dubbo、gRPC、Thrift、Spring Cloud、Nacos、Sentinel，解决服务发现、负载均衡、熔断限流、远程调用。
3. 缓存中间件：Redis、Memcached、本地缓存 Caffeine，解决热点数据低延迟访问。
4. 数据库访问/分库分表中间件：ShardingSphere、Vitess、ProxySQL，解决 ORM、连接池、读写分离、分片路由。
5. Web/网关中间件：Nginx、Apache、Spring Cloud Gateway、Kong、Envoy，解决反向代理、路由、鉴权、限流、TLS 终止。
6. 任务调度/协调中间件：XXL-JOB、Quartz、Elastic-Job、ZooKeeper、etcd，解决定时任务、分布式锁、选主、配置同步。
7. 日志/监控/链路中间件：ELK、Prometheus、SkyWalking、OpenTelemetry，解决可观测性。
8. 按广义数据基础设施划分，可列举 HDFS、HBase、ClickHouse、Flink，解决海量数据存储与计算。 从架构位置看，又可分为接入层、服务层、数据层、基础设施层中间件；从部署形态看，有 SDK 嵌入式、Sidecar/Agent 代理式、集中式集群。

选型时要看一致性、吞吐、延迟、运维成本、团队熟悉度，而不是只追新。

MyBatis 是嵌入应用的数据访问与映射框架。分片路由和数据库代理解决另一类问题。严格按组件职责划分，HDFS 属于分布式文件系统，ClickHouse 属于分析型数据库，Flink 属于流批计算引擎。

**常见追问**：分库路由由应用内组件或独立代理实现时，部署和故障边界有何变化？

---

## 61. AI 编程如何形成需求澄清、最小修改和测试验证闭环？

> 原题 ID：`q3628`

**高频程度**：★★★

**考察点**：面试官考察你对这一主题的体系化理解与工程落地能力，是否既能讲清原理，也能结合真实场景说清取舍与排障。

**回答框架**：

把需求转为验收条件，限定上下文与工具，最小修改，按失败证据迭代并独立验收。

**参考回答**：

目标是把需求转成可验证的行为，用尽可能小的改动满足它，并留下可重复的回归检查。Harness 指为执行和检验任务准备的环境、输入、工具、测试与反馈机制。

1. 澄清预期、非目标、接口兼容性和验收样例。必要时先复现现有错误。
2. 只提供相关且获准的上下文。把外部文档和日志视为数据，限制工具权限、网络与文件写入范围，隔离测试数据和凭据。
3. 先定位负责逻辑，做范围最小的修改。检查差异，排除无关改写、虚构依赖和绕过断言的改动。
4. 运行目标测试和相关回归。根据具体失败调整实现，限制循环次数，持续失败时记录证据并请人判断。
5. 汇报变更、实际验证与未验证风险。高影响发布需要独立审查、监控和明确的回退办法。

**常见追问**：AI 生成的实现与测试都采用了错误假设，如何设计独立的验收依据？

---

## 62. 单元测试在工程交付中解决什么问题？应覆盖哪些行为边界？

> 原题 ID：`q3636`

**高频程度**：★★★

**考察点**：用可重复的小范围验证保护业务契约与变更边界。

**回答框架**：

用可重复的小范围验证保护业务契约与变更边界。

**参考回答**：

单元测试将可观察行为固定成能自动重复的样例，帮助开发者在改动后快速定位回归，也能迫使设计明确输入、输出和失败语义。优先覆盖业务规则、关键分支和容易再次出错的边界。

以订单折扣为例，覆盖门槛以下、恰好达到、超过门槛、封顶、金额舍入和不合法输入。涉及状态时检查重复调用、非法状态迁移及失败后副作用是否发生。时钟、随机值和外部依赖可通过注入控制。测试断言应落在公开结果和必要的交互契约，避免绑定私有方法顺序。

每次修复缺陷先加入可以失败的复现用例，再证明改动后通过。真实数据库隔离、跨进程通信、部署与系统性能还需集成或端到端验证。覆盖率用于找漏项，不能单凭百分比判断质量。

**常见追问**：哪些依赖适合替身，哪些行为必须用真实集成环境验证？

---

## 63. 如何提升 AI 生成工程文档的事实准确性并评估？

> 原题 ID：`q3637`

**高频程度**：★★★

**考察点**：用可追溯的事实清单、独立验证和可重复评测检查 AI 工程文档。

**回答框架**：

用可追溯的事实清单、独立验证和可重复评测检查 AI 工程文档。

**参考回答**：

先限定版本和文档读者。把代码、接口定义、配置、运行样例和已批准设计作为证据，区分已实现、计划中和未知项。生成时要求关键结论能回到具体版本和出处，证据矛盾时明确标注。

复核时把段落拆成最小可检查断言。字段与默认值对照源码和接口定义，运行步骤在隔离的干净环境复现，架构图核对真实调用关系。对权限、数据删除和回滚要求重点人工复核。引用存在还要检查它是否真正支持断言。

固定代表性任务集，分别记录正确断言占已核验断言的比例、必要信息覆盖率、无依据断言数和示例复现成功率。保留无法核实项与严重错误数量，避免只统计容易验证的句子。比较版本时保持任务、证据快照和判定规则一致。

**常见追问**：如果文档全部正确但省略了关键回滚步骤，哪项指标会暴露这一问题？

---

## 64. 如何在给定系统架构和负载下设计缓存、并发与容量治理？

> 原题 ID：`q4002`

**高频程度**：★★★

**考察点**：Little 定律的统计口径、回源流量、并发预算与容量验证。

**回答框架**：

从流量分布、缓存命中、排队和下游预算推导容量，再用压测反证。

**参考回答**：

先画出请求路径，标出峰谷流量、读写比、热点、单请求扇出、允许的陈旧度和延迟目标。以下是假设算例。

**估算** 在平稳统计窗口内，平均在途数 L=到达率 λ×平均停留时间 W。每秒 2000 个请求、平均 50 ms，对应 100 个在途请求。P99 是分位数，不能替代均值。若每个请求读一次，缓存命中率 95%，无重试或预取，平均每秒回源约 100 次。若每次只占用一条数据库连接 20 ms，平均占用约 2 条。这些平均值不宜直接当池上限。

**缓存** 按访问分布选本地或共享缓存，按热点集合及对象大小估算容量。写后失效或版本校验要满足一致性要求。用 TTL 抖动、同键请求合并和有界负缓存应对集中失效、击穿和穿透，隔离租户与权限。

**并发治理** 用下游承载能力倒推全局并发、每实例连接池和队列上限，设置超时、背压、过载拒绝和重试预算。模拟冷启动、单节点故障和热点回源，观察成功吞吐、P99、拒绝率、等待时间与资源饱和点，在拐点前留出容量余量并制定扩缩容阈值。

**常见追问**：缓存命中率从 95% 降到 80% 时，回源量和连接池排队压力如何变化？

---

## 65. 数据分块（chunking）在什么访问模式下能减少 I/O？有哪些代价？

> 原题 ID：`q3788`

**高频程度**：★★★

**考察点**：考察数据分块仅在访问局部、可跳读或可并行处理时才可能降低 I/O，并识别其额外成本。

**回答框架**：

1) 明确访问模式和存储介质；2) 比较整文件读取与按块定位；3) 说明块大小、对齐和索引；4) 分析小块带来的元数据、请求和放大；5) 用字节数、请求数和尾延迟验证。

**参考回答**：

分块不会天然减少 I/O。它在只需读取对象的一小部分、可以按索引跳到相关块、能够流式处理或并行读取时，才可能减少传输/读取的总字节数和等待时间。

例如列式文件按列块读取，或 RAG 只加载命中文档块。

如果每次仍要扫完所有块，或者块太小导致大量系统调用、对象存储请求、索引查找和元数据开销，分块反而可能更慢。块太大又会把无关数据一起读入，造成读放大；压缩、缓存和底层页大小同样会影响结果。

因此应基于真实查询分布选择块大小和索引，并测量读取字节、请求数、缓存命中、CPU 解压和 p95/p99，而不是把 chunking 当作普适优化。

**常见追问**：为什么对象存储上把块切得极小，常会提高而不是降低请求成本？

---

## 66. Kubernetes 集群内应用如何通过 Service 访问外部数据库、缓存等服务？

> 原题 ID：`q0939`

**高频程度**：★★★

**考察点**：区分 DNS 别名、外部端点代理和直连时的地址、端口及 TLS 行为。

**回答框架**：

区分 DNS 别名、外部端点代理和直连时的地址、端口及 TLS 行为。

**参考回答**：

如果应用本身支持配置外部数据库或缓存域名，可以直接使用服务商提供的地址。需要统一集群内名称时，ExternalName Service 可让 DNS 返回外部域名的 CNAME，不会创建普通 ClusterIP 转发路径，也不负责转换端口。检查客户端使用的主机名是否与 TLS 证书及协议要求一致。

需要稳定的虚拟 IP 或端口映射时，可创建无选择器的普通 ClusterIP Service，另由管理员或控制器维护 EndpointSlice。切片与 Service 在同一命名空间，使用 kubernetes.io/service-name 标签关联，确保地址类型、端口名称、协议、就绪状态和目标地址都正确。数据平面按这些端点转发，外部地址变化时必须更新。

若采用无头 Service 和自维护端点，DNS 可直接返回后端地址，客户端要处理选择和重连。三种方式都需要网络可达、适当的出站策略及独立的数据库认证，主从角色不能靠普通 Service 自动识别。

**常见追问**：当外部数据库只提供会变化的域名和严格 TLS 校验时，优先选哪种访问方式？

---

## 67. 构建工具为什么选择 Gradle？

> 原题 ID：`q1975`

**高频程度**：★★★

**考察点**：考察构建工具选型能力。核心是 Gradle 的 Task DAG 模型、增量构建、构建缓存与守护进程带来的性能优势，以及可编程性。

**回答框架**：

1）构建模型：Task 组成有向无环图（DAG），声明输入输出判断 up-to-date；
2）语言与扩展：Groovy/Kotlin DSL，可写条件、循环、自定义 Task；
3）性能机制：Daemon、增量构建、构建缓存、并行执行、配置缓存；
4）依赖管理：多仓库、依赖约束、BOM、依赖锁定；
5）对比 Maven：生命周期僵化、扩展成本高；适用场景与迁移路径。

**参考回答**：

构建工具的本质是把源码、依赖、资源、测试、打包这些步骤组织成一条可重复、可增量、可并行的流水线。

- Ant 像手工脚本，灵活但难维护；
- Maven 像固定模板，约定优于配置但扩展要写插件、生命周期僵化；
- Gradle 的定位是『可编程的构建系统』。

我讲五点。

- 第一，构建模型：Gradle 把构建过程建模为 Task 的有向无环图，每个 Task 声明输入和输出，Gradle 据此判断是否最新、能否跳过、能否并行。比如 compileJava 的输入是源码和 classpath，输出是 class 文件，源码没变就跳过，这就是增量构建，而且它靠的是内容哈希和快照，不是时间戳。
- 第二，语言与扩展：用 Groovy 或 Kotlin DSL，构建脚本本身就是代码，可以写条件、循环、函数和自定义 Task，比 Maven 的 XML 表达能力强很多，还能通过 buildSrc 或 included build 复用构建逻辑。
- 第三，性能机制，这也是选它的主要原因：Gradle Daemon 常驻 JVM 避免每次构建重新启动和 JIT 预热；增量构建基于输入输出快照只执行受影响部分；构建缓存把 Task 输出按输入哈希缓存到本地或远程，可以跨机器复用；多模块项目可以并行跑无依赖 Task；配置缓存进一步缓存配置阶段的结果。
- 第四，依赖管理：支持 Maven 和 Ivy 仓库，支持动态版本、依赖约束、平台 BOM、依赖锁定，能处理传递依赖冲突。
- 第五，生态与迁移：Android 官方构建工具就是 Gradle，Java 生态里 Spring Boot、Quarkus 也深度集成，而且可以逐步从 Maven 迁移，兼容 Maven 仓库和 POM。打个比方，Maven 像高铁，轨道固定、准点但改线路难；Ant 像自己开车，想去哪去哪但路线得自己画；Gradle 像可编程的导航系统，既有默认路线又能按需改道，还知道哪些路段走过、哪些可以并行。

适用场景是多模块、多语言、需要自定义构建逻辑、对构建速度敏感的项目；如果项目非常简单且团队只想要稳定约定，Maven 也足够。

Gradle 的可编程性也会提高脚本维护成本。需关注守护进程与并行构建的内存开销，确认插件能否使用配置缓存。对结构简单、约定已满足的项目，先比较构建耗时和迁移收益。

**常见追问**：Gradle 的配置阶段和执行阶段有什么区别？配置缓存有什么限制？

---

## 68. 项目中如何使用 Elasticsearch（ES）实现检索与分析？

> 原题 ID：`q3400`

**高频程度**：★★★★

**考察点**：从检索需求推导字段建模、同步、查询与聚合策略。

**回答框架**：

从检索需求推导字段建模、同步、查询与聚合策略。

**参考回答**：

先确定搜索条件、排序、过滤、数据鲜度与响应目标。全文字段通常用 text 并选择分析器，精确过滤、排序和分组可以用 keyword 子字段。多个同类型值可直接使用数组。对象数组若要求同一元素内多个字段同时匹配，需考虑 nested。键名很多且不固定时可用 flattened 限制映射膨胀，叶子主要按关键字语义处理，不能当作独立强类型字段。

从业务库批量导入并通过变更日志增量更新，文档 ID 和版本保证重复事件幂等，处理乱序与删除。新索引用别名切换并留回滚窗口。仅在数据可由权威源重建、能承受节点故障的初始导入阶段，才考虑暂时把副本数降为零，切换前恢复冗余并检查集群状态。

查询中将相关度条件和精确过滤分开，按需高亮、分页。terms 适合高频分组，cardinality 是近似去重计数，composite 可分页遍历组合分组。最后用标注查询和真实负载验证相关性、尾延迟、更新可见时间与资源消耗。

**常见追问**：对象数组为什么会产生跨元素误匹配，nested 索引需要付出哪些代价？

---

## 69. HTTP 客户端如何按目标站点隔离连接池，并管理连接和回收资源？

> 原题 ID：`q1752`

**高频程度**：★★★★

**考察点**：理解客户端、传输层、目标地址与连接复用的关系。

**回答框架**：

先说明连接池归属，判断何时共享或拆分 Transport，再约束并发、空闲连接与回收。

**参考回答**：

以 Go 为例，连接复用主要由 http.Transport 管理。一个 Transport 可按连接目标维护多组连接，多个 Client 也可能共享同一个 Transport。仅增加 Client 数量未必隔离连接池。

普通请求可复用长期存活的 Client 与 Transport，为每个目标配置合理的连接上限、空闲连接和超时。若不同站点需要不同代理、TLS 配置、连接预算或故障隔离，可按策略分组使用独立 Transport，并在应用层限制并发和排队。HTTP/2 会在单连接复用多个流，连接数不能直接代表请求并发数。

不要每次请求新建池。站点很多时要限制池的种类和总连接预算，按空闲时间或容量淘汰，淘汰时关闭空闲连接。处理完响应后关闭响应体，允许复用时按协议要求读完。

**常见追问**：那站点很多时，客户端实例会不会太多？你怎么控制数量和回收？

---

## 70. 如何审查 AI 生成代码的正确性、安全性、依赖与可维护性？

> 原题 ID：`q1484`

**高频程度**：★★★★

**考察点**：通过需求对照、依赖核验、权限检查和边界测试审查生成代码。

**回答框架**：

明确契约，核实 API 与依赖，检查边界、权限、并发和资源生命周期，再以独立测试与差异审查验收。

**参考回答**：

不能只看代码本身，必须先明确AI生成代码的典型风险：幻觉API、边界条件缺失、安全漏洞、并发/资源问题、依赖与版本错误，以及看似正确但语义偏差。

1. 事实性幻觉：AI常编造不存在的库、函数、参数或配置项。例如调用 requests.get(..., timeout=5, retry=3)，但 requests 并没有 retry 参数；或使用 pandas.read_csv(..., engine='pyarrow', chunksize=...) 这类不存在的组合。
2. 边界与异常：AI倾向写“快乐路径”。例如列表为空、除零、None、超长输入、文件不存在、网络超时、编码错误。典型例子： def avg(xs): return sum(xs)/len(xs) 空列表直接 ZeroDivisionError。
3. 安全漏洞：拼接SQL、命令注入、路径穿越、硬编码密钥、不校验用户输入、反序列化不可信数据。例如： os.system(f"ls {user_input}") 或 cursor.execute(f"SELECT * FROM users WHERE name='{name}'")。
4. 并发与资源：未关闭文件/连接、未加锁的共享状态、线程池未shutdown、异步函数里调用阻塞IO、连接池耗尽。
5. 语义偏差：代码能跑但业务含义错。例如分页 offset 从0还是1、金额用float、时间时区、排序稳定性、去重键选错。
6. 依赖与版本：AI按旧版本API生成，或引入未声明的依赖；核对官方包名、发布来源和维护者，避免引入仿冒或不存在的包。检查锁文件差异和传递依赖，执行许可证与已知漏洞扫描，确认版本和运行环境兼容。
7. 可维护性：重复代码、魔法数、无类型标注、无日志、无测试。

回答时最好先问：这段代码运行环境是什么？输入输出契约是什么？有没有测试？然后逐条给出具体问题和修复建议。

**常见追问**：生成的补丁新增了一个陌生依赖，在采用前你会核实哪些证据？

---

## 71. 执行时间长于调度周期的任务，如何防止定时重入和并发重复执行？

> 原题 ID：`q2634`

**高频程度**：★★★

**考察点**：调度器非重入边界、异步派发、多实例租约与业务幂等。

**回答框架**：

区分串行周期任务、异步派发和多实例执行，明确跳过、合并或排队的业务语义。

**参考回答**：

先确定任务超时后应该跳过本轮、延迟、合并触发还是保留每一轮。若每 5 秒触发一次，每轮耗时 10 秒，单个串行执行者无法长期按时处理全部轮次。

Java ScheduledThreadPoolExecutor 对同一次 scheduleAtFixedRate 注册的连续执行不会重叠，即使线程池有多个线程。超期后下一轮可迟到并紧接着执行。scheduleWithFixedDelay 则从上次结束起再等待固定延迟。任务抛出未处理异常还可能导致后续周期执行被抑制。

若定时方法只是把耗时工作提交给另一个线程池便返回，真正的业务任务仍可重叠。单进程可在派发前用原子标记争抢执行权，失败则跳过，实际工作结束后在 finally 释放，提交失败也要释放。独立注册的多个任务同样需额外协调。

多实例可按业务键和计划时间建立唯一执行记录，结合带租约的任务认领与续约。为防过期持有者恢复后继续写入，可给每次认领分配单调递增的 fencing token，由存储端拒绝过期写。对外部副作用使用幂等键、重试和对账，不能只凭分布式锁承诺恰好一次。

**常见追问**：如果旧实例长时间暂停，租约过期后恢复，如何防止它覆盖新结果？

---

## 72. CDN 如何加速静态资源分发？缓存刷新与回源如何设计？

> 原题 ID：`q3337`

**高频程度**：★★★

**考察点**：CDN 节点缓存、过期刷新、请求合并与源站保护。

**回答框架**：

域名接入：把静态资源域名（如 static.xxx.com）CNAME 到阿里云分配的 CDN 域名。智能调度：用户请求先到阿里云 DNS/调度中心，基于用户 IP、节点负载、健康度、网络质量，返回最优边缘节点 IP（GSLB 全局负载均衡）。边缘命中：节点有缓存直接返回（命中率高则回源少、延迟低）。回源：未命中或过期时，节点按回源配置（回源 HOST、协议、端口、权重）去源站拉取，可走回源链路优化/专线。缓存策略：靠 Cache-Control/Expires 等响应头 + 控制台缓存规则（按路径/后缀设 TTL），支持忽略参数、强制缓存等。刷新预热：文件变更用刷新（URL/目录）失效缓存，大促前用预热提前铺到节点。

**参考回答**：

CDN本质是把静态资源缓存到离用户最近的边缘节点，通过DNS调度把用户请求引到最优节点，回源只在缓存未命中时发生；阿里云CDN就是这套机制的产品化。

**一、核心原理（通俗类比）**

CDN像连锁便利店：总仓（源站）在偏远地方，如果每个顾客都去总仓拿货又慢又挤。于是在各小区开便利店（边缘节点），提前把常用商品（静态资源）铺过去，顾客就近取货。

**二、关键流程**

1. 域名接入：把静态资源域名（如 static.xxx.com）CNAME 到阿里云分配的 CDN 域名。
2. 智能调度：用户请求先到阿里云 DNS/调度中心，基于用户 IP、节点负载、健康度、网络质量，返回最优边缘节点 IP（GSLB 全局负载均衡）。
3. 边缘命中：节点有缓存直接返回（命中率高则回源少、延迟低）。
4. 回源：未命中或过期时，节点按回源配置（回源 HOST、协议、端口、权重）去源站拉取，可走回源链路优化/专线。
5. 缓存策略：靠 Cache-Control/Expires 等响应头 + 控制台缓存规则（按路径/后缀设 TTL），支持忽略参数、强制缓存等。
6. 刷新预热：文件变更用刷新（URL/目录）失效缓存，大促前用预热提前铺到节点。

**三、为什么用**

- 降低访问延迟：就近接入，减少 RTT 和丢包。
- 减轻源站压力：大部分请求被边缘拦截。
- 抗量：大促/热点事件靠节点分摊带宽。
- 安全与可用：可叠加 WAF、DDoS 防护、HTTPS 证书托管。

**四、适用场景**

静态资源（图片/JS/CSS/视频/安装包）、点播直播分发、下载加速、动态加速（如全站加速 DCDN，走最优路由回源）。

**五、落地要点**

- 动静分离：静态走 CDN，动态走源站或 DCDN。 - 版本化文件名（hash）解决缓存更新问题，比频繁刷新更可靠。 - 监控命中率、回源率、5xx、首包时间，按需调 TTL 和回源配置。

多级缓存可在边缘和源站之间设置上层汇聚缓存，对相同缓存键的并发未命中合并回源。短时缓存允许复用的不存在响应，避免把权限错误或个性化响应共享。按实际内容差异选择查询参数、请求头和 Vary 维度，兼顾隔离与命中率。版本化静态资源先上传新文件再切入口，旧版本保留到缓存和回滚窗口结束。

**常见追问**：热点文件刚刷新时，大量边缘节点同时未命中，怎么避免压垮源站？

---

## 73. AJAX 异步交互与服务端事务边界应如何设计？

> 原题 ID：`q3350`

**高频程度**：★★★

**考察点**：明确异步 HTTP 请求与数据库事务的边界，用业务状态和幂等处理重试。

**回答框架**：

明确异步 HTTP 请求与数据库事务的边界，用业务状态和幂等处理重试。

**参考回答**：

AJAX 让页面发起请求后继续处理交互。Promise 完成、浏览器取消或客户端超时都不能直接决定服务端事务是否提交。一次 HTTP 请求可以包含零个、一个或多个事务，边界由业务不变量决定。

例如提交订单时，前端为同一次业务尝试保留幂等键。服务端校验身份和输入，在短事务内写入订单、必要的库存变化以及幂等记录，依靠唯一约束控制并发。提交成功后再返回确认。若响应丢失，客户端按同一键查询状态或重试，不能重复扣减。

涉及支付等远端操作时，避免持有数据库锁等待网络。用事务发件箱、状态机和幂等消费者推进流程，失败时重试、补偿或对账。页面可展示处理中并轮询或订阅结果。按钮防重复点击只是交互优化，服务端仍需独立保证一致性。

**常见追问**：客户端已经超时，服务端随后成功提交，重试怎样得到原来的结果？

---

## 74. 下单支付出货接口自动化测试方案设计？

> 原题 ID：`q3503`

**高频程度**：★★★

**考察点**：覆盖订单状态转换、支付回调幂等、异常补偿与发货结果验证。

**回答框架**：

单元测试：订单状态机、金额计算、库存扣减逻辑，用Mock隔离DB/第三方。契约测试：消费者驱动契约（Pact），保证订单服务与支付、库存、物流服务接口字段/错误码一致。接口集成测试：真实DB+Mock第三方支付，验证下单→支付→出货全链路。端到端测试：少量核心场景，真实或沙箱支付。状态机：待支付→已支付→已发货→已完成；非法流转应拒绝。幂等：同一订单重复支付回调只处理一次，用唯一业务号+去重表/Redis。

**参考回答**：

针对下单-支付-出货链路，设计分层自动化测试：接口契约/状态机校验、幂等与并发、数据一致性、异常补偿，用测试金字塔与契约测试保证稳定。

**一、目标与范围**

下单支付出货是典型分布式事务链路：创建订单→支付回调→库存扣减→发货。自动化测试要覆盖：接口功能、状态流转、幂等、并发、数据一致性、异常与补偿。

**二、分层设计（测试金字塔）**

1. 单元测试：订单状态机、金额计算、库存扣减逻辑，用Mock隔离DB/第三方。
2. 契约测试：消费者驱动契约（Pact），保证订单服务与支付、库存、物流服务接口字段/错误码一致。
3. 接口集成测试：真实DB+Mock第三方支付，验证下单→支付→出货全链路。
4. 端到端测试：少量核心场景，真实或沙箱支付。

**三、关键测试点**

- 状态机：待支付→已支付→已发货→已完成；非法流转应拒绝。
- 幂等：同一订单重复支付回调只处理一次，用唯一业务号+去重表/Redis。
- 并发：同一库存多订单并发扣减，验证不超卖（乐观锁/分布式锁）。
- 数据一致性：订单、支付、库存、物流四表最终一致，可用对账任务校验。
- 异常补偿：支付成功但发货失败，需重试/死信/人工介入。
- 金额：优惠券、运费、退款计算正确。

**四、技术选型**

- 框架：Pytest+Requests+Allure，或JUnit+RestAssured。
- 数据准备：工厂模式造数，测试后清理。
- 环境：Docker Compose起依赖，Testcontainers。
- CI：GitLab CI/Jenkins，每次提交跑单元+契约，每日跑全链路。

**五、通俗类比**

就像餐厅点菜：下单=点菜，支付=买单，出货=上菜。自动化测试要确保：点菜后厨房收到、买单后不重复做菜、多桌同时点同一道菜不会不够、上菜失败能补上。

用沙箱事件和虚拟时钟覆盖超时、重复与乱序。验签应基于原始请求体和支付平台规范，验签失败或金额、订单标识不匹配时不得推进状态。关单后才到达成功通知时，按规则对账、退款或转人工，不自动出货。拆单与部分退款需断言累计退款不超实付，库存、账本和发货副作用均不重复。

**常见追问**：支付平台已扣款但订单先超时关闭，怎样验证迟到通知不会造成重复发货或重复退款？

---

## 75. 线上 CI/CD 构建与制品发布流程应如何设计？

> 原题 ID：`q2598`

**高频程度**：★★★

**考察点**：从源码校验、构建、制品追溯到灰度发布和回滚。

**回答框架**：

线上构建流程通常指持续集成/持续交付（CI/CD）中的构建阶段，目标是把开发者的代码变更可靠、可重复地转化为可部署的制品；典型步骤：1）触发：Git push/PR合并后由Webhook触发流水线；2）环境准备：分配构建机或容器，拉取指定commit；3）依赖安装：如npm install、pip install、mvn dependency:resolve，常配合缓存加速；4）编译与打包：前端webpack/vite构建，后端编译成jar/war或二进制，产出制品；5）质量门禁：单元测试、lint、覆盖率、安全扫描

**参考回答**：

线上构建流程是把代码从提交到可运行产物的自动化流水线，核心是CI/CD：拉取代码→依赖安装→编译/打包→测试→镜像构建→推送仓库→部署上线。

线上构建流程通常指持续集成/持续交付（CI/CD）中的构建阶段，目标是把开发者的代码变更可靠、可重复地转化为可部署的制品。典型步骤：

- 1）触发：Git push/PR合并后由Webhook触发流水线；
- 2）环境准备：分配构建机或容器，拉取指定commit；
- 3）依赖安装：如npm install、pip install、mvn dependency:resolve，常配合缓存加速；
- 4）编译与打包：前端webpack/vite构建，后端编译成jar/war或二进制，产出制品；
- 5）质量门禁：单元测试、lint、覆盖率、安全扫描；
- 6）制品归档：上传到Nexus/Artifactory/S3或构建Docker镜像推送到镜像仓库；
- 7）部署：CD阶段将制品发布到测试/预发/生产，常用蓝绿、金丝雀、滚动更新。

通俗类比：像餐厅中央厨房，代码是食材，构建是洗切配菜并做成标准料理包，部署是把料理包送到各门店加热上桌。关键原则：构建一次，多处部署；环境一致性；可追溯（制品与commit绑定）；失败快速反馈。

按锁文件和固定工具链构建，使用多阶段镜像将构建依赖与运行环境分开。记录提交、镜像 digest 和测试结果，测试、预发、生产晋升同一不可变制品。环境差异通过运行时配置和密钥注入处理，回退指向已验证的旧 digest。

**常见追问**：怎样证明部署到生产的是预发环境已验收的同一制品？

---

## 76. cron、GitHub Actions 与 Temporal 定时任务有何差异？如何选型？

> 原题 ID：`q1641`

**高频程度**：★★★

**考察点**：从触发语义、失败重试、并发控制和持久化需求比较任务调度方式。

**回答框架**：

比较触发精度、持久化恢复、漏跑与重叠策略、幂等和运维成本。

**参考回答**：

1. cron 按本机时钟与表达式触发命令，适合简单单机任务。错过时间后的补跑、重试、互斥和告警通常需另行设计。
2. GitHub Actions 通过 schedule 触发默认分支上的工作流，适合仓库维护和轻量自动化。高负载时可能延迟，部分排队任务甚至会被丢弃，不适合严格准点任务。
3. Temporal Schedule 可配置重叠和补跑策略，Workflow 持久记录执行进度，Activity 负责外部副作用。重试并不保证外部操作恰好执行一次，仍要设计幂等与对账。

选型先明确时区、错过触发的容忍度、是否允许并发、任务持续时间和恢复要求。按业务周期生成幂等键，记录计划时间、实际开始时间、结果和重试次数，监控漏跑与积压。

**常见追问**：若任务比执行周期还长，哪些情况下应跳过、排队或替换上一轮任务？

---

## 77. 什么是Restful API？

> 原题 ID：`q2419`

**高频程度**：★★★

**考察点**：REST 的资源建模、统一接口、无状态请求与 HTTP 方法语义。

**回答框架**：

REST 约束、统一接口、资源表示、方法安全性与幂等性、响应缓存。

**参考回答**：

REST 是面向分布式超媒体系统的架构风格。客户端与服务端分离，每个请求包含服务端理解它所需的上下文。服务端可以持久化资源状态。响应要能明确其是否可缓存，系统可分层，按需代码是可选约束。

统一接口包括资源标识、通过表示操作资源、自描述消息和用超媒体引导后续状态转换。HTTP API 常用 URI 标识资源，用方法表达意图，用状态码和表示返回结果。

| HTTP 方法 | 安全 | 幂等 |
| --- | --- | --- |
| GET、HEAD、OPTIONS | 是 | 是 |
| PUT、DELETE | 否 | 是 |
| POST、PATCH | 否 | 默认不保证 |

安全指客户端请求的语义是只读。幂等指重复同一请求的预期效果与一次相同，响应可以不同。缓存性还要结合方法、状态码和 Cache-Control 等规则判断。ETag 可用于条件请求和重验证。

**常见追问**：第一次删除返回 204，第二次返回 404，为什么仍可符合幂等语义？

---

## 78. composer的autoloader怎么实现的？

> 原题 ID：`q3363`

**高频程度**：★★★

**考察点**：Composer 自动加载注册、命名空间映射和类文件定位。

**回答框架**：

收集 composer.json 规则，生成 PSR 与 classmap 映射，运行时注册 SPL 加载器并加载 files 中的文件。

**参考回答**：

Composer 的 autoloader 本质是一个「类名 → 文件路径」的映射器：安装时把 PSR-4/PSR-0/classmap/files 规则编译成静态数组写入 vendor/composer/autoload_*.php，运行时由 spl_autoload_register 注册的回调按优先级查表并 require 文件。

原理分三步：

1) 收集规则：composer.json 里的 autoload 段（psr-4、psr-0、classmap、files）以及所有依赖包的 autoload 段，在 composer install/dump-autoload 时被扫描汇总。
2) 生成映射：

- PSR-4：把「命名空间前缀 → 目录」写进 autoload_psr4.php，如 'App\\' => ['/src']。运行时把类名去掉前缀、把反斜杠换成目录分隔符、拼上 .php 去探测文件是否存在。
- PSR-0：类似但下划线也转成目录分隔符，且命名空间整体映射到目录，兼容老代码。
- classmap：直接扫描目录里所有 php 文件，用 tokenizer 解析出类/接口/trait 名，生成「类名 → 文件路径」的精确数组，查表 O(1)，无需探测。
- files：不按类名，运行时加载 `vendor/autoload.php` 时引入，无须等待类被引用，用于放全局函数。

3) 运行时加载：vendor/autoload.php 引入 autoload_real.php，ComposerAutoloaderInitXXX::getLoader() 创建 ClassLoader 实例，把上面几个数组 set 进去，然后 spl_autoload_register([$loader,'loadClass'], true, true) 注册（prepend=true 保证优先于其他 autoloader）。loadClass 的查找顺序是：classmap → PSR-4（含 fallback dirs）→ PSR-0 → 找不到就交给下一个 autoloader。 通俗类比：autoloader 就是图书馆的索引卡。PSR-4 是「按分类号规则去书架上找」，规则简单但每次要走到书架；classmap 是「提前把所有书的精确位置抄成一张表」，查得快但书一多表就大、新增书要重新抄；files 是「进门就先把几本常用工具书摊在桌上」。 适用场景：新项目用 PSR-4（规范、增量友好）；老项目/类名不规范用 classmap；全局函数用 files；生产环境可 composer dump-autoload -o 生成优化版 classmap 提升性能。

**常见追问**：使用权威 classmap 优化后，新加的类为什么可能加载不到？

---

## 79. 如果线上要求整个流程完全自动化，不依赖人工进行交付把关，如何保证系统可靠性？

> 原题 ID：`q3588`

**高频程度**：★★★

**考察点**：自动验收、分阶段发布、运行时监控和异常时停止或回滚的条件。

**回答框架**：

合并前自动检查质量，发布时按指标逐步放量，异常时自动暂停或在兼容条件下回滚，持续验证恢复能力。特别检查旧版本能否读取新数据。

**参考回答**：

用自动化质量门禁替代人工把关：以可观测性、自动化测试、渐进式发布、自动回滚和SLO驱动告警构成闭环，让机器做决策、人只处理异常。

人工把关的本质是‘在发布前发现风险并决定是否放行’。要做到无人化，就要把这件事拆成机器可执行的四个环节：

1) 事前预防（把问题挡在合并前）：CI 中跑单元测试、集成测试、契约测试、静态检查、依赖与镜像漏洞扫描、IaC 校验。用‘质量门禁’作为硬性条件，不达标直接阻断合并，等价于人工评审的‘不通过’。
2) 事中控制（把爆炸半径压到最小）：不要一次性全量。采用灰度/金丝雀发布，先 1% 流量，观察关键指标（错误率、P99 延迟、饱和度、业务转化）再逐步放量；配合特性开关（Feature Flag）做到‘发布’与‘上线’解耦，出问题秒级关掉，而不是回滚代码。
3) 事后自愈（机器自己判断好坏）：基于 SLO 定义错误预算，用自动化分析（如对比灰度组与基线组的指标差异）做发布决策；一旦越界自动回滚或自动降级。Kubernetes 的就绪探针控制流量资格，存活探针可触发容器重启，滚动更新控制版本替换。PDB 主要限制通过驱逐 API 发起的自愿中断，不能阻止节点崩溃或替代副本恢复；业务层则靠自动回滚脚本 + 告警联动。
4) 持续验证（假设系统一定会坏）：在有授权、隔离和明确中止条件的演练环境注入故障（杀 Pod、断网、延迟），验证自动恢复能力；定期演练回滚路径，确保回滚本身是可靠的。

通俗类比：人工把关像‘老师考前检查作业’；全自动化像‘飞机自动驾驶’——不是没有检查，而是把检查变成传感器 + 飞控规则 + 自动纠偏，人只在极端情况接管。关键前提是：可观测性足够好（否则机器没有判断依据）、回滚足够快（否则自动决策也没意义）、变更足够小（否则爆炸半径不可控）。

数据库和接口演进先兼容新旧版本，再迁移数据和切换读取，最后清理旧结构。自动回滚前确认旧版本仍能读取新数据，不能安全回退时应暂停发布并转入修复流程。

**常见追问**：应用已回滚而数据格式已经改变时，怎样避免扩大故障？

---

## 80. 拿到一个新的开发需求时，除了补充测试用例，还需要提前做哪些准备工作？

> 原题 ID：`q3649`

**高频程度**：★★★

**考察点**：在开发前确认需求边界、依赖契约、风险和验收标准。

**回答框架**：

对齐用户目标和验收标准，设计数据模型、接口与状态流转，评估兼容性和上下游影响，确认依赖、风险与排期，设计可观测性和回滚方案。

**参考回答**：

拿到新需求先做需求澄清与验收标准对齐、技术方案与影响面评估、依赖与风险识别、可观测性与回滚预案设计，测试用例只是其中一环。

核心思路是把'写代码'前移为'消除不确定性'。可以类比装修：先量房、确认需求、出图纸、算预算、定工期，再动工。具体准备工作分五块：

1) 需求澄清：和产品/业务确认目标用户、使用场景、边界条件、异常流程、非功能要求（性能、并发、数据量、安全合规）。用'验收标准（AC）'把模糊描述变成可验证条目，例如'接口 P99 < 200ms，支持 1000 QPS'。
2) 技术方案设计：确定数据模型、接口契约（API 入参出参、错误码）、状态流转、幂等与一致性策略；评估是复用现有模块还是新建服务，画出时序图/架构图，做方案评审。
3) 影响面与兼容性评估：梳理上下游调用方、数据库表变更（是否加字段、索引、迁移）、缓存 key、消息格式、配置项；判断是否需要灰度、双写、版本兼容。
4) 依赖与风险识别：确认第三方服务、其他团队排期、测试环境/数据准备、上线窗口；列出风险清单和应对方案（降级、开关、限流）。
5) 可观测性与运维准备：提前规划日志、指标、告警、链路追踪，设计回滚方案和 feature flag，明确上线检查清单。

最后才是测试用例补充，且测试用例应基于前面确定的验收标准来写，而不是凭空想。

**常见追问**：涉及存量大表字段变更或跨服务契约修改时，如何在开发前确定兼容、灰度和回退方案？

---

## 81. 数百个函数或任务需要执行时，如何按依赖关系并发调度？

> 原题 ID：`q2537`

**高频程度**：★★★

**考察点**：用依赖图组织就绪任务，限制并发并处理环和上游失败。

**回答框架**：

无依赖：可以并行/并发执行。CPU 密集型用多进程（Python 的 multiprocessing / ProcessPoolExecutor），IO 密集型用多线程或异步（asyncio / ThreadPoolExecutor）。有依赖：把函数和依赖关系建模成 DAG（有向无环图），用拓扑排序确定执行顺序，同一层的节点可以并发。类似 Airflow、Prefect、Dagster 的调度模型。用线程池/进程池/协程池控制并发度，避免几百个任务同时打满 CPU 或下游服务。用 asyncio.gather 或 TaskGroup 批量等待；用信号量（Semaphore）限流。对每个函数加超时、重试、异常捕获，单个失败不拖垮整体。收集每个函数的返回值/异常，用 Future 或 asyncio.Task 统一管理。

**参考回答**：

把几百个函数按依赖关系组织成 DAG，用并发/异步调度器批量执行，并做好错误隔离、超时与限流。

几百个函数不能简单 for 循环串行执行，否则总耗时是各函数耗时之和。核心思路分三层： 1) 先分类：这些函数之间有没有依赖？

- 无依赖：可以并行/并发执行。CPU 密集型用多进程（Python 的 multiprocessing / ProcessPoolExecutor），IO 密集型用多线程或异步（asyncio / ThreadPoolExecutor）。
- 有依赖：把函数和依赖关系建模成 DAG（有向无环图），用拓扑排序确定执行顺序，同一层的节点可以并发。类似 Airflow、Prefect、Dagster 的调度模型。 2) 调度与并发控制： - 用线程池/进程池/协程池控制并发度，避免几百个任务同时打满 CPU 或下游服务。 - 用 asyncio.gather 或 TaskGroup 批量等待；用信号量（Semaphore）限流。 - 对每个函数加超时、重试、异常捕获，单个失败不拖垮整体。 3) 结果与可观测性： - 收集每个函数的返回值/异常，用 Future 或 asyncio.Task 统一管理。 - 记录日志、耗时、失败原因，便于排查。 通俗类比：几百个函数像几百个快递包裹。如果彼此独立，就多开几条流水线同时送（并发）；如果有先后依赖（先打包再发货），就画一张流程图，按箭头顺序送，能并行的并行。 例子（Python）：
- 无依赖 IO：asyncio.gather(*[fetch(u) for u in urls])，配合 Semaphore(50) 限流。
- 无依赖 CPU：ProcessPoolExecutor(max_workers=os.cpu_count())，map 批量提交。
- 有依赖：用 networkx 建 DAG，拓扑排序后按层并发执行。

适用场景：数据管道、批量任务、爬虫、模型推理批处理、CI/CD 步骤编排。

若按层等待让长任务拖住其他分支，可维护各节点剩余入度。用 `graphlib.TopologicalSorter.prepare()` 检出环，按并发预算从就绪队列中提交任务。任务成功后标记 done，立即补入新就绪节点。失败时按策略取消下游、跳过受影响分支或重试，不能把失败误标为依赖已满足。`asyncio.gather(..., return_exceptions=True)` 可以收集每项异常，调用方仍须逐项判断。

**常见追问**：一条分支失败而其他分支可以继续时，如何避免下游误执行或调度器一直等待？

---

## 82. 你在项目里怎么给接口响应建模？

> 原题 ID：`q1870`

**高频程度**：★★★

**考察点**：考察接口设计的工程规范性：统一信封结构、DTO 分层、错误码体系与序列化兼容策略。

**回答框架**：

四层分别是协议信封、业务 DTO、错误语义和序列化兼容。实现上再说明统一异常处理与响应包装的例外。

**参考回答**：

我一般把接口响应建模分成四层。第一层是协议信封层，团队约定的普通 JSON 接口返回 code、message、data、requestId、timestamp。这里的 code 是业务错误码而不是 HTTP 状态码，message 面向调用方，data 是泛型负载，requestId 用于链路追踪。

这样前端只需要写一次拦截器，网关和日志也能统一解析。第二层是业务数据层，data 里放明确的 DTO，而不是 Map 或者数据库 Entity，DTO 只暴露契约需要的字段，避免数据库字段泄漏和循环引用。分页统一成 list、total、page、pageSize 的结构，列表接口不返回裸数组，方便后续加分页元信息而不破坏兼容。

第三层是错误建模，我定义 ErrorCode 枚举，比如 USER_NOT_FOUND 对应 10001，每个错误码绑定 HTTP 状态码、默认文案、是否可重试、是否告警。业务异常抛 BizException，全局异常处理器统一转成信封，参数校验异常、鉴权异常、限流异常、系统异常分别映射到不同的 code 段，避免前端靠 message 字符串来判断错误类型。

第四层是序列化和兼容，用 Jackson 统一 null 策略和时间格式，Long 类型对外转成 String 防止 JS 精度丢失，对外接口加版本字段，新增字段默认兼容、删除或改语义走新版本。落地方式上，我用 Spring 的 ResponseBodyAdvice 自动包装成功响应，用 @RestControllerAdvice 处理异常，Controller 只返回 DTO，不手动拼信封，这样协议变更集中在一处。

复盘有两点：早期我们直接返回 Entity，导致字段泄漏和前端字段耦合，后来改成 DTO 加 MapStruct 映射，接口变更成本明显下降；另一个坑是全都返回 HTTP 200，导致监控无法按状态码告警，后来约定传输、鉴权、限流用真实 HTTP 状态码，仅在内部 BFF 契约明确时才把某些业务结果放在 200 响应的业务 code 中，监控同时看两者。公开接口应按 HTTP 语义表达客户端和服务端错误，文件、事件流和 204 响应也不适合强制包装。

**常见追问**：ResponseBodyAdvice 对 String 返回值和已包装响应要注意什么？

---

## 83. 数据、缓存或索引有哪些更新策略？如何根据约束选择？

> 原题 ID：`q2686`

**高频程度**：★★★

**考察点**：结合时效性、一致性、更新开销与失败恢复选择刷新策略。

**回答框架**：

区分全量与增量、实时与批处理、写时与读时更新，再按一致性和故障恢复要求选择缓存、索引同步和删除策略。

**参考回答**：

更新策略指在数据/模型/缓存/索引等对象发生变化时，如何决定“何时、以什么粒度、用什么方式”把变化同步到目标系统；核心权衡是一致性、延迟、吞吐与成本。

“更新策略”在不同后端/AI场景下含义不同，但本质都是：当源数据变化后，目标副本如何跟上。常见策略可归纳为几类：

1) 全量更新：每次重新计算/覆盖全部数据。优点是实现简单、状态干净；缺点是慢、贵、对源系统压力大。适合数据量小、变化频繁但可重算、或离线批处理场景。类比：每天把整本账本重新抄一遍。
2) 增量更新：只处理变化部分。又分：

- 基于时间戳/水位线：只拉取 last_update > 上次水位的数据。实现简单，但依赖源表有可靠更新时间，且删除、乱序、时钟漂移会漏数据。
- 基于 CDC（Change Data Capture）：订阅 binlog/WAL/oplog，把 insert/update/delete 作为事件流。实时性好、能捕获删除，但需要处理顺序、幂等、重复消费。
- 基于 diff：对比新旧快照，只同步差异。适合无 CDC 的外部数据源，但计算 diff 本身有成本。

3) 实时更新 vs 微批 vs 定时批：实时用流处理（Flink/Kafka Streams）逐条或小窗口更新；微批按秒/分钟攒批；定时批按小时/天跑。实时延迟低但复杂度和成本高，批处理简单但延迟大。

4) 写时更新 vs 读时更新：写时更新在数据变更时立刻同步目标（如缓存双写、物化视图），读时更新在查询时按需回源或懒加载。同一事务维护的派生数据可随提交一起可见。应用跨存储双写仍可能部分失败或乱序，需要可靠事件、幂等重试和对账，不能承诺强一致；读时简单但可能读到旧数据、首查慢。

5) 缓存更新策略：Cache Aside（先更库再删缓存）、Write Through、Write Behind、Refresh Ahead。核心是避免脏读和缓存击穿，例如提交数据库后失效缓存。延迟再删可降低并发读回填旧值的概率，但无法覆盖任意长的在途请求。必要时增加版本校验、可靠失效事件和过期兜底。

6) AI/RAG 场景：知识库更新策略包括全量重建索引、增量 upsert、按文档版本/时间戳更新、软删除+重建、以及 embedding 模型变更时全量重算。关键是要保证向量索引与原文、元数据一致，并处理删除和更新导致的旧向量残留。

选择策略时看四个维度：一致性要求（强/最终）、延迟要求（秒/分/天）、数据量级与变化率、以及实现与运维成本。没有银弹，通常是混合：热数据实时增量，冷数据定时全量，删除用 CDC 或软删标记。

**常见追问**：数据库更新后缓存删除失败，如何避免旧值长期存在？

---

## 84. 为什么大数据集或资源通常不应一次性全量加载？

> 原题 ID：`q2933`

**高频程度**：★★★

**考察点**：从峰值内存、首批延迟和吞吐量解释流式处理与按需加载。

**回答框架**：

分页/游标：列表页只取当前页，用 limit/offset 或 cursor 翻页。懒加载/按需加载：进入详情或滚动到可视区域再请求。流式/分批：大文件、大结果集用 stream、chunk、batch 处理，边读边算。缓存/预取：热点数据放 Redis，冷数据按需回源。向量检索场景：RAG 不把全库 embedding 塞进上下文，而是先召回 top-k 再喂给 LLM。

**参考回答**：

因为全量加载会一次性占用大量内存、拉长首屏/启动时间并放大 I/O 与网络开销，而按需/分页/流式加载能把成本摊到真正需要的数据上。

“不一次性全量加载”本质是资源与需求的匹配问题。可以类比自助餐：如果一进门就把整桌菜都端到自己面前，桌子放不下（内存爆）、上菜慢（延迟高）、很多菜最后倒掉（浪费）。 原理上主要有四点：

1) 内存/显存约束：全量数据常驻会触发 OOM、GC 压力大，甚至挤占其他服务。
2) 时间成本：加载 N 条数据的时间通常随 N 线性增长，首屏/启动被拖慢，用户体验差。
3) I/O 与网络：数据库全表扫描、磁盘顺序读、网络传输都会放大，且可能拖垮下游。
4) 命中率低：用户往往只访问一小部分数据（如最近 20 条、当前页），全量加载的绝大部分是无效成本。

适用场景与替代方案：

- 分页/游标：列表页只取当前页，用 limit/offset 或 cursor 翻页。大表深分页可用支持索引的键集分页，通过排序键与唯一 ID 共同定位下一页，避免大偏移扫描。
- 懒加载/按需加载：进入详情或滚动到可视区域再请求。
- 流式/分批：大文件、大结果集用 stream、chunk、batch 处理，边读边算。
- 缓存/预取：热点数据放 Redis，冷数据按需回源。
- 向量检索场景：RAG 不把全库 embedding 塞进上下文，而是先召回 top-k 再喂给 LLM。

例子：一个 100 万行的用户表，若一次性 select * 加载到内存，可能几百 MB 到 GB 级，接口 P99 飙升；改成每页 20 条 + 索引，通常能缩小单次读取量，具体耗时取决于行宽、索引和执行计划。

**常见追问**：若排序字段有重复值，游标应保存什么信息才能减少漏读和重复？

---

## 85. 为什么工程师需要理解端到端机器学习系统的完整链路？

> 原题 ID：`q3094`

**高频程度**：★★★

**考察点**：从数据到部署贯通质量评估、性能定位和反馈更新。

**回答框架**：

沟通协作：不同角色（数据工程师、算法工程师、后端工程师、产品经理）需要统一语言，理解彼此的工作边界与依赖。问题定位：线上效果下降可能源于数据漂移、特征bug、模型过时或服务异常，只有了解全链路才能快速排查。优化整体：局部最优不等于全局最优，例如模型A离线指标高但推理慢，可能拖累线上吞吐，需权衡。

**参考回答**：

端到端ML系统涵盖从数据到部署的完整流程，理解它有助于沟通协作、定位问题、优化整体性能。

端到端机器学习系统是指从数据收集、特征工程、模型训练、评估、部署到线上监控与迭代的完整闭环。它强调各环节的衔接与整体性，而非孤立地看待模型。 为什么重要？

1. 沟通协作：不同角色（数据工程师、算法工程师、后端工程师、产品经理）需要统一语言，理解彼此的工作边界与依赖。
2. 问题定位：线上效果下降可能源于数据漂移、特征bug、模型过时或服务异常，只有了解全链路才能快速排查。
3. 优化整体：局部最优不等于全局最优，例如模型A离线指标高但推理慢，可能拖累线上吞吐，需权衡。

通俗类比：做菜。数据是食材，特征工程是切配，模型是烹饪方法，评估是尝味，部署是上菜，监控是顾客反馈。只懂炒菜不懂食材和上菜，很难成为好厨师。

适用场景：任何涉及ML落地的项目，尤其是跨团队协作、系统复杂度高、需要持续迭代的场景。

例如离线指标良好而线上效果差，应对照同一请求的训练与服务特征，检查窗口、缺失值和版本。若离线精度提高但接口转化下降，应把排队、预处理与推理时延纳入分析。若结果突然漂移，还要对齐模型、分词器和索引版本，按数据切片验证。

**常见追问**：怎样用同一批请求区分特征处理偏差与模型版本回归？

---

## 86. 如何用受控实验验证 AI 生成代码，并记录其典型问题？

> 原题 ID：`q3154`

**高频程度**：★★★

**考察点**：把代码生成实验与生产验收分开，控制权限、比较基线和缺陷记录。

**回答框架**：

把代码生成实验与生产验收分开，控制权限、比较基线和缺陷记录。

**参考回答**：

目标是比较模型在相同任务上的表现。先固定需求、版本、依赖、评测用例、指标和重复次数，保留独立参考实现或可验证的期望结果。

1. 生成后先做静态检查，核对依赖、文件访问、网络、权限和资源开销。对行为不明的内容不直接执行。

2. 在无真实凭据、无生产数据的隔离环境中准备合成输入，限制网络、文件、进程、内存和执行时间。

3. 按统一步骤编译、运行同一批功能、错误处理、边界和资源用例。记录原始结果后再做人工修复，分别统计首次通过与修复后通过。

4. 缺陷记录包含任务编号、模型版本、输入、最小复现、预期与实际、影响范围、根因、修改和回归用例。按虚构接口、遗漏条件、并发、资源释放和错误传播等分类。

5. 汇总正确率、重复稳定性和人工修复成本，报告不确定性。实验通过后若要进入产品，还需按项目流程完成独立评审和集成验证。

**常见追问**：为什么测试也由同一模型生成时，结果可能系统性高估代码质量？

---

## 87. AI 辅助生成的脚本应如何验收，才能保证结果可信？

> 原题 ID：`q3473`

**高频程度**：★★★

**考察点**：用独立样本、结果对照、边界条件和可重复执行验证脚本。

**回答框架**：

验收AI辅助生成的脚本，核心是建立‘不信任但验证’的流程；首先，人工审查脚本逻辑：检查输入输出、边界条件、错误处理、依赖库版本、是否有硬编码敏感信息；其次，在隔离环境（如Docker容器、虚拟机）中执行，避免影响生产；然后，设计验证用例：包括正常输入、异常输入、空输入、大数据量，对比预期输出；对于数据处理脚本，可抽样人工核对；对于自动化任务，可先在小范围试运行

**参考回答**：

AI生成的脚本必须经过人工审查、沙箱执行、结果验证和持续监控，不能直接信任。

验收AI辅助生成的脚本，核心是建立‘不信任但验证’的流程。首先，人工审查脚本逻辑：检查输入输出、边界条件、错误处理、依赖库版本、是否有硬编码敏感信息。其次，在隔离环境（如Docker容器、虚拟机）中执行，避免影响生产。然后，设计验证用例：包括正常输入、异常输入、空输入、大数据量，对比预期输出。

对于数据处理脚本，可抽样人工核对；对于自动化任务，可先在小范围试运行。

最后，将脚本纳入版本控制，记录生成提示词和修改历史，并设置监控告警。类比：AI生成的脚本就像实习生写的代码，必须经过代码评审和测试才能上线。

**常见追问**：脚本会修改线上数据，如何用隔离副本和 dry-run 验证修改范围、幂等性及回滚办法？

---

## 88. Demo、原型和经过生产验证的系统有什么区别？

> 原题 ID：`q3600`

**高频程度**：★★★

**考察点**：从功能验证、负载、异常恢复和持续运维区分项目成熟度。

**回答框架**：

区分可行性、假设验证与持续运行，给出各阶段能提供的证据。

**参考回答**：

三者对应的证据不同。

1. Demo 展示技术可行性。可以选择理想输入，跑通主要流程，例如用几条准备好的样例演示问答。
2. 原型用于验证关键假设，例如检索能否覆盖真实问题，用户是否理解引用。可用代表性数据和有限试用验证，MVP 还会关注最小可用价值与真实反馈。
3. 生产验证需要真实运行记录。说明用户范围、观察周期、流量与数据分布、成功率和尾延迟，还要能解释权限、监控、异常处置、成本与回退。

以 Agent 为例，能调用一次工具仅证明接口可用。试点要验证任务完成率和用户体验，持续上线还需处理重复调用、超时、模型变更、审计和人工接管。如果只有离线压测，应明确适用环境及尚未覆盖的风险。

**常见追问**：一个已在部门小范围试用的原型，距离扩大生产流量还要验证哪些风险？

---

## 89. 逻辑特征存储如何同时服务离线训练与在线推理？

> 原题 ID：`q3097`

**高频程度**：★★

**考察点**：用版本化特征定义连接离线时间点关联与在线低延迟读取。

**回答框架**：

用版本化特征定义连接离线时间点关联与在线低延迟读取。

**参考回答**：

统一定义实体键、事件时间、可用时间、特征变换、类型、版本、有效期和默认值。逻辑定义可以共用，离线和在线存储按访问模式分别优化。

离线训练按样本的实体和预测时刻做 point-in-time join。只取该时点已经可用、事件时间不晚于样本且在有效期内的记录，按规则选最近版本。处理迟到数据、回填与修正时还要核实当时是否真实可见，防止未来信息泄漏。

在线服务通常把预计算结果物化到低延迟键值存储，按实体批量读取最新可用值。实时特征用一致的变换定义补算。缓存、超时、降级与缺失值需明确契约。监控特征鲜度、缺失率、读取延迟及同一时点线上线下的一致性。

在 RAG 中可复用版本管理思想，记录文档快照、分块、嵌入模型和索引版本。离线按相应快照评测召回，线上按权限和查询向量检索。向量相似搜索和按实体键读取结构化特征是不同的访问路径。

**常见追问**：迟到数据的事件时间早于样本时间，为何仍可能造成训练泄漏？

---

## 90. Elasticsearch 与 MySQL 做全文检索时，各自的优势和边界是什么？

> 原题 ID：`q3401`

**高频程度**：★★★★

**考察点**：在同一检索任务下比较数据库全文索引与独立搜索系统的收益和代价。

**回答框架**：

在同一检索任务下比较数据库全文索引与独立搜索系统的收益和代价。

**参考回答**：

MySQL 可以用 FULLTEXT 索引和 MATCH ... AGAINST 做全文检索。支持自然语言和布尔模式等，分词器、停用词、最短词长与语言会影响效果。它适合数据已经在关系库、查询与事务数据关联紧密、检索需求较简单的场景。带前导通配符的 LIKE 与全文索引的语义和执行路径不同。

Elasticsearch 基于倒排索引，适合多字段分析器、相关度排序、同义词、聚合、分片扩展和高负载搜索。索引刷新带来近实时可见性，还要承担数据同步、映射演进、重建与集群运维。

若 MySQL 是事实源，可通过变更日志同步到 ES，按主键与版本处理幂等、删除及乱序，周期对账。强一致读走事实源。选择时以真实查询集比较相关度、写入到可检索的延迟、尾延迟、可用性和总成本。

**常见追问**：为什么启用数据库全文索引后仍可能需要独立搜索引擎？

**核验资料**：[MySQL full-text search](https://dev.mysql.com/doc/refman/8.4/en/fulltext-natural-language.html)；[MySQL ngram parser](https://dev.mysql.com/doc/refman/8.4/en/fulltext-search-ngram.html)

---

## 91. PostGIS 提供哪些空间数据类型、索引和行业标准能力？

> 原题 ID：`q1985`

**高频程度**：★★★

**考察点**：按坐标系和度量语义选空间类型，保证查询表达式与空间索引匹配。

**回答框架**：

按坐标系和度量语义选空间类型，保证查询表达式与空间索引匹配。

**参考回答**：

PostGIS 为 PostgreSQL 扩展空间类型、运算与索引能力。geometry 通常按平面坐标计算，距离单位取决于坐标参考系。geography 用于地理坐标上的地球表面距离等计算，常见距离接口以米为单位。两者支持的函数、精度假设和性能有所不同。

常用对象包括点、线、面、多几何和集合。PostGIS 支持 OGC Simple Features 及多种 SQL/MM 空间能力，可读写 WKT、WKB、GeoJSON 等。栅格和拓扑可由 postgis_raster、postgis_topology 等扩展提供。H3 通常来自另外的扩展或工具。

假设 places.geog 列为 geography(Point,4326)，以下以同一类型的 GiST 索引查给定经纬度 1000 米范围内的地点。

```sql
CREATE INDEX places_geog_gist ON places USING gist (geog);
SELECT id FROM places
WHERE ST_DWithin(geog,
  ST_SetSRID(ST_MakePoint(116.4, 39.9), 4326)::geography, 1000);
```

ST_SetSRID 指明原有坐标的参考系，真正转换坐标需 ST_Transform。若表中是 geometry 而查询临时转 geography，普通 geometry 索引未必匹配，需要合适的表达式索引或统一存储类型。用执行计划检查是否命中索引。

**常见追问**：为什么对经纬度 geometry 直接使用距离阈值 1000 可能得到完全错误的范围？

---

## 92. 构建 Docker 容器镜像时，如何控制和减小镜像体积，避免尺寸膨胀过大？

> 原题 ID：`q6851`

**高频程度**：★★★

**考察点**：Docker 镜像分层存储机制下，通过多阶段构建、精简基础镜像、合并清理层与 .dockerignore 压减镜像体积的工程实践。

**回答框架**：

1) 核心结论：镜像体积由每层增量之和决定，瘦身核心是“只留运行时必需品 + 消除历史层残留”；2) 关键手段：多阶段构建、轻量 Base 镜像、单 RUN 清理缓存、.dockerignore；3) 高阶优化：BuildKit 缓存挂载、分层复用与工具诊断；4) 工程权衡：瘦身与排障便利性。

**参考回答**：

**回答：**

Docker 镜像采用**只读层叠加（UnionFS）**机制，在后续 `RUN` 层中执行 `rm` 删除前一层的文件并不会减小镜像体积，只会写入一个“遮罩（Whiteout）”标记。

因此控制镜像体积的核心原则是：**用多阶段构建彻底剥离编译工具链与源码、选用极简运行时基础镜像、在同一个 `RUN` 指令内完成安装与缓存清理，并通过 `.dockerignore` 阻断无关上下文打入镜像**。

**详细展开：**

1. **多阶段构建（Multi-Stage Build，收益最大）：**
   - 在 `builder` 阶段使用包含完整 `gcc/go/maven/cuda-devel` 的大镜像编译产物；在最终 `runtime` 阶段仅通过 `COPY --from=builder` 拷贝编译好的二进制或静态产物。对于 Go/C++ 服务，镜像可从 1.5GB 骤降至 20MB~50MB。
2. **精选极简基础镜像（Base Image）：**
   - 按需选择 `scratch`（纯静态编译二进制）、`distroless`（默认变体通常无 shell。static 适合无 libc 动态依赖的程序，base 提供 glibc 等基础库，cc 还包含 C++ 运行库，需按目标架构和实际动态依赖核对）、`alpine`（基于 musl libc，约 5MB）或 `debian-slim`（约 70MB，兼容性最好）。
   - AI 推理场景下，严禁在线上部署直接使用 `nvidia/cuda:devel`（含 nvcc 与头文件，>5GB），应切换为 `nvidia/cuda:runtime` 或 `base` 镜像。
3. **同层清理与减少冗余层：**
   - 将 `apt-get update && apt-get install -y --no-install-recommends ... && rm -rf /var/lib/apt/lists/*` 合并在**同一个 `RUN` 层**中执行，避免包索引缓存残留在中间层。
   - Python/Node 场景使用 `pip install --no-cache-dir` 或结合 BuildKit 的 **`RUN --mount=type=cache,target=/root/.cache/pip`**，既享受构建缓存加速，又完全不把缓存写入最终镜像层。
4. **严格配置 `.dockerignore` 与优化层顺序：**
   - 排除 `.git`、`node_modules`、`__pycache__`、本地日志和模型权重测试文件，避免 `COPY . .` 误打入大体积垃圾文件。
   - 遵循“**低频变动在下、高频变动在上**”原则（先 `COPY requirements.txt` 安装依赖，再 `COPY` 业务代码），最大化复用公共层，减少集群拉取和存储的总增量体积。

**加分项：**

- 排查镜像膨胀时可使用 **`dive`** 工具逐层透视每条指令新增/修改的文件及空间浪费率（Wasted Space），快速定位是谁不小心把几百 MB 的 `.whl` 或 debug 符号表留在了中间层。
- C++/Go 二进制可在构建阶段执行 `strip` 剥离调试符号（Go 用 `-ldflags="-s -w"`），或将大体积模型权重通过外部对象存储/PVC/只读镜像卷挂载，而非硬编码进应用镜像。

> **⚠️ 雷区：** ① 生产环境盲目用 `alpine` 跑 Python/C++ 算子库常踩大坑——Alpine 使用 `musl libc` 而非 `glibc`，会导致 PyPI 预编译 `manylinux` wheel 失效、被迫源码编译，甚至出现 DNS 解析和多线程栈溢出（musl 默认线程栈极小）问题，AI/C++ 场景优先选 `debian-slim` 或 `ubuntu`；② 不要在 `RUN` 层里对已存在的大文件执行 `chmod -R` 或 `chown -R`，这可能触发 copy-up 并让文件出现在新层。额外占用依赖存储实现与构建器，可优先在 COPY 时设置权限，再检查各层实际体积。

**常见追问**：在 OverlayFS 下为什么对已有大文件执行 chown/chmod 会导致镜像体积翻倍？BuildKit 中有什么新语法可以避免这种 Copy-up 开销？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6b10f102000000000b03a07f)

---

## 93. Docker 容器与传统虚拟机（VM）的核心区别是什么？Kubernetes（K8s）包含哪些核心组件及各自职责？

> 原题 ID：`q6852`

**高频程度**：★★★

**考察点**：Docker 容器（OS 级进程隔离）与虚拟机（硬件级 Hypervisor 虚拟化）的本质差异，以及 K8s 控制面与数据面核心组件职责。

**回答框架**：

1) 核心结论：容器共享宿主机内核做进程级隔离，VM 虚拟整套硬件与独立 OS；2) Docker vs VM 四维对比：架构、启动速度、资源开销与隔离性；3) K8s 控制面五大组件职责；4) K8s 节点侧三大组件与协作闭环。

**参考回答**：

**回答：**

Docker 容器与传统虚拟机（VM）的本质区别在于**虚拟化发生的层级不同**：VM 通过 Hypervisor 在硬件层虚拟出完整物理机并运行独立的 Guest OS 内核，隔离性强但资源重、启动慢；容器则直接复用宿主机 Linux 内核，借助 **Namespace（视图隔离）、Cgroups（资源配额）及 capabilities、seccomp 等权限和系统调用限制** 实现轻量级进程隔离，可减少独立操作系统的开销。OverlayFS 主要提供镜像分层和写时复制。

而 **Kubernetes（K8s）** 是管理大规模容器集群的编排操作系统，由**控制面（Control Plane）**和**工作节点（Worker Node）**两大平面协同工作。

**详细展开：**

**一、Docker 容器 vs 传统虚拟机核心对比：**
1. **架构与内核：** VM 运行独立内核（Guest OS），需经过 Hypervisor（KVM/Xen）指令翻译或硬件辅助虚拟化（Intel VT-x）；容器本质上是宿主机上的一个受限普通进程，所有系统调用直接由宿主机内核处理。
2. **性能与密度：** VM 存在独立 OS 内存占用与虚拟 I/O 损耗，容器通常具有较低的启动和常驻开销，实际密度取决于负载与资源配额。
3. **安全隔离强度：** VM 隔离边界在硬件/Hypervisor 层，极难逃逸；容器共享内核，一旦宿主机内核存在高危提权漏洞可能发生容器逃逸（多租户强隔离场景因此衍生出 Kata Containers / Firecracker 等微虚拟机方案）。

**二、Kubernetes 核心组件及职责：**
- **控制面（Control Plane）：**
  1. **`kube-apiserver`：** 集群唯一入口与状态中枢，提供 RESTful API，负责认证鉴权（RBAC）、准入控制（Admission）以及读写 etcd，所有其他组件均只与它通信。
  2. **`etcd`：** 基于 Raft 的分布式强一致 KV 存储，持久化保存集群的全部声明式期望状态与元数据。
  3. **`kube-scheduler`：** 监听未绑定节点的 Pod，经由 **过滤（Filter/Predicates）→ 打分（Score/Priorities）→ 绑定（Bind）** 调度管线（含亲和性、污点容忍、GPU 拓扑感知），为 Pod 选择最优宿主机。
  4. **`kube-controller-manager`：** 运行众多控制循环（Deployment、ReplicaSet、Node、Job 等 Controller），通过 List-Watch 持续比对“期望状态 vs 实际状态”并执行调谐（Reconcile）。
  5. **`cloud-controller-manager`：** 对接底层云厂商 API，解耦负载均衡（LB）、节点生命周期与云盘挂载。
- **工作节点（Worker Node）：**
  1. **`kubelet`：** 节点大管家，监听分配到本机的 PodSpec，通过 **CRI** 调用容器运行时（containerd）启停容器，通过 **CNI** 配网络、**CSI** 挂存储，并执行探针健康检查与状态上报。
  2. **`kube-proxy`：** 监听 Service 与 EndpointSlice 变更，在宿主机维护 `iptables`、`IPVS` 或由 eBPF（如 Cilium）接管，实现 ClusterIP/NodePort 的四层负载均衡与转发。
  3. **容器运行时（Container Runtime，如 `containerd`）：** 负责镜像拉取解压以及调用底层 OCI 运行时（`runc`）真正创建并管理容器进程。

**加分项：**

- K8s 组件间采用基于 **List-Watch + Informer 本地缓存 + 边缘/水平触发（Level-Triggered）** 的异步事件驱动架构，而非紧耦合 RPC 同步调用，这使得即便某个 Controller 短暂重启，也能基于 etcd 中的最终期望状态自愈收敛。
- 在 AI 集群中，容器虽共享内核但 GPU 仍需配合 **NVIDIA Device Plugin / DRA（Dynamic Resource Allocation）** 和拓扑管理器（Topology Manager）评估设备分配和 NUMA 对齐。是否能满足 NVLink 或 PCIe 拓扑要求，还取决于设备插件、硬件和调度策略。

> **⚠️ 雷区：** 切勿把 Docker 等同于“轻量级虚拟机”，容器里并没有独立操作系统内核；另外 K8s 自 1.24 起已彻底移除内置 `dockershim`，现代 K8s 节点直接通过 CRI 对接 `containerd` 或 `CRI-O`，面试时不要再说“kubelet 直接调用 Docker Engine”。

**常见追问**：K8s 为什么要在 1.24 版本移除 dockershim，直接通过 CRI 对接 containerd 后整个容器创建调用链精简了哪几层？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6b0f9f760000000024003f30)

---

## 94. 容器镜像分层的原理是什么？containerd 在容器运行时架构中起什么作用？

> 原题 ID：`q6853`

**高频程度**：★★★

**考察点**：容器镜像联合挂载（OverlayFS）与写时复制（CoW）原理，以及 containerd 在 K8s CRI 到 OCI 容器生命周期中的承上启下作用。

**回答框架**：

1) 核心结论：镜像分层通过内容寻址的只读层 + 顶层读写层实现复用与 CoW，containerd 是承接 K8s CRI 与底层 OCI 运行时的工业级守护进程；2) 镜像分层与 OverlayFS 视图合并机制；3) containerd 的核心职责与架构分层（CRI -> containerd -> shim -> runc）；4) shim 的关键价值。

**参考回答**：

**回答：**

容器镜像分层基于**联合文件系统（UnionFS，现代 Linux 默认 OverlayFS）**实现：镜像由多层只读层（LowerDir，按内容 SHA256 哈希寻址）堆叠而成，容器启动时仅在最顶部挂载一个极轻量的可写层（UpperDir），通过**写时复制（Copy-on-Write, CoW）**实现多个容器秒级共享底层镜像且互不干扰。

而 **`containerd`** 是 CNCF 毕业的行业标准高层容器运行时，在云原生架构中负责**镜像管理、快照存储、CRI 接口适配及容器全生命周期编排**，向下调用 `runc` 创建隔离进程。

**详细展开：**

**一、容器镜像分层与 OverlayFS 原理：**
1. **内容寻址与分层复用：** Dockerfile 中每条变更文件系统的指令（`RUN`/`COPY`/`ADD`）生成一个不可变的只读层，并用其内容的 SHA256 Digest 标识。宿主机上多个镜像只要共享相同的底层（如同一个 Ubuntu/CUDA 基础层），磁盘和内存中只存一份，极大节省拉取带宽与磁盘空间。
2. **OverlayFS 四目录视图合并：**
   - **`LowerDir`：** 镜像的所有只读层叠加（支持多层）。
   - **`UpperDir`：** 当前容器专属的读写层，初始为空。
   - **`MergedDir`：** 合并呈现给容器内部进程的统一根目录视图（`UpperDir` 覆盖 `LowerDir` 同名文件）。
   - **`WorkDir`：** 内核用于保证原子操作（如 rename）的内部工作目录。
3. **写时复制（CoW）与删除遮罩（Whiteout）：**
   - **读文件：** 先查 UpperDir，未命中则逐层向下查 LowerDir。
   - **改文件：** 若文件在 LowerDir，内核触发 **Copy-up** 将其完整拷贝到 UpperDir 后再修改，原始只读层毫发无损。
   - **删文件：** 在 UpperDir 创建一个特殊的字符设备文件（0/0 主次设备号，即 Whiteout 文件）遮盖下层文件，使 MergedDir 中“看不见”它。

**二、containerd 在容器运行时架构中的核心作用：**
完整调用链为：**`kubelet` --(gRPC/CRI)--> `containerd` --> `containerd-shim-runc-v2` --> `runc` (OCI) --> 容器进程**。
1. **承上（CRI 适配与集群解耦）：** 内置 CRI 插件直接响应 `kubelet` 的 PodSandbox 创建、容器启停、日志与指标采集请求，去掉了早期 `dockershim -> dockerd` 的冗余转发。
2. **居中（镜像、快照与命名空间管理）：** 负责镜像拉取/解压、基于 Snapshotter 插件管理 OverlayFS 挂载、容器网络/存储准备以及按命名空间（如 `k8s.io`）隔离不同上层调用方。
3. **启下（通过 `shim` 托管 `runc`）：** `runc` 仅是一次性 CLI 工具，配置好 Namespace/Cgroups 并 `exec` 启动业务进程后即退出；`containerd` 为每个 Pod/容器拉起轻量的 **`containerd-shim`** 进程作为容器的父进程，接管 stdio 流、监听退出码并上报。这使得 **`containerd` 本身升级或重启时，宿主机上所有运行中的容器完全不会中断**。

**加分项：**

- 针对大模型推理镜像动辄 10GB~30GB、拉取耗时长的痛点，业界基于 containerd 的 **Remote Snapshotter** 接口衍生出 **Nydus / eStargz / SOCI** 等按需懒加载（Lazy Pulling）方案，容器无需等待整包下载解压即可秒级启动，仅在缺页访问具体文件块时按需从远端拉取。

> **⚠️ 雷区：** 切勿混淆“高层运行时（containerd / CRI-O）”与“底层 OCI 运行时（runc / kata-runtime / gVisor）”——containerd 本身并不直接执行 `clone()`/`unshare()` 创建容器，而是把 OCI Bundle 交给 `runc` 去落地；另外不要在容器可写层（UpperDir）频繁修改大体积数据库文件，Copy-up 带来的 I/O 放大极严重，应挂载 Volume 绕过 OverlayFS。

**常见追问**：如果 containerd 进程意外崩溃重启，正在运行的业务容器会跟着退出吗？请结合 containerd-shim 的进程树关系解释原因？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6b0a6326000000002b026ed4)

---

## 95. Kubernetes 集群中 Pod 之间网络不通时应该如何排查？

> 原题 ID：`q6854`

**高频程度**：★★★

**考察点**：Kubernetes Pod 跨节点/同节点网络不通的分层排障方法论（Pod 状态、DNS/Service、CNI 路由/策略、宿主机内核与抓包定位）。

**回答框架**：

1) 核心结论：按“控制面配置 -> 节点内网络栈 -> 跨节点 CNI 隧道/路由 -> 防火墙与安全策略”自顶向下逐层二分定位；2) 五步标准化排查链路：Pod/IP 确认、DNS/Service 校验、NetworkPolicy/iptables 检查、同节点 vs 跨节点二分、tcpdump 沿链路抓包；3) 典型根因归类；4) 生产排障工具箱。

**参考回答**：

**回答：**

排查 K8s 中 Pod 间网络不通，最忌盲目乱试，应采用**自顶向下 + 分段二分**的方法论：先区分是**域名/Service 解析失败**还是 **Pod IP 直连不通**，再区分是**同节点不通**还是**跨节点不通**，最后沿着数据包转发路径（`Pod eth0 -> veth -> 宿主机协议栈/网桥/路由 -> CNI 隧道/物理网卡 -> 对端节点`）用 `tcpdump` 逐跳抓包，精准锁定丢包点。

**详细展开：**

**第一步：确认基础状态与服务监听（排除应用自身问题）**
- 检查源/目标 Pod 是否 `Running` 且 `Ready`，查看 `kubectl get pod -o wide` 确认 Pod IP 与所在 Node。
- 进入目标 Pod（或使用 `kubectl debug` 挂载临时排障容器，解决 distroless 无工具问题），用 `ss -tlnp` 确认进程是否监听在 `0.0.0.0:port`（而非 `127.0.0.1`），先在目标 Pod 内 `curl localhost:port` 验证服务本身健康。

**第二步：剥离 DNS 与 Service 转发干扰（二分关键点）**
- 在源 Pod 内直接访问**目标 Pod IP:Port**。
  - 若 **Pod IP 通、Service/域名不通**：重点排查 CoreDNS 状态、`/etc/resolv.conf`（如 `ndots:5` 导致的解析超时）、`kubectl get endpoints/endpointslice` 是否为空（常见原因：Service `selector` 标签不匹配或目标 Pod Readiness 探针失败被摘除）、以及 `kube-proxy` 的 `iptables`/`IPVS` 规则是否正确生成。
  - 若 **Pod IP 直接不通**：问题下沉至底层 CNI 网络或安全策略。

**第三步：同节点 vs 跨节点二分定位**
- **同节点 Pod 不通：** 重点查宿主机 `veth pair` 与网桥（如 `cni0`）状态、宿主机内核参数 `net.ipv4.ip_forward=1` 与 `net.bridge.bridge-nf-call-iptables=1`、以及本机 `NetworkPolicy` 规则。
- **跨节点 Pod 不通（最常见）：**
  1. 检查宿主机间物理连通性与云安全组/宿主机防火墙（`firewalld`/`iptables`）是否放行了 CNI 所需端口：如 Flannel VXLAN（UDP 8472）、Calico BGP（TCP 179）或 IPIP（IP 协议号 4）。
  2. 检查宿主机路由表（`ip route`）中是否存在指向目标 Pod CIDR 的正确下一跳，以及 CNI DaemonSet Pod（如 `calico-node`、`cilium`）日志是否报 IPAM 枯竭或 BGP Peer 未建立。
  3. 检查 **MTU 不匹配**：Overlay 网络（VXLAN/IPIP）封装会增加 20~50 字节包头，若 Pod 网卡 MTU 未相应调小（如 1450），会出现“小包 `ping` 通、大包 HTTP/TLS 握手卡死”的经典现象。

**第四步：安全策略与 conntrack 检查**
- 执行 `kubectl get networkpolicy -A` 检查是否存在默认拒绝（Default Deny）策略拦截了 Ingress/Egress。
- 排查宿主机 `dmesg` 是否出现 **`nf_conntrack: table full, dropping packet`**（高并发短连接打满连接跟踪表导致随机丢包）。

**第五步：沿链路 `tcpdump` 抓包一锤定音**
- 按序在“源节点 `veth` -> 源节点物理网卡（如 `eth0`/`vxlan.calico`）-> 目标节点物理网卡 -> 目标节点 `veth`”抓包，看到哪一跳“有进无出”即可 100% 锁定故障模块。

**加分项：**

- 若集群使用 **Cilium（eBPF）**，传统 `iptables` 排查不再适用，应直接使用 **`hubble observe --pod <name> --verdict DROPPED`** 或 `cilium monitor --type drop`，能直接打印出精确的丢包原因码（如 Policy Denied、CT Map Full、Fib Lookup Failed）。
- 对 `ping` 通但 TCP 不通的场景，还要关注宿主机 **反向路径过滤（`rp_filter`）** 在非对称路由下误丢包的问题。

> **⚠️ 雷区：** 排障时不要只用 `ping` 判断通不通——很多云环境和 NetworkPolicy 默认禁 ICMP，或者存在 MTU 黑洞导致小包 `ping` 通但大包业务超时，必须结合 `nc -zv` / `curl` 以及 `ping -M do -s 1472` 验证实际端口与 MTU；同时不要在生产节点随意 `iptables -F` 清空规则，那会瞬间摧毁整机所有 K8s Service 转发。

**常见追问**：如果排查发现“小包 ping 和简单健康检查都能通，但只要发起 TLS 握手或传输超过 1.5KB 的 JSON 就会超时卡死”，如何确认并修复 MTU 与 Path MTU Discovery 问题？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6b0a6326000000002b026ed4)

---

## 96. 如何用 Python 的阻塞式标准输入实现一个可正常退出的终端聊天循环？

> 原题 ID：`q1647`

**高频程度**：★★★

**考察点**：input 读取、输出刷新、EOF/中断处理和并发边界。

**回答框架**：

1) 每次读取一行
2) 过滤空输入并处理退出命令
3) 处理 EOF 与 KeyboardInterrupt
4) 不要把单线程阻塞等同于不能流式输出

**参考回答**：

最小循环是读取一行、处理消息、打印回复，再等待下一行。下面用回显代替模型调用，只演示终端交互与退出控制。

```python
def chat():
    while True:
        try:
            text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出", flush=True)
            break
        if text.lower() in {"exit", "quit"}:
            break
        if not text:
            continue
        reply = f"收到：{text}"
        print(reply, flush=True)

chat()
```

1. **阻塞范围**：input 等待输入时会阻塞当前执行线程，这个简单循环不会同时执行下一轮处理；不代表整个多线程进程都不能做其他工作。
2. **退出与异常**：input 遇到 EOF 抛 EOFError，用户中断可能抛 KeyboardInterrupt；明确处理即可避免反复重试退出事件。
3. **输出刷新**：输出重定向或需要逐块显示时应考虑缓冲。处理阶段可以逐块输出并 flush，阻塞式输入本身不禁止流式回复；若等待输入时也要接收异步推送，再引入独立输入线程或事件循环。

此例限定 Python input；不能把 Node.js readline 等异步接口统一描述成同步阻塞读取。

**常见追问**：如果等待用户输入时也要显示服务端推送，应该怎样拆分输入与输出任务？

**核验资料**：[Python input](https://docs.python.org/3/library/functions.html#input)

---

## 97. 如何设计一套 GitHub API 适配层？

> 原题 ID：`q1772`

**高频程度**：★★★

**考察点**：将外部 API 的认证、分页、限流和错误处理封装在适配层。

**回答框架**：

定义业务接口，隔离认证与授权，统一限流、分页与错误处理，验证 Webhook 并可靠去重。

**参考回答**：

适配层把业务需要的仓库、议题和合并请求操作封装成稳定接口。REST 和 GraphQL 的认证、重试、分页与错误格式由适配层统一处理。

```ts
interface GitHubClient {
  getRepo(owner: string, repo: string): Promise<Repo>;
  listIssues(owner: string, repo: string, opts?: ListOpts): Promise<Page<Issue>>;
  createPullRequest(owner: string, repo: string, input: CreatePR): Promise<PullRequest>;
  handleWebhook(headers: Record<string, string>, rawBody: Buffer): WebhookEvent;
}
```

接口中的 DTO 由应用定义。实现时重点处理以下边界。

1. 按调用主体选 GitHub App、OAuth 或受限令牌。App 按 installation ID 和授权范围隔离令牌缓存，依据 expires_at 提前刷新，合并并发刷新请求。
2. 统一超时、请求头和错误映射。REST 跟随 Link 中的 next，GraphQL 使用 pageInfo 游标。区分权限不足与限流，遵循 Retry-After 和配额重置时间。写操作结果未知时先查状态，不盲目重放。
3. Webhook 按原始请求体和共享密钥使用标准库计算 HMAC-SHA256，核对带 `sha256=` 前缀的 `X-Hub-Signature-256`，使用恒定时间比较。验签后才解析内容，按 `X-GitHub-Delivery` 去重，并在业务层保证幂等。可靠入队后及时响应，异步处理失败可重试。

**常见追问**：创建拉取请求时客户端超时，但服务端可能已成功，怎样处理重试？

---

## 98. 性能审查中，如何发现并修复循环查库导致的 N+1 问题和资源未及时释放的问题？

> 原题 ID：`q1716`

**高频程度**：★★★★

**考察点**：考察代码级性能审查：消除 for 循环内查库（N+1）与资源未及时释放两类问题。

**回答框架**：

1) 用 SQL 调用数识别 N+1。2) 按基数选择批量查询或关联结果映射。3) 检查资源生命周期。4) 比较延迟和连接池指标。

**参考回答**：

先看一次请求的 SQL 和 RPC 轨迹。例如查出 N 个订单后再逐单查用户，最坏需要 1+N 次查询。它会放大网络往返和连接池压力，可通过不同列表长度下的 SQL 次数、连接等待和 P99 验证。

收集并去重 user_id，分批查询后在内存中按 ID 组装。也可用 JOIN 和结果映射，注意一对多关联会放大结果集并影响分页。GORM Preload 通常发出独立的批量关联查询，MyBatis 的嵌套 select 仍可能产生 N+1，应核对实际生成的 SQL。

再检查正常返回、异常和取消路径是否都能释放资源。Java 可用 try-with-resources。Go 成功取得文件、HTTP 响应体或数据库 Rows 后应安排 Close，循环内可提取单轮小函数，让 defer 在每轮结束时运行。事务需明确提交或回滚。压测时跟踪文件描述符、连接池占用和错误率，确认它们能回落。

**常见追问**：N+1 你怎么在代码审查中快速发现？defer 放在循环里有什么问题？

---

## 99. 什么是CRI？

> 原题 ID：`q0899`

**高频程度**：★★★

**考察点**：明确 CRI 的调用方、两类服务以及容器运行时与镜像标准的关系。

**回答框架**：

明确 CRI 的调用方、两类服务以及容器运行时与镜像标准的关系。

**参考回答**：

CRI 是 kubelet 与容器运行时之间的 gRPC 接口。RuntimeService 处理 Pod sandbox、容器创建、启动、停止和状态查询，ImageService 负责镜像查询、拉取和清理。常见实现包括 containerd 的 CRI 插件和 CRI-O。

kubelet 获取调度到本节点的 Pod 规格后，通过 CRI 请求准备沙箱并运行容器。运行时可进一步调用符合 OCI 规范的低层运行时，网络通常由 CNI 插件参与配置。CRI、OCI、CNI 解决的问题不同。

Kubernetes 1.24 起移除了内置 dockershim。使用 Docker Engine 需要另行提供兼容适配层，这不影响兼容容器镜像格式的应用继续运行。

**常见追问**：为什么移除 dockershim 后，原有 Dockerfile 构建的镜像通常仍可使用？

---

## 100. 从提交一个 Pod 到容器就绪，Kubernetes 各组件如何协作？

> 原题 ID：`q0900`

**高频程度**：★★★★

**考察点**：沿一次 Pod 创建解释控制平面、节点组件与扩展接口的职责。

**回答框架**：

沿一次 Pod 创建解释控制平面、节点组件与扩展接口的职责。

**参考回答**：

控制平面通过 kube-apiserver 提供资源 API 与访问控制，etcd 持久化集群状态，控制器不断调和实际状态和期望状态，调度器为未绑定的 Pod 选择节点。

例如提交 Deployment 后，相关控制器创建 ReplicaSet 和 Pod。调度器结合资源请求、约束和优先级等确定节点并写入绑定。该节点的 kubelet 观察到变更，协调卷、通过 CRI 调用 containerd 或 CRI-O 等运行时并报告状态。CNI 参与网络配置，CSI 对接存储。

应用访问 Service 时，常由 kube-proxy 或替代数据平面根据 Service 和 EndpointSlice 维护转发。集群 DNS 提供名称解析。调度器不直接启动进程，控制器也不会在每次业务请求时选择目标 Pod。

**常见追问**：API 服务暂时不可用时，已运行容器和新调度任务分别会受到什么影响？

---

## 101. 控制器，调度器，kubelet中的监听，是监听etcd吗？

> 原题 ID：`q0922`

**高频程度**：★★

**考察点**：考察 K8s 组件是否直接监听 etcd，以及 apiserver 作为唯一入口的架构原因。

**回答框架**：

区分底层变更订阅、API 资源监听、本地缓存和控制循环。

**参考回答**：

在标准 Kubernetes 架构下，控制器、调度器及 kubelet 通常通过 kube-apiserver 观察相关 Kubernetes 资源。etcd 本身具备基于 MVCC 修订号的 Watch 能力，支持用 gRPC 订阅键或键范围的变化。

kube-apiserver 负责资源 API、身份认证、授权、版本转换和持久化，可利用存储层 Watch 和 watch cache 为多个客户端提供变化流。客户端使用 Kubernetes 的 resourceVersion，应该按不透明值处理，不应在应用里将其硬编码成 etcd 的内部版本号。

典型 client-go 实现先 List 获得资源快照和集合版本，再从该版本 Watch。Reflector、Informer 等机制维护本地缓存并通知处理器。连接中断可续订，历史版本过期收到 410 Gone 时需要重新获取快照。控制器通常把键放入工作队列，按当前状态幂等调和。kubelet 还可接收本地静态 Pod 配置。

直接读写底层存储会绕开统一 API 的权限、校验和兼容性边界，并增加存储侧连接与负载。

**常见追问**：如果 apiserver 挂了，现有 Pod 会怎样？为什么说 K8s 是声明式加控制器调和的架构？

---

## 102. 技术选型时，如何设计一张真正可用于决策的方案对比表？

> 原题 ID：`q1792`

**高频程度**：★★★

**考察点**：选择可测量的比较维度，明确约束、权重和最终取舍。

**回答框架**：

列硬约束，统一负载与单位，标记实测和估算，排除不可行方案，再比较收益与代价。

**参考回答**：

方案对比速查表是把多个候选方案按统一维度（成本、延迟、吞吐、一致性、复杂度、可维护性等）横向拉平对比的决策工具，核心是让取舍显性化。

方案对比速查表不是简单罗列优缺点，而是先明确决策目标和约束，再选维度、量化打分、给出推荐。做法：

- 1）定义场景与硬约束（如预算、SLA、团队规模）；
- 2）选 5-8 个关键维度，避免维度爆炸；
- 3）每个方案在每个维度上给出事实或估算值，而非形容词；
- 4）加权求和或做帕累托分析，标出不可接受项；
- 5）输出结论和适用边界。

假设 8 个服务实例，每份全量热点数据净载荷 256 MiB，分层方案每实例只保留 32 MiB。以下仅为容量推算，不含索引、对象和副本开销。

| 方案 | 单副本配置下的总净载荷 | 命中时网络往返 | 主要代价 |
| --- | --- | --- | --- |
| 进程内全量缓存 | 8 × 256 = 2048 MiB | 0 | 多实例失效同步 |
| 共享 Redis | 256 MiB | 1 次普通读取 | 网络和集中热点 |
| 两级缓存 | 8 × 32 + 256 = 512 MiB | 本地 0，二级 1 | 双层失效和排障 |

要比较 P99，应在相同访问分布、并发和预热条件下测量，不能由平均命中率直接推算。若净载荷预算为 600 MiB，可先淘汰全量本地缓存，再根据尾延迟与允许的陈旧时间比较另外两种。

**常见追问**：若缓存陈旧时间上限从一分钟缩到一秒，哪些结论需要重算？

---
