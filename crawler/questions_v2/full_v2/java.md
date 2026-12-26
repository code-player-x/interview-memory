# Java

> 题目数量：**52** ｜ 渲染时间：自动 ｜ 源：authored/java.jsonl

---

## 1. 工业级实战：深入理解 Spring 官方的 AI 抽象层，掌握如何通过统一的声明式接口对接通义千问、OpenAI 等主流模型？

> 原题 ID：`q1979`

**高频程度**：★★★

**考察点**：考察 Spring AI 分层抽象（Model/Client/Advisor）与声明式统一接口。

**回答框架**：

区分 Spring AI 模型契约、客户端、Advisor 与供应商适配。

**参考回答**：

Spring AI 用 ChatModel 表达对话模型契约，EmbeddingModel 处理向量生成。ChatClient 提供链式调用接口，Advisor 可在调用前后接入检索、记忆和观测等逻辑。

以 Spring AI 1.x 为例，OpenAI 使用 `org.springframework.ai:spring-ai-starter-model-openai`。通义千问可用独立的 Spring AI Alibaba 项目提供的 `com.alibaba.cloud.ai:spring-ai-alibaba-starter-dashscope`。按版本兼容矩阵选择依赖与模型配置，凭据由外部配置提供。

常见单模型场景注入 `ChatClient.Builder` 并构建客户端，再通过 `client.prompt().user(input).call().content()` 取文本或使用 stream。多个模型同时存在时分别装配客户端。结构化输出还需校验反序列化结果。切换提供方时要验证工具调用、流式事件、结构化输出和限额差异，不能只凭接口一致承诺零改动。

**常见追问**：Advisor 的执行顺序是怎么控制的？

---

## 2. Java 工程师应如何系统掌握语言、JVM 与并发基础？

> 原题 ID：`q2227`

**高频程度**：★★★

**考察点**：考察「精通 Java」的能力边界：核心、JVM 原理、多线程。

**回答框架**：

1) Java 核心：集合/泛型/反射/IO-NIO/Stream，理解实现与复杂度（如 HashMap 数组+链表+红黑树）；2) JVM：类加载与双亲委派、运行时数据区、对象布局、GC（可达性、分代、G1/ZGC）、JIT 与逃逸分析；3) 多线程：JMM 与 happens-before、synchronized 锁升级、AQS、CAS、线程池、并发容器；4) 能定位 OOM/死锁/性能问题并调优。

**参考回答**：

精通Java核心技术意味着不仅会用API，更要理解JVM内存模型、类加载、GC与多线程并发底层机制，能定位OOM/死锁/性能问题并做调优。

‘精通Java核心技术，熟悉JVM原理、多线程编程’通常包含三层：
1) Java核心：集合、泛型、反射、IO/NIO、异常、Lambda/Stream，理解其实现与复杂度，例如HashMap的数组+链表+红黑树、扩容与hash扰动。
2) JVM原理：类加载（双亲委派、加载-验证-准备-解析-初始化）、运行时数据区（堆、栈、方法区/元空间、程序计数器、本地方法栈）、对象创建与内存布局、GC（可达性分析、分代收集、G1、ZGC 和历史上的 CMS（JDK 14 移除）、STW）、JIT与逃逸分析。
3) 多线程：JMM（主内存/工作内存、happens-before、volatile的可见性与禁止重排序）、synchronized 的监视器实现（HotSpot 从 JDK 15 起默认禁用偏向锁）、AQS与ReentrantLock、CAS与原子类、线程池参数与拒绝策略、并发容器（ConcurrentHashMap、CopyOnWriteArrayList）、CompletableFuture。
通俗类比：JVM像一家餐厅，堆是仓库（对象存放，GC是保洁），栈是每个服务员的点菜单（线程私有），方法区/元空间是菜谱和规则；多线程像多个服务员同时工作，JMM规定他们如何共享白板信息，锁是包间钥匙，volatile是‘最新公告必须立刻同步’。
适用场景：高并发服务、缓存、异步任务、大数据处理；排查CPU飙高、内存泄漏、频繁Full GC、死锁、线程池打满等问题。

**常见追问**：你说的「精通」，能举一个你实际排查过的线上问题吗？

---

## 3. Java 后端如何把 JVM、数据库与分布式系统知识用于工程决策？

> 原题 ID：`q2228`

**高频程度**：★★★

**考察点**：考察对 JVM/MySQL/分布式事务/高可用四块的原理级理解与取舍。

**回答框架**：

1) JVM：内存结构、GC 收集器演进、类加载、调优取舍（吞吐 vs 停顿）；2) MySQL：InnoDB 架构（Buffer Pool/Change Buffer）、B+ 树索引与回表、redo/undo/binlog 与两阶段提交、隔离级别；3) 分布式事务：2PC/3PC、TCC、Saga、本地消息表与最终一致性；4) 高可用：集群、主从、限流熔断降级、多活与容灾。

**参考回答**：

订单接口尾延迟升高时，先对齐请求链路、GC 日志、慢 SQL 与下游超时。若停顿占主导，再评估收集器和内存余量。若是数据库锁等待，先缩短事务并检查索引。跨服务则先确定扣款与通知各自能否延迟，再选择提交或补偿方案。

一、JVM底层原理
1. 内存结构：堆（新生代Eden+S0/S1、老年代）、方法区（JDK8后元空间，本地内存）、虚拟机栈、本地方法栈、程序计数器。对象分配优先TLAB，大对象直接进老年代，长期存活对象晋升。
2. GC 原理：从 GC Roots 出发分析可达性。G1 按 Region 疏散，停顿目标是软目标。CMS 已在 JDK 14 移除。ZGC 通过屏障和并发重定位降低停顿，JDK 21 引入分代模式，要同时评估 CPU 与内存成本。
3. 类加载：加载-验证-准备-解析-初始化，双亲委派打破场景（SPI、Tomcat）。
4. 调优取舍：吞吐量vs停顿时间，堆大小与GC频率，元空间OOM排查。

二、MySQL内核
1. InnoDB架构：Buffer Pool（LRU改进，分young/old区，防全表扫描污染）、Change Buffer、Log Buffer、自适应哈希。
2. 索引：B+树，聚簇索引叶子存行数据，二级索引存主键，回表；覆盖索引、最左前缀、索引下推。
3. 事务与日志：redo log（WAL，物理日志，循环写，crash-safe）、undo log（逻辑日志，MVCC+回滚）、binlog（Server层，逻辑日志，主从复制）。两阶段提交：prepare redo -> write binlog -> commit redo，保证主从一致。
4. InnoDB 默认隔离级别为 RR。普通一致性读通过 Read View 和 undo 版本链读取快照，RC 每次一致性读取得新视图，RR 通常复用首次一致性读建立的视图。锁定范围读则可用 next-key 锁阻止区间插入，混用快照读与当前读可能看到不同结果。
5. 锁：记录锁、间隙锁、临键锁、插入意向锁，死锁检测。

三、分布式事务
1. 理论：CAP（一致性、可用性、分区容忍，三选二，实际AP/CP取舍）、BASE（基本可用、软状态、最终一致）。
2. 方案：
   - 2PC/3PC：协调者，阻塞、单点，数据库XA。
   - TCC：Try-Confirm-Cancel，业务补偿，需幂等、防悬挂、空回滚。
   - 本地消息表：业务与消息同库事务，定时投递，最终一致。
   - 事务消息：RocketMQ半消息+回查。
   - Saga：长事务拆本地事务+补偿，适合长流程。
   - 最大努力通知：对账兜底。
3. 取舍：强一致（2PC）性能差；最终一致（消息、Saga）性能好但需幂等、对账、补偿。

四、高可用架构
1. 分层：接入层（DNS轮询、LVS/Keepalived、Nginx）、应用层（无状态、集群、限流熔断降级）、数据层（主从复制、MHA/MGR、分库分表、读写分离）。
2. 数据高可用：MySQL主从半同步/组复制，Redis哨兵/Cluster，Kafka多副本ISR。
3. 容灾：同城双活、异地多活，单元化，流量调度，数据同步（binlog、DTS）。
4. 取舍：一致性vs可用性，成本vs恢复时间（RTO/RPO）。

文字示意图：
客户端 -> DNS/LVS -> Nginx集群 -> 应用集群(无状态) -> 缓存/消息/DB(主从+分片)
JVM: 类加载 -> 运行时数据区 -> 执行引擎 -> GC
MySQL: 连接器 -> 分析器 -> 优化器 -> 执行器 -> InnoDB(Buffer Pool + redo/undo) + binlog
分布式事务: 业务 -> 本地事务+消息表 -> MQ -> 下游消费+幂等 -> 对账

**常见追问**：分布式事务里你更倾向哪种方案？为什么？

---

## 4. 优先成熟方案，不要盲目追新：企业级落地优先选择Spring AI、LangChain4j等成熟框架，不要自己从零实现核心逻辑？

> 原题 ID：`q2233`

**高频程度**：★★★

**考察点**：考察企业级 AI 落地的选型原则：优先成熟框架，聚焦差异化。

**回答框架**：

1) 核心逻辑包括多供应商适配、Prompt 管理、会话记忆、RAG、Tool Calling、结构化输出、流式、可观测与重试降级；2) 这些在 Spring AI/LangChain4j 已有生产验证，自研重复踩坑；3) 自研精力应放在业务编排与差异化能力；4) 选型看社区活跃度、供应商覆盖、技术栈契合、License 与可扩展点。

**参考回答**：

企业级 AI 落地应优先选用 Spring AI、LangChain4j 等成熟框架，把自研精力集中在业务编排与差异化能力上，而非从零实现模型调用、RAG、工具调用等核心逻辑。

在企业级落地中，AI 应用的核心逻辑包括：模型接入与多供应商适配、Prompt 模板管理、对话记忆、RAG（文档加载/切分/向量化/检索/重排）、Function/Tool Calling、结构化输出解析、流式响应、可观测性与重试降级等。这些能力在 Spring AI、LangChain4j、LangChain 等成熟框架中已有大量生产验证，自己从零实现会重复踩坑且维护成本极高。

以 Java 技术栈为例：Spring AI 提供 ChatClient、Advisor、VectorStore、EmbeddingModel、ToolCallback 等抽象，天然融入 Spring Boot 的自动配置、依赖注入与可观测体系；LangChain4j 提供 AiServices 声明式接口、ChatMemory、ContentRetriever、EmbeddingStore 等，对多模型供应商（OpenAI、Azure、通义、Ollama 等）有统一适配。

选型时应评估：社区活跃度与版本迭代、供应商覆盖、与现有技术栈契合度、License、可扩展点（能否自定义 Retriever/Advisor）、可观测与评测支持。

正确姿势是：用框架承载通用能力，用自研承载业务价值。

例如用 LangChain4j 的 AiServices 定义业务 Agent 接口，用 Spring AI 的 Advisor 统一注入租户上下文、审计日志、敏感词过滤；RAG 的切分策略、检索重排、Prompt 模板则结合业务语料做定制。同时保留抽象边界（如自定义 ModelClient 接口），避免业务代码与框架 API 深度耦合，便于后续替换或升级。

权衡点：框架抽象会带来一定性能开销与调试复杂度，遇到框架不支持的供应商特性或极端性能要求时，可在局部下沉到原生 SDK；但不应因此全盘自研。

**常见追问**：成熟框架不满足需求时，你的扩展策略是什么？

---

## 5. java内存泄漏原理？

> 原题 ID：`q2498`

**高频程度**：★★★★★

**考察点**：考察 Java 内存泄漏的本质与常见场景。

**回答框架**：

1) 本质：对象已不再使用但仍被 GC Roots 强引用可达，GC 无法回收；2) 常见场景：静态集合只增不删、单例/线程池/ThreadLocal 持有短生命周期对象、监听器未注销、非静态内部类隐式持有外部类、资源未关闭；3) 排查：heap dump + MAT/jmap/jstat，看 dominator tree 与引用链。

**参考回答**：

Java 内存泄漏本质是对象已不再被程序使用，但仍被 GC Roots 可达的引用链强引用，导致 GC 无法回收，最终内存持续增长甚至 OOM。

Java 有垃圾回收，但 GC 判断对象能否回收的标准是“可达性分析”：从 GC Roots（栈帧局部变量、静态变量、常量、JNI 引用、活跃线程等）出发，沿引用链能到达的对象就是存活对象。内存泄漏不是对象“消失不了”，而是对象“还被错误地认为有用”。

通俗类比：GC 像保洁员，只清理“没有任何人还能找到”的垃圾。如果一根绳子从根节点一直拴着一个早已不用的箱子，保洁员就认为它还有用，不会清走。

常见场景：
1. 静态集合：static List 缓存对象，只加不删，生命周期与类加载器一样长。
2. 长生命周期对象持有短生命周期对象：单例、线程池、监听器、ThreadLocal 等。
3. 未注销监听器/回调：事件源长期存活，监听器无法释放。
4. 非静态内部类/匿名内部类：隐式持有外部类实例，若被长生命周期对象引用，外部类也无法回收。
5. 资源未关闭：数据库连接、IO、网络连接未 close，底层 native 内存或对象无法释放。
6. ThreadLocal 使用后未 remove：线程池线程复用，value 随线程长期存活，key 是弱引用但 value 是强引用，容易泄漏。
7. 缓存无淘汰策略：自己实现的 HashMap 缓存没有容量上限和过期策略。

与内存溢出的区别：泄漏是“该回收的没回收”，溢出是“内存真的不够用”。泄漏长期积累通常导致 OOM，但 OOM 不一定由泄漏引起。

排查思路：用 jps 找进程，jmap/jcmd 导出堆转储，MAT 或 VisualVM 分析支配树、GC Roots 路径；也可用 JProfiler、Arthas 等在线诊断。

**常见追问**：ThreadLocal 为什么会在用线程池时泄漏？

---

## 6. Java 对象头中的 Mark Word 如何表示锁状态？锁实现如何演进？

> 原题 ID：`q2512`

**高频程度**：★★★★★

**考察点**：考察对象头 Mark Word 的锁状态编码与锁升级过程。

**回答框架**：

按 HotSpot 版本解释对象头、轻量级锁和监视器。

**参考回答**：

传统 HotSpot 对象头由 Mark Word 和类型信息等构成。Mark Word 的位可复用于身份哈希、GC 年龄和锁状态。常见传统布局低两位 01 表示普通未锁，00 表示轻量级锁相关状态，10 表示关联膨胀的监视器，具体布局与标记位含义要结合版本和锁模式。

旧实现还可能使用偏向锁和指向线程栈锁记录的指针。JDK 15 默认关闭偏向锁。JDK 21 引入新轻量级锁机制，JDK 23 改为默认，结合对象头状态位和线程的锁栈维护持有信息。竞争等情况可使锁膨胀，空闲监视器也可被回收。不能把旧版偏向、轻量、重量描述成所有版本必须经历的单向流程。

**常见追问**：JDK 15 之后为什么默认关闭偏向锁？

---

## 7. synchronized 与 ReentrantLock 如何比较和选型？

> 原题 ID：`q2514`

**高频程度**：★★★★

**考察点**：考察 ReentrantLock 与 synchronized 的实现与能力对比。

**回答框架**：

1) ReentrantLock 基于 AQS 的 state + CLH 队列，是显式锁；2) synchronized 是 JVM 关键字，靠 monitorenter/monitorexit 与 Mark Word，自动释放；3) ReentrantLock 支持可中断、可超时、可公平、多 Condition；4) 代价是必须 finally unlock，否则会一直占锁。

**参考回答**：

ReentrantLock 是 JUC 提供的显式可重入互斥锁，相比 synchronized 更灵活（可中断、可超时、可公平、可多条件），但必须手动释放，适合需要高级锁控制的场景。

一、概念定义
ReentrantLock 位于 java.util.concurrent.locks 包，是基于 AQS（AbstractQueuedSynchronizer）实现的显式锁。所谓“可重入”，指同一线程可以重复获取同一把锁，每获取一次 state 加 1，释放一次减 1，减到 0 才真正释放。

通俗类比：synchronized 像酒店房卡自动续住，你进房间（加锁）后系统自动记录，出门（代码块结束）自动退房；ReentrantLock 像手动门禁，你刷卡进门后必须自己记得刷卡出门，忘了就会一直占着房间，别人进不来。

二、与 synchronized 的核心对比
1. 实现层面：synchronized 块使用 monitorenter/monitorexit，同步方法通过 ACC_SYNCHRONIZED 标志实现。HotSpot 的具体锁形态随版本变化，JDK 15 起默认禁用偏向锁。ReentrantLock 基于 AQS 的 CAS 和等待队列。
2. 释放方式：synchronized 自动释放（异常也会释放）；ReentrantLock 必须在 finally 中 unlock()，否则锁可能一直被占用，其他线程长期阻塞。
3. 可中断：lockInterruptibly() 允许等待锁的线程被中断，synchronized 不行。
4. 超时：tryLock(long, TimeUnit) 可避免无限等待，synchronized 不行。
5. 公平性：ReentrantLock 可构造公平锁（new ReentrantLock(true)），有竞争时倾向等待较久者，无参 tryLock 可插队；synchronized 是非公平的。
6. 条件变量：ReentrantLock 可创建多个 Condition，实现精准唤醒（如生产者消费者按队列空/满分别等待）；synchronized 只有一个 wait/notify 集合。
7. 性能：JDK6 后 synchronized 优化后两者性能接近，低竞争下 synchronized 更简单；高竞争或需要高级功能时 ReentrantLock 更合适。

三、适用场景
- 需要可中断、可超时获取锁：如防止死锁、响应取消。
- 需要公平锁：避免线程饥饿。
- 需要多个等待条件：如阻塞队列、复杂同步。
- 需要跨方法加解锁：锁的获取和释放不在同一代码块。
否则优先用 synchronized，代码更简洁、不易出错。

四、简单例子
```java
ReentrantLock lock = new ReentrantLock();
lock.lock();
try { /* 临界区 */ } finally { lock.unlock(); }
```

公平锁：new ReentrantLock(true)；条件变量：Condition notEmpty = lock.newCondition();

**常见追问**：AQS 的 state 在 ReentrantLock 里是怎么实现可重入的？

---

## 8. 年轻代和老年代分别如何回收？不同 JVM 收集器的算法有什么差异？

> 原题 ID：`q2527`

**高频程度**：★★★★

**考察点**：避免把分代与某一种固定算法绑定，按具体收集器说明复制、标记和并发回收。

**回答框架**：

1) 分代描述对象年龄与回收范围，不直接规定唯一算法
2) 年轻代回收通常疏散存活对象，成本与存活量相关
3) 老年代策略取决于 Parallel、G1、ZGC 等具体收集器
4) 参数应围绕收集器与目标调优，不能混用过时结论

**参考回答**：

不能笼统地回答“年轻代固定用复制、老年代固定用标记清除或标记整理”。分代是堆的组织方式，实际算法由所选垃圾收集器决定。

以现代 HotSpot 默认常见的 G1 为例，堆被划分为多个 Region，并在逻辑上组成年轻代和老年代。年轻代收集会把存活对象从 Eden/Survivor Region 疏散到新的 Survivor 或老年代 Region；Mixed GC 还会选择一部分回收收益较高的老年代 Region，把其中存活对象疏散到其他 Region，因此在回收选中区域时同时完成压缩。

并发标记用于估算老年代对象存活情况；发生最后保障性的 Full GC 时则可能执行全堆压缩。

Parallel GC 在停顿中并行复制年轻代存活对象、压缩老年代，偏重吞吐。旧版 CMS 对老年代并发标记清除，可能产生碎片。ZGC 通过染色指针与屏障并发标记和重定位，降低停顿但需要额外资源。JDK 21 引入分代 ZGC，讨论年轻代和老年代前要先确认版本及模式。

因此面试时应先说明 JDK 版本和收集器，再比较吞吐量、停顿、并发开销、堆规模与碎片处理。

常见参数示例：`-XX:+UseG1GC` 显式选择 G1（许多现代 JDK 配置下已是默认），`-XX:MaxGCPauseMillis=200` 设置软停顿目标，`-Xms`/`-Xmx` 设置堆范围，`-Xlog:gc*` 记录 GC 日志。调优应先观察日志和业务 SLO，不应机械固定年轻代大小，也不应继续推荐已移除的 CMS 作为现代默认方案。

**常见追问**：为什么给 G1 固定设置很大的年轻代，反而可能妨碍其停顿时间目标？

**核验资料**：[Oracle G1 Garbage Collector](https://docs.oracle.com/en/java/javase/26/gctuning/garbage-first-g1-garbage-collector1.html)；[Oracle Available Collectors](https://docs.oracle.com/en/java/javase/17/gctuning/available-collectors.html)

---

## 9. ThreadLocal 内存泄露问题是怎么导致的？

> 原题 ID：`q3393`

**高频程度**：★★★★★

**考察点**：考察 ThreadLocalMap 的弱引用 key 与强引用 value 导致泄漏的机理。

**回答框架**：

1) Thread 持有 ThreadLocalMap，Entry 的 key 是 ThreadLocal 弱引用、value 是强引用；2) 外部强引用消失后 key 被 GC 置 null，但 value 仍被 Entry 强引用；3) 线程长期存活（线程池核心线程）时 value 无法回收；4) 解决：用完显式 remove，或使用完让线程结束。

**参考回答**：

长寿命线程的 ThreadLocalMap 可持续强引用 value。即使弱引用 key 被回收，未清理的 Entry 仍可能滞留 value；若 key 一直可达，忘记 remove 还可能让后续任务读到上一任务的数据。

ThreadLocal 为每个线程维护一份独立变量副本，底层是 Thread 内部的 ThreadLocalMap，key 是 ThreadLocal 对象（弱引用），value 是业务值（强引用）。

原理：
1. 每个 Thread 对象里有一个 threadLocals 字段，类型为 ThreadLocal.ThreadLocalMap。
2. ThreadLocalMap 的 Entry 继承 `WeakReference<ThreadLocal<?>>`，即 key 是弱引用，value 是强引用。
3. 当外部对 ThreadLocal 的强引用消失后，GC 会回收 key，Entry 的 key 变成 null，但 value 仍被 Entry 强引用。
4. 如果线程一直存活（如线程池中的核心线程），这个 Entry 和 value 就无法被回收，造成内存泄露。

通俗类比：ThreadLocalMap 像每个线程自己的储物柜，ThreadLocal 是钥匙。钥匙被弱引用，主人丢了钥匙后，柜子上的锁芯（key）会被 GC 清掉，但柜子里的东西（value）还在，线程不结束，柜子不清理，东西就一直占地方。

为什么用弱引用：如果 key 是强引用，ThreadLocal 对象即使外部不用了也无法回收，泄露更严重。弱引用至少让 key 可被回收，配合 get/set/remove 时的清理逻辑（expungeStaleEntry）能回收部分 value。

正确做法：使用完 ThreadLocal 后必须调用 remove()，尤其在线程池场景。remove 会删除 Entry 并断开 value 强引用。

可在任务边界用 `try { local.set(value); runTask(); } finally { local.remove(); }` 清理，保证异常退出也能释放引用。

**常见追问**：ThreadLocalMap 的 key 为什么设计成弱引用？

---

## 10. 项目中如何创建线程池，为什么不建议直接使用 Executors？

> 原题 ID：`q3394`

**高频程度**：★★★★★

**考察点**：考察线程池的手动创建方式与 Executors 快捷工厂的风险。

**回答框架**：

按工作负载限制线程、排队和拒绝策略。

**参考回答**：

先判断任务类型、下游并发预算和可接受的排队时间。通过 ThreadPoolExecutor 明确核心与最大线程数、空闲回收时间、队列容量、线程命名和拒绝策略。监控活跃线程、队列等待、任务耗时和拒绝率。

固定线程池和单线程执行器通常使用无界队列，生产持续快于消费时可能积压大量任务。缓存线程池用直接交接队列并允许极高的线程上限，可能耗尽线程资源。ScheduledThreadPoolExecutor 采用无界延迟队列，通常按核心线程数运行，调高 maximumPoolSize 对它没有实际扩容价值。大量延时或取消任务需控制留存并评估移除策略。

例如批量导出可采用有界队列，容量不足时返回稍后再试或改为持久化排队。工厂方法可以使用，前提是默认资源策略符合负载。

**常见追问**：拒绝策略你会怎么选？CallerRunsPolicy 有什么副作用？

---

## 11. 策略模式的应用场景...顺带问了spring三大特性？

> 原题 ID：`q3546`

**高频程度**：★★★★

**考察点**：考察策略模式的应用场景与 Spring 三大特性。

**回答框架**：

1) 策略模式三要素：抽象策略接口、具体策略实现、上下文类；2) 价值：消除 if/else 膨胀、符合开闭原则、算法可单测可复用、运行时可切换；3) 场景：支付渠道、促销计算、限流算法、解析器选择、多租户差异；4) Spring 三大特性：IoC/DI、AOP、Bean 生命周期与作用域；5) 结合点：策略实现交给容器管理，用 Map<String, Strategy> 注入即可无 if/else 路由。

**参考回答**：

策略模式是把「可互换的算法族」各自封装成独立类、运行时按需注入替换，从而消除大量 if/else；Spring 三大特性（IoC/DI、AOP、Bean 生命周期与作用域管理）本质是「把对象的创建、装配、横切逻辑的控制权交给容器」，两者天然契合——策略实现类交给 Spring 管理，用 Map 注入即可实现无 if/else 的策略路由。

一、策略模式（Strategy Pattern）
1. 定义：定义一系列算法，把它们一个个封装起来，并且使它们可以相互替换，让算法的变化独立于使用它的客户端。
2. 通俗类比：去机场可以打车、坐地铁、坐大巴，目的地一样（同一个接口），出行方式（策略）可随时换。客户端只管说「我要去机场」，不关心怎么去。
3. 三要素：抽象策略接口（Strategy）、具体策略实现（ConcreteStrategy）、上下文/环境类（Context，持有策略引用并调用）。
4. 为什么用：
   - 消除 if/else 或 switch 分支膨胀，符合开闭原则（新增策略不改老代码）；
   - 算法可复用、可单测、可组合；
   - 运行时动态切换（如按用户等级、渠道、支付方式选不同费率/风控规则）。
5. 典型应用场景：
   - 支付渠道选择（微信/支付宝/银联）；
   - 促销/优惠券计算（满减、打折、N 元 M 件）；
   - 多种风控/限流算法（令牌桶、漏桶、滑动窗口）；
   - 文件/日志解析器（按格式选 parser）；
   - 排序/压缩算法切换；
   - 不同数据源或租户的差异化业务规则。
6. 与 Spring 结合的标准写法：
   - 定义接口 PayStrategy { String channel(); void pay(...); }
   - 每个实现类加 @Component，channel() 返回唯一标识；
   - 用构造器注入 `List<PayStrategy>` 或 `Map<String, PayStrategy>`，后者用 bean 名作键。
   - 使用业务渠道作键时，可遍历列表构建映射并检查重复键。路由时先核对渠道是否存在，再调用相应策略。
注意：若用自定义 channel() 而非 beanName，需在 @PostConstruct 里手动构建映射，避免 key 冲突。
7. 与工厂模式的区别：工厂关注「创建哪个对象」，策略关注「用哪种行为」；实际常组合使用（工厂产出策略）。

二、Spring 三大特性（通常指 IoC/DI、AOP、以及 Bean 管理/生命周期，也有说法把「轻量级、非侵入、一站式」列为特性，面试中按主流理解答）
1. IoC（控制反转）与 DI（依赖注入）：
   - 传统方式：对象自己 new 依赖，控制权在自己手里；
   - IoC：把对象的创建与依赖装配交给 Spring 容器，控制权反转；
   - DI 是 IoC 的实现手段，方式有构造器注入（推荐，可保证不可变与必填）、setter 注入、字段注入（@Autowired，不推荐，难测试且掩盖依赖）；
   - 好处：解耦、易替换实现（正好支撑策略模式）、便于测试（可注入 mock）。
2. AOP（面向切面编程）：
   - 把日志、事务、权限、缓存、监控等横切关注点从业务代码中抽离；
   - 核心概念：切面 Aspect、连接点 JoinPoint、切点 Pointcut、通知 Advice（Before/After/Around 等）、织入 Weaving；
   - 实现：Spring AOP 基于运行时动态代理（JDK 接口代理 / CGLIB 子类代理），AspectJ 支持编译期/加载期织入；
   - 典型：@Transactional、@Cacheable、自定义注解 + 环绕通知做接口耗时统计。
3. Bean 管理（生命周期与作用域）：
   - 生命周期：实例化 → 属性填充 → Aware 回调 → BeanPostProcessor 前置处理（相应处理器在此调用 @PostConstruct）→ InitializingBean.afterPropertiesSet() → 后置处理（AOP 代理常在此生成）→ 使用 → @PreDestroy/DisposableBean 销毁；
   - 作用域：singleton（默认）、prototype、request、session、application、websocket；
   - 与策略模式的关系：策略实现类通常声明为 singleton，无状态、线程安全；若策略持有可变状态则需 prototype 或改为无状态设计。

三、两者结合的价值：Spring 的 DI 让策略的「注册与查找」自动化，AOP 可给所有策略统一加日志/监控/事务，Bean 生命周期保证策略在容器启动时完成注册，形成「可插拔、可观测、可扩展」的架构。

**常见追问**：用 Map 注入策略时，key 重复或策略缺失你怎么处理？

---

## 12. JVM了解吗，有什么组成？

> 原题 ID：`q3579`

**高频程度**：★★★★

**考察点**：考察 JVM 的整体组成与运行时数据区划分。

**回答框架**：

区分 JVM 规范运行区与 HotSpot 物理实现。

**参考回答**：

JVM 加载、验证、链接并初始化类，通过解释器或即时编译执行字节码，并负责自动内存管理等服务。

规范中的共享区域包括堆和方法区，运行时常量池属于方法区的一部分。每线程有程序计数器、虚拟机栈等，具体实现也可能使用本地方法栈。

HotSpot 从 JDK 8 起用本地内存中的 Metaspace 管理大部分类元数据。静态字段的存储与堆中的类镜像相关，字符串对象也在堆上。直接缓冲区可使用堆外内存，其包装对象在堆内。直接内存、线程栈和代码缓存均会影响进程总内存，不能只看 Xmx。

**常见追问**：直接内存算不算 JVM 运行时数据区？为什么容易 OOM？

---

## 13. JDK 7 与 JDK 8 的 PermGen/Metaspace 和常见 GC 机制有哪些差异？

> 原题 ID：`q3580`

**高频程度**：★★★★

**考察点**：考察 JDK7 与 JDK8 在永久代/元空间与默认回收器上的差异及回收过程。

**回答框架**：

对比 HotSpot 永久代、元空间和收集器版本。

**参考回答**：

JDK 7 的 HotSpot 仍使用 PermGen 存放类元数据等信息，驻留字符串已移到普通堆。JDK 8 移除永久代，主要类元数据转入本地内存的 Metaspace。不要将普通字符串对象或类镜像上的静态字段值都算作元空间。`MaxMetaspaceSize` 可设置上限，类加载器长期被引用可能让元数据持续增长。

常见服务器配置下 JDK 7 和 8 都可采用 Parallel 系列作为默认收集器。年轻代常以复制方式处理存活对象，老年代可用并行整理。CMS 侧重并发回收，G1 按区域管理堆。JDK 9 起服务器级配置默认转向 G1，CMS 于 JDK 9 弃用、JDK 14 移除。实际使用的收集器应以启动日志为准。

**常见追问**：元空间默认不限制大小，会有什么风险？

---

## 14. Java 的内置监视器与显式锁怎样获取、释放并处理异常？

> 原题 ID：`q3608`

**高频程度**：★★★★

**考察点**：考察 Java 两种同步锁实现（synchronized 与 Lock）的机制差异。

**回答框架**：

①对象监视器、实例锁与类锁、自动释放。②Lock 接口与基于 AQS 的 ReentrantLock，显式获取和释放。③可中断、超时、多条件等扩展能力。

**参考回答**：

Java 中常见的两种同步锁实现是 synchronized 关键字和 java.util.concurrent.locks.Lock 接口（典型实现 ReentrantLock）。

两者都能实现互斥同步，但机制和用法不同。

1) synchronized：JVM 内置关键字，基于对象监视器（monitor）实现。修饰实例方法锁当前对象，修饰静态方法锁 Class 对象，修饰代码块锁指定对象。同步块以 monitorenter 和 monitorexit 进出，同步方法有 ACC_SYNCHRONIZED 标志，异常退出也会释放。偏向锁属于历史优化，HotSpot 从 JDK 15 开始默认禁用。

2) Lock：JUC 包提供的接口，典型实现 ReentrantLock，基于 AQS（AbstractQueuedSynchronizer）实现。需要显式 lock()/unlock()，通常配合 try-finally 保证释放。相比 synchronized 更灵活：支持公平/非公平锁、可中断获取 lockInterruptibly()、超时获取 tryLock(timeout)、多个 Condition 条件队列。

通俗类比：synchronized 像自动门，进出自动开关，简单省心；Lock 像手动门，需要自己开和关，但能控制开关时机、排队规则和等待条件。

适用场景：简单同步优先 synchronized；需要超时、可中断、公平锁、多条件等待或更细粒度控制时用 ReentrantLock。

**常见追问**：tryLock 超时失败后你一般怎么处理？

---

## 15. Java 后端面试通常如何考察 JVM、并发与集合等基础能力？

> 原题 ID：`q3622`

**高频程度**：★★★

**考察点**：考察秋招 Java 后端对底层知识的考察范围与原因。

**回答框架**：

1) 原因：候选人供给大需拉开区分度、线上问题排查依赖原理、底层知识有明确深度梯度；2) 高频范围：JVM（内存区、GC、类加载、OOM 定位）、并发（JMM、volatile/synchronized、AQS、CAS、线程池、ThreadLocal）、集合（HashMap 扩容与红黑树、ConcurrentHashMap 演进）、语言特性（String 不可变、泛型擦除、反射、动态代理）。

**参考回答**：

Java 后端面试常从 API 用法追问到底层实现，再用线上故障考察能否据此做判断。

结论：非常经常，且是核心考察项。原因有三：
1) 供给端：Java候选人极多，CRUD层面人人都会，面试官必须用底层知识拉开区分度；
2) 需求端：线上问题（OOM、CPU飙高、死锁、GC停顿、类冲突）排查依赖底层原理，不是背API能解决的；
3) 可验证性：底层知识有明确对错和深度梯度，适合做技术评级。

常见考察范围与典型问法：
- JVM：内存区域划分、对象创建过程、GC算法与收集器（G1、ZGC 及 JDK 14 已移除的 CMS）、GC日志分析、OOM定位；
- 并发：JMM、volatile/synchronized原理、AQS、CAS、线程池参数与拒绝策略、ThreadLocal内存泄漏；
- 集合：HashMap扩容与红黑树、ConcurrentHashMap分段/CAS+synchronized演进；
- 类加载：双亲委派、打破双亲委派（SPI、Tomcat）、热部署；
- 语言特性：String不可变、泛型擦除、反射、动态代理。

通俗类比：底层知识像‘汽车原理’。会开车（写业务）能上路，但面试官想知道车为什么能跑、爆胎了你会不会修。大厂要的是能修车的人，不只是司机。

例如遇到接口延迟升高，可以对齐 GC 停顿、线程栈和线程池队列，判断是内存压力、锁竞争还是下游阻塞。

**常见追问**：你有没有通过底层原理定位过线上问题？具体讲讲。

---

## 16. Spring AI 在项目中主要用了哪些能力？哪些地方是你自己封装的？

> 原题 ID：`q3990`

**高频程度**：★★★★

**考察点**：考察 Spring AI 的工程落地能力与自研边界。

**回答框架**：

1) 原生能力：ChatClient 多模型对话与流式、Advisor 横切拦截、VectorStore 向量检索、Function Calling/ToolCallback、结构化输出、PromptTemplate；2) 自封装：多模型路由（按租户/成本/SLA 选模型并支持降级灰度）、Prompt 版本化与 A/B、RAG 检索后处理与重排、工具注册与权限、可观测（token/延迟/链路）。

**参考回答**：

以企业知识库为例，Spring AI 可提供 ChatClient 多模型对话、Advisor 拦截、RAG 向量检索、Function Calling 和结构化输出；自封装集中在多模型路由、Prompt 模板治理、RAG 检索后处理、工具注册与可观测性。

假设项目是一个企业知识库问答 + 业务操作 Agent，需要接入 OpenAI、通义千问、本地 Ollama 等多模型，并支持流式输出、工具调用和权限隔离。

Spring AI 原生能力：
1) ChatClient/ChatModel：统一同步、流式对话接口，屏蔽不同厂商 API 差异。
2) Advisor：实现日志、限流、敏感词过滤、RAG 检索增强等横切逻辑，类似 AOP。
3) VectorStore：对接 PGVector/Redis/Milvus，做文档 embedding 与相似度检索。
4) Function Calling/ToolCallback：让模型调用内部业务接口，如查订单、发工单。
5) Structured Output：通过 BeanOutputConverter 把模型输出映射为 Java 对象。
6) PromptTemplate：管理系统提示词与变量填充。

自封装部分：
1) 多模型路由：根据租户、成本、SLA 选择模型，封装 ModelRouter，支持降级和灰度。
2) Prompt 治理：Prompt 版本化、A/B 测试、变量校验，避免硬编码。
3) RAG 增强：检索后做重排序、去重、上下文压缩、引用溯源，解决召回不准和 token 超限。
4) 工具注册中心：统一注册、鉴权、审计 ToolCallback，防止模型越权调用。
5) 可观测性：记录 token 消耗、首 token 延迟、工具调用链，接入 Micrometer + OpenTelemetry。
6) 会话记忆：基于 ChatMemory 封装多轮会话隔离与过期清理。

当模型切换逻辑分散时，可以抽出路由层统一配置。若向量检索遗漏精确的工单号或产品名，可对比 BM25 混合检索及重排序，用同一标注集评估召回率、答案正确率和额外延迟。

**常见追问**：多模型路由的降级判断依据是什么？

---

## 17. JVM 中标记清除、标记整理和复制算法各有什么取舍？分代收集与它们是什么关系？

> 原题 ID：`q4016`

**高频程度**：★★★★★

**考察点**：考察常见 GC 算法的原理与碎片问题。

**回答框架**：

说明可达性判断，再比较清除、整理和复制，最后说明分代与收集器的关系。

**参考回答**：

以 JVM 的追踪式垃圾收集为例，先从 GC Roots 出发识别可达对象，再考虑如何回收和组织空间。

- 标记清除回收不可达对象占用的空间，通常无需移动存活对象，但可能留下不连续的空闲区间。
- 标记整理把存活对象搬到较连续的位置，减少碎片，需要付出搬迁和引用更新成本。
- 复制或疏散把存活对象复制到目标空间，再整体回收原区域。存活比例低时搬迁成本较小，但需要预留目标空间。

分代依据对象寿命分布组织回收，可以结合以上多种机制。不同收集器的区域划分、并发阶段和停顿行为不同。以 G1 为例，混合回收可以包含一些老年代区域。涉及老年代不代表一定是 Full GC，排查时要看收集器和 GC 日志。

**常见追问**：为什么新生代适合复制算法？

---

## 18. G1、CMS、ZGC 三种垃圾回收器有什么区别？

> 原题 ID：`q4017`

**高频程度**：★★★★

**考察点**：考察 CMS/G1/ZGC 的目标、算法与停顿时长差异。

**回答框架**：

1) 目标与工作方式。2) 支持版本。3) 吞吐、停顿、内存的取舍。

**参考回答**：

CMS（Concurrent Mark Sweep）主要对老年代做并发标记和清除，减少停顿，但需要并发 CPU 资源，可能产生碎片或因回收跟不上分配而退化。它已在 JDK 14 中移除，主要用于理解旧系统。

从 JDK 9 起，G1 是 HotSpot 服务端配置的默认收集器。G1 把堆分成 Region，并发标记后选择部分区域做疏散回收，年轻代和混合回收都有停顿。暂停目标用于指导选择，不能视为硬实时承诺。

ZGC 将标记和重定位等大部分工作并发执行，通过染色指针和屏障配合应用访问，面向低尾延迟。实际停顿、吞吐和所需内存余量与版本和负载相关。选型时用真实分配速率和存活集比较 P99 停顿、CPU 及吞吐。

**常见追问**：ZGC 的停顿为什么与堆大小基本无关？

---

## 19. 对象从创建到可以被 GC 的过程是怎样的？

> 原题 ID：`q4018`

**高频程度**：★★★★

**考察点**：考察对象创建流程与「可被 GC 回收」的判定过程。

**回答框架**：

1) 类与实例初始化。2) 典型分配。3) 根可达性。4) 区分回收与关闭。

**参考回答**：

执行 new 时先确保相关类满足加载、链接及初始化要求。典型 HotSpot 路径会分配内存，可优先使用线程本地分配缓冲区，设置对象头并保证实例字段有默认值，再执行构造过程，包括父类构造、实例初始化和构造器逻辑。具体分配可被 JIT 优化。

GC 从活动线程中的有效引用、静态引用和 JNI 引用等根出发判断可达性。对象即使互相循环引用，只要不再从根可达，也可能被回收。软、弱等特殊引用有各自的处理规则。

满足收集条件不代表立即释放。finalize 已被弃用并计划移除，不能作为必经步骤或及时清理的保证。文件、连接等资源应使用显式关闭或 try-with-resources。

**常见追问**：finalize 为什么被废弃？现在用什么替代？

---

## 20. 什么是双亲委派模型？为什么需要它？

> 原题 ID：`q4019`

**高频程度**：★★★★★

**考察点**：考察双亲委派模型的定义、层级与作用。

**回答框架**：

1) 先查已加载类。2) 向父加载器委派，失败后本地查找。3) 说明版本与类身份边界。

**参考回答**：

默认 ClassLoader.loadClass 会先检查该加载器是否已加载目标类，再委派父加载器。没有父加载器时尝试引导加载器。父链找不到类时才调用自己的 findClass，必要时再解析。

传统层级包含引导、扩展和应用类加载器。JDK 9 起内置层级改为引导、平台和应用类加载器。沿父链复用共享 API 能减少重复定义并保持类型一致。

类身份由二进制类名和定义它的类加载器共同决定。不同加载器可以隔离同名业务类。容器和插件框架可能对部分业务类采用子优先策略，仍需明确共享接口由谁加载。

**常见追问**：Tomcat 为什么要打破双亲委派？

---

## 21. Java 中四种引用类型及其区别？ThreadLocal 的弱引用边界是什么？

> 原题 ID：`q4020`

**高频程度**：★★★★

**考察点**：考察四种引用类型的回收时机与典型用途。

**回答框架**：

①强、软、弱、虚引用的可达性与清理。②ThreadLocalMap 弱引用 key、强引用 value。③线程复用时在 finally 中调用 remove。

**参考回答**：

- Java 的强引用会阻止对象被回收；
- 软引用通常在内存紧张时才会被清理；
- 当 GC 判定对象仅为弱可达时，才会清除相应弱引用。
- 虚引用不能通过引用取得对象，常配合 `ReferenceQueue` 跟踪回收并协调堆外资源。

选择时要考虑缓存命中、可预测性和资源释放，不能把软/弱引用当通用缓存框架。

`ThreadLocalMap` 中弱引用的是 `ThreadLocal` key，value 仍被线程持有的 map 强引用。在线程池中，若使用结束时不调用 `remove()`，value 可能存活到后续 map 清理或线程结束，因此使用完成应显式 `remove()`，尤其是大对象或敏感上下文。

**常见追问**：为什么在线程池任务中仅依赖 ThreadLocal key 被 GC 不足以防止 value 泄漏？

---

## 22. Java 中常见 OutOfMemoryError 类型有哪些？如何排查？

> 原题 ID：`q4021`

**高频程度**：★★★★★

**考察点**：考察 OOM 的类型划分与排查手段。

**回答框架**：

①按报错区分堆、元空间、直接内存、原生线程和 GC 开销问题。②深递归通常触发 StackOverflowError，与 OutOfMemoryError 区分。③结合 GC 日志、堆转储、线程数量和本地内存定位。

**参考回答**：

常见 `OutOfMemoryError` 包括 Java heap space（堆对象过多或泄漏）、Metaspace（类加载/动态代理过多）、Direct buffer memory（堆外缓冲）、unable to create native thread（线程/系统资源不足）和 GC overhead limit exceeded。`StackOverflowError`

通常来自深递归或栈空间耗尽，是不同于 OOM 的错误类型。

排障先保存证据：启用 heap dump、记录 GC 日志和容器/OS 内存限制；再用 MAT 等工具看 dominator tree、结合线程栈、类加载与直接内存指标定位增长源。修复应回到对象生命周期、缓存上限、并发度和部署内存预算，而不是只增大堆。

**常见追问**：为什么容器内存限制可能导致 JVM 尚未达到 Xmx 就被系统杀死？

---

## 23. synchronized 的实现与锁优化如何随 JDK 版本变化？

> 原题 ID：`q4022`

**高频程度**：★★★★★

**考察点**：考察 synchronized 的底层实现与锁升级。

**回答框架**：

区分语言语义、字节码和版本化锁优化。

**参考回答**：

synchronized 在同一监视器上提供互斥和可重入性，解锁与后续成功加锁之间建立可见性关系。同步代码块通常编译为 monitorenter 和 monitorexit，同步方法通过 ACC_SYNCHRONIZED 标志表达。

HotSpot 的实现可采用轻量级加锁，竞争时可能关联 ObjectMonitor。JIT 还能在条件允许时做锁消除和粗化。JDK 6 时代常见偏向锁优化，JDK 15 起默认关闭偏向锁。JDK 21 提供新的轻量级锁实现，JDK 23 默认采用。对象头和锁栈的使用随实现变化，空闲监视器也可以被回收。性能应按部署 JDK 和实际竞争情况评估。

**常见追问**：为什么讨论 synchronized 时应同时说明 JDK 版本和竞争工作负载？

---

## 24. volatile 的内存语义是什么？

> 原题 ID：`q4023`

**高频程度**：★★★★★

**考察点**：考察 volatile 的内存语义与底层实现。

**回答框架**：

1) volatile 写读建立同步关系。2) 安全发布和单次读写原子性。3) 复合操作竞争。

**参考回答**：

对某个 volatile 字段的写 happens-before 同一字段后续的 volatile 读。写之前的普通操作可通过这条同步关系和程序顺序传递给读线程。编译器和处理器的重排序必须遵守这些语义，具体屏障或指令依赖 JVM 与架构。

例如写线程先执行 data = 42，再写 volatile 标志 ready = true。没有其他写入干扰时，读线程读到 ready 为 true 后再读 data，应看到 42。

单次 volatile 读或写具有原子性，但 count++ 包含读、加和写，多个线程仍会丢更新。可用 AtomicInteger.incrementAndGet 或同一把锁完成复合更新。

**常见追问**：为什么双重检查单例里 volatile 是必需的？

---

## 25. 什么是 happens-before 原则？

> 原题 ID：`q4024`

**高频程度**：★★★★

**考察点**：考察 happens-before 原则的定义与常见规则。

**回答框架**：

1) 偏序。2) 同步边。3) 用传递性证明可见性。4) 未排序的冲突访问。

**参考回答**：

happens-before 是 Java 内存模型中用于推导可见性与排序约束的偏序关系。它不要求所有动作都按某个全局物理时刻排序。

同一线程的程序顺序、同一监视器的解锁与后续加锁、同一 volatile 字段的写与后续读，都能建立关系。调用 start 先于新线程中的动作，线程中的动作先于其他线程成功检测到其终止，例如 join 确认线程结束。

这些关系可传递。若线程 A 先设置普通字段再释放锁，B 随后获得同一把锁再读，就可推导出可见性。两个线程访问同一变量、至少一方写入且彼此没有 happens-before 排序时，会形成数据竞争。

**常见追问**：happens-before 和时间上的先后是同一回事吗？

---

## 26. 字符串常量池在 JDK 中是如何演进的？

> 原题 ID：`q4025`

**高频程度**：★★★

**考察点**：考察字符串常量池的存放位置演进。

**回答框架**：

1) intern 的规范引用。2) HotSpot 的位置变化。3) 区分类元数据。

**参考回答**：

字符串驻留让内容相等的字符串可以复用一个规范引用。String.intern() 若能找到等值的已驻留字符串，就返回它的引用，否则将当前字符串作为规范对象返回。字符串字面量与常量表达式中的字符串也遵守驻留规则。

在 HotSpot 中，JDK 7 将驻留字符串对象从永久代移到普通 Java 堆。JDK 8 移除永久代后，字符串对象仍在堆中。不要将它与每个类或接口的运行时常量池混淆，后者还包含数值常量、符号引用等。

对大量高基数动态字符串调用 intern 可能带来查表、内存和 GC 成本，应基于重复率和分配数据评估。

**常见追问**：大量使用 intern() 会有什么副作用？

---

## 27. 常用 JVM 调优参数有哪些？

> 原题 ID：`q4026`

**高频程度**：★★★★

**考察点**：考察常用 JVM 调优参数及调优方法。

**回答框架**：

内存边界、收集器、停顿目标和诊断。

**参考回答**：

常用 HotSpot 参数包括以下几组。

- `-Xms`、`-Xmx` 控制初始和最大堆，`-Xss` 控制线程栈大小。要为本地内存和线程留预算。
- `-XX:MetaspaceSize` 影响类元数据首次触发回收的高水位，`-XX:MaxMetaspaceSize` 才是容量上限。`-XX:MaxDirectMemorySize` 约束相关直接缓冲区分配。
- 可按版本选择 `-XX:+UseG1GC` 等收集器。G1 的 `-XX:MaxGCPauseMillis` 是目标而非硬保证，固定年轻代可能限制自适应调节。
- JDK 9 起可用 `-Xlog:gc*` 观察 GC，按需要启用 `-XX:+HeapDumpOnOutOfMemoryError`，提前规划转储空间和访问权限。先测基线再逐项调整。

**常见追问**：-Xms 和 -Xmx 不设相等会有什么问题？

---

## 28. 方法区（元空间）存什么？和永久代区别？

> 原题 ID：`q4027`

**高频程度**：★★★★

**考察点**：考察方法区规范与永久代/元空间实现的区别。

**回答框架**：

1) 规范方法区。2) 永久代与元空间。3) 元数据与堆对象。4) 类加载器泄漏。

**参考回答**：

方法区是 JVM 规范定义的共享运行时区域，保存每个类的结构信息，包括运行时常量池、字段与方法描述、方法代码等。规范不要求采用特定物理内存布局。

早期 HotSpot 使用永久代保存大量类元数据。JDK 8 起移除永久代，类元数据主要使用本地内存中的 Metaspace。类对应的 java.lang.Class 镜像、字符串对象等仍属于 Java 堆中的对象。

元空间受本地内存和 MaxMetaspaceSize 等限制。若不断生成新类或旧类加载器被长生命周期对象持有，相关类无法卸载，可能出现 OutOfMemoryError: Metaspace。排查时应观察已加载类数量和加载器引用链。

每个类的运行时常量池和字符串驻留池应分开理解。HotSpot 从 JDK 7 起将驻留字符串存放在 Java 堆。旧版永久代可用 `-XX:MaxPermSize` 限制，JDK 8 起需看 `-XX:MaxMetaspaceSize` 及进程可用的本地内存。

**常见追问**：元空间也会 OOM 吗？什么场景？

---

## 29. Java 对象的创建一定在堆上吗？

> 原题 ID：`q4028`

**高频程度**：★★★★

**考察点**：考察逃逸分析与 JIT 优化对对象分配的优化。

**回答框架**：

1) JVM 规范中实例和数组的分配来自堆。2) JIT 可以消除不可观察的分配。3) 区分标量替换、锁消除与完整对象栈分配。

**参考回答**：

按 JVM 规范的抽象模型，类实例和数组的存储来自堆。局部变量保存的引用与引用指向的对象要区分开。

在实际执行中，HotSpot 的 JIT 可以结合内联和逃逸分析，发现某个对象的身份无需被外部观察。例如创建 Point(x, y) 后仅计算 x+y，编译器可能直接使用两个标量，整个对象分配都被消除。标量可能留在寄存器或栈槽里。对于没有共享的对象，相关同步也可能被消除。

未逃逸只是优化的有利条件，不保证发生优化，也不能据此断言 HotSpot 一定把完整对象分配到栈上。解释执行、不同编译层级与代码形态都可能改变实际分配行为。

**常见追问**：逃逸分析的优化为什么不能作为编程假设？

---

## 30. 哪些条件会触发特定 JVM 收集器的 Full GC 或降级路径？如何诊断？

> 原题 ID：`q4029`

**高频程度**：★★★★

**考察点**：考察 Full GC 的触发条件。

**回答框架**：

按收集器区分完整回收与退化路径。

**参考回答**：

Parallel 等收集器在老年代分配或晋升无法满足时可能发起 Full GC。G1 若并发回收赶不上分配、疏散空间不足或巨型对象需要的连续区域不足，可能发生疏散失败甚至回退到 Full GC。CMS 的 concurrent mode failure 是旧版收集器概念，CMS 在 JDK 14 已移除。

元空间压力、显式 `System.gc()` 请求也可能触发回收，实际是否完整停顿取决于收集器和参数。ZGC 等并发收集器可能出现分配停顿，不宜套用传统分代 Full GC 的判据。按 GC 日志的原因、前后存活量、晋升、分配速率和类加载数区分容量不足、短期峰值和泄漏。

**常见追问**：为什么看到一次 Full GC 后，第一步应先确认具体收集器和 GC 日志原因？

---

## 31. 线程池的核心参数与执行流程？

> 原题 ID：`q4031`

**高频程度**：★★★★★

**考察点**：考察线程池核心参数与任务执行流程。

**回答框架**：

列出七个构造参数、提交顺序和四种拒绝策略。

**参考回答**：

ThreadPoolExecutor 的七个参数为核心线程数 corePoolSize、最大线程数 maximumPoolSize、空闲回收时间 keepAliveTime、时间单位 unit、工作队列 workQueue、线程工厂 threadFactory 和拒绝处理器 handler。

正常运行时，工作线程不足核心数就尝试创建线程，否则优先入队。队列满时继续尝试创建线程至最大值，再失败或线程池已关闭则拒绝。空闲超时默认主要作用于非核心线程，也可配置允许核心线程超时。

AbortPolicy 抛异常，CallerRunsPolicy 在未关闭时由提交线程执行，DiscardPolicy 丢弃任务，DiscardOldestPolicy 在未关闭时移除队首后重试。无界队列会让最大线程数通常难以发挥作用。

**常见追问**：为什么用无界队列时 maximumPoolSize 会失效？

---

## 32. Java ThreadPoolExecutor 在什么情况下拒绝任务？四种内置拒绝策略如何处理？

> 原题 ID：`q4032`

**高频程度**：★★★★

**考察点**：考察四种拒绝策略的语义与选型。

**回答框架**：

从拒绝时机讲四个内置策略，再说明丢弃与 Future 的风险。

**参考回答**：

Java ThreadPoolExecutor 关闭后提交任务，或线程和工作队列都无法接收新任务时，会调用拒绝处理器。

- AbortPolicy 是默认策略，抛出 RejectedExecutionException，让提交者感知失败。
- CallerRunsPolicy 在池尚未关闭时由提交线程执行任务，能形成反压，也可能阻塞事件循环。已经关闭时丢弃任务。
- DiscardPolicy 直接丢弃当前任务，不主动通知调用者。
- DiscardOldestPolicy 在尚未关闭时移除工作队列的队首，再尝试提交当前任务，仍可能再次被拒绝。队首由队列排序规则决定，优先队列中未必是最早入队的任务。

若用 submit 得到 Future，静默丢弃又未取消任务可能使等待者一直等下去。关键任务应让失败可见，明确超时、取消、补偿和拒绝指标。

**常见追问**：CallerRunsPolicy 在什么情况下会拖垮调用方？

---

## 33. AQS（AbstractQueuedSynchronizer）的核心思想？

> 原题 ID：`q4034`

**高频程度**：★★★★★

**考察点**：考察 AQS 的设计思想与实现要点。

**回答框架**：

1) 子类定义 state 的含义。2) 框架管理等待队列。3) 独占和共享。

**参考回答**：

AQS 提供`volatile int state` 同步状态，可用 CAS 更新，并维护 CLH 变体的双向 FIFO 等待队列。子类通过 tryAcquire、tryRelease 或共享版本定义准入规则，框架处理失败后的排队、线程挂起、唤醒、中断和超时。

获取失败的线程可能进入队列并 park。释放使资源可用时，框架通知合适的等待者重新竞争。被唤醒不代表已经获得锁，公平性也由具体获取策略决定。

例如 ReentrantLock 用状态记录重入次数并跟踪独占所有者，Semaphore 表示可用许可数，CountDownLatch 表示剩余计数。后两者使用共享获取机制，但允许通过的条件不同。

在支持独占条件等待的同步器中，ConditionObject 另有条件队列。await 释放锁并等待，signal 将相应节点转入同步队列，线程重新获得锁后才从等待返回。

**常见追问**：公平锁如何在尝试获取资源前判断是否已有更早的等待者？

---

## 34. ConcurrentHashMap 在 JDK7 和 JDK8 的实现区别？

> 原题 ID：`q4035`

**高频程度**：★★★★★

**考察点**：考察 ConcurrentHashMap 在 JDK7 与 JDK8 的实现演进。

**回答框架**：

1) JDK 7 按段协调写。2) JDK 8 按桶协调。3) 冲突与迁移。4) 组合操作原子性。

**参考回答**：

JDK 7 的 ConcurrentHashMap 将表分为多个 Segment，Segment 继承 ReentrantLock，每段维护自己的桶数组，默认并发级别为 16。写入通常在对应段加锁，不同段可以并行修改。

JDK 8 的主实现改为一张 Node 数组。空桶可用 CAS 安装节点，非空普通桶更新时通常同步在首节点上并复查桶状态。普通 put 向已有 8 个节点的链表追加新键时会尝试树化，表长度小于 64 时优先扩容。扩容时通过转发节点标记已迁移桶，多个线程可协作迁移。

普通 get 通常无需持有写锁。并发能力取决于键分布，热点桶仍会竞争。需要一次性完成“检查再写入”时应使用 putIfAbsent 或 compute 等合适的原子接口。

**常见追问**：JDK8 的 ConcurrentHashMap 扩容时怎么保证并发安全？

---

## 35. 什么是 CAS？ABA 问题如何解决？

> 原题 ID：`q4036`

**高频程度**：★★★★★

**考察点**：考察 CAS 原理与 ABA 问题。

**回答框架**：

1) 原子条件更新。2) A→B→A 导致误判。3) 原子比较引用和版本。

**参考回答**：

CAS 把比较和条件更新合成一个原子操作。若当前值与预期值相等就写入新值，否则报告失败，调用方可重新读取并计算。具体机器指令由平台与运行时决定。

ABA 指线程看到值为 A，暂停期间其他线程把它改为 B 又改回 A，随后 CAS 仍可能成功。若算法依赖“中途从未变化”，例如无锁栈中旧节点被移除又重新插入、其后继关系已变，单比较引用就不够。

可把引用和版本一起保存在 AtomicStampedReference 中，每次修改同时更新版本并在 CAS 时一起检查。需要考虑版本回绕和节点复用。若业务只关心当前值，ABA 未必构成错误。

**常见追问**：除了版本号，还有什么方式能规避 ABA？

---

## 36. Java 中阻塞队列有哪些？使用场景？

> 原题 ID：`q4038`

**高频程度**：★★★

**考察点**：考察常用阻塞队列及适用场景。

**回答框架**：

比较阻塞队列的结构、容量与适用负载。

**参考回答**：

ArrayBlockingQueue 是有界数组 FIFO，可用于需要确定积压上限的生产消费模型。LinkedBlockingQueue 用链表，可指定容量，不指定时容量上限极大，应防止积压。

SynchronousQueue 没有存储槽，生产方与消费方直接交接。PriorityBlockingQueue 按优先级出队，通常无固定容量上限，同优先级不保证 FIFO。DelayQueue 只允许取走已到期元素，适合延时任务，也要限制待处理数量。LinkedBlockingDeque 支持两端操作。

put 和 take 可阻塞，offer 与 poll 可用于立即尝试或有界等待。选择时同时考虑队列满时的背压和取消策略。

**常见追问**：线程池里用无界 LinkedBlockingQueue 有什么隐患？

---

## 37. CompletableFuture 解决了什么问题？

> 原题 ID：`q4039`

**高频程度**：★★★★

**考察点**：考察 CompletableFuture 的异步编排能力。

**回答框架**：

说明串联、组合、异常与执行器边界。

**参考回答**：

Future 主要表示待完成结果，直接 get 可能阻塞。CompletableFuture 可以把后续计算注册为阶段。thenApply 转换结果，thenCompose 连接返回另一个异步阶段的操作，thenCombine 合并两个结果。

allOf 等所有任务完成，结果为 Void，各自的值需另取。anyOf 随最先完成的任务结束，可能是异常。exceptionally 可提供失败回退，handle 同时处理正常与异常结果，whenComplete 常用于记录状态。

非 Async 回调可能在完成前序任务的线程中运行。Async 版本可显式传执行器，阻塞任务宜隔离线程资源。组合完成或超时不会自动停止所有底层外部操作，仍需设计取消和超时。

**常见追问**：CompletableFuture 用默认线程池会有什么风险？

---

## 38. volatile 和 synchronized 能互相替代吗？

> 原题 ID：`q4040`

**高频程度**：★★★★★

**考察点**：考察 volatile 与 synchronized 的能力边界。

**回答框架**：

1) 可见性与互斥。2) 标志位与复合更新。3) 同一监视器的要求。

**参考回答**：

volatile 适合发布状态，如单独的停止标志。读写同一 volatile 字段能建立可见性和排序关系，单次读或写是原子的，但两个线程仍可能同时读到相同的旧计数，再分别写回相同的新值。

synchronized 让使用同一监视器的临界区互斥执行，释放和后续获取同一监视器也建立可见性关系。要把余额检查、扣款及流水状态更新作为一组动作，相关访问都应遵守同一同步协议。

若只需更新单个计数，可以用 AtomicInteger.incrementAndGet。给引用加 volatile 也不会自动让引用所指对象内部的多步修改变成原子操作。

**常见追问**：volatile 修饰的 long/double 有什么特别之处？

---

## 39. Java 线程的状态有哪些？

> 原题 ID：`q4041`

**高频程度**：★★★★

**考察点**：考察 Java 线程的六种状态及转换。

**回答框架**：

1) 生命周期。2) 区分监视器竞争、条件等待和超时等待。3) 判断线程转储。

**参考回答**：

Java 的 Thread.State 有六个取值。NEW 是尚未启动，RUNNABLE 包括正在运行和等待调度，TERMINATED 表示执行结束。

BLOCKED 专指等待进入或重新进入 synchronized 监视器。WAITING 是无期限等待，例如 Object.wait()、Thread.join() 或 LockSupport.park()。TIMED_WAITING 表示有时间限制的等待，例如 sleep 或带超时的 wait。

线程被 notify 后仍需重新取得监视器，期间可能从 WAITING 转为 BLOCKED。竞争 ReentrantLock 时若经 park 挂起，常表现为 WAITING。分析现场应结合调用栈，Java 的 RUNNABLE 也不等于一直占用 CPU。

**常见追问**：线程处于 WAITING 状态时 CPU 占用是高还是低？

---

## 40. 原子类（AtomicInteger 等）的实现原理？

> 原题 ID：`q4042`

**高频程度**：★★★★

**考察点**：考察原子类的实现原理与高竞争下的优化。

**回答框架**：

1) 区分 API 原子语义和 JVM 实现。2) 说明原子加与函数更新的差异。3) 解释分片计数的边界。

**参考回答**：

AtomicInteger 为单个 int 提供原子读改写。典型 OpenJDK 的 incrementAndGet 可以调用底层原子加操作，再根据返回的旧值得到新值。JIT 可利用平台指令或其他等价机制，不能假定每次都在 Java 代码中手写 CAS 循环。

对于 updateAndGet 这类自定义更新，常见做法是读取旧值、计算新值、尝试条件更新，失败则重试。更新函数可能被执行多次，应避免不能重复的副作用。

竞争很高的统计计数可评估 LongAdder，用分散更新降低热点争用。但并发更新时 sum 不保证是原子快照，不能直接用它分配唯一序号。

**常见追问**：LongAdder 为什么比 AtomicLong 更适合高并发计数？

---

## 41. wait/notify 为什么必须在 synchronized 内调用？

> 原题 ID：`q4043`

**高频程度**：★★★★

**考察点**：考察 wait/notify 与对象监视器的关系。

**回答框架**：

1) 同一对象的监视器。2) 循环检查条件。3) wait 释放并重新获得锁。4) 通知不等于交接。

**参考回答**：

调用 obj.wait()、obj.notify() 或 obj.notifyAll() 的线程必须持有 obj 的监视器。仅进入另一个对象的 synchronized 块并不够，否则会抛出 IllegalMonitorStateException。

等待方应在 synchronized (obj) 中用 while 检查共享条件，不满足就调用 obj.wait()。它会释放 obj 的监视器并进入等待，但不会释放线程持有的其他对象锁。

通知方也应在同一监视器保护下改变条件并发出通知。notify 选择一个等待者，notifyAll 通知所有等待者，通知本身不会立即释放锁。等待线程重新获取监视器后才能继续，因可能虚假唤醒或条件已被其他线程改变，必须重检条件。

例如 A 在锁外检查到条件不满足，B 随即在锁内更新条件并通知，此时无人等待。若 A 随后获得锁就直接 wait，先前的通知不会为它保留。把检查和 wait 放在同一个同步块中，B 就无法在两者之间插入通知。

**常见追问**：为什么 wait 要用 while 而不是 if 包住？

---

## 42. Gradle Version Catalog 如何治理大型多模块项目的依赖版本？

> 原题 ID：`q1981`

**高频程度**：★★★

**考察点**：考察大型项目依赖治理能力：版本集中声明、bundle 批量引用、BOM 对齐、多目录拆分与冲突解决优先级。

**回答框架**：

1）版本集中：libs.versions.toml 的 versions/libraries/bundles/plugins 四段声明；
2）使用方式：libs.xxx 类型安全访问、alias 引用插件；
3）BOM 对齐：platform 与 enforcedPlatform 的区别；
4）多目录拆分：settings 中按域创建额外 catalog；
5）冲突解决顺序：BOM/platform 优先，其次 constraints，最后 resolutionStrategy。

**参考回答**：

大型多模块项目常见的问题是版本散落在各个 build.gradle 里、依赖冲突、升级成本高、不同团队重复声明。Gradle 7.0 引入实验性的 Version Catalog，7.4 转为稳定功能，默认文件是 gradle/libs.versions.toml，通过 versions、libraries、bundles、plugins 四段声明，构建脚本里用 libs.xxx 做类型安全访问。

**版本目录的组织方式**

- 第一是版本集中：在 versions 段定义 spring 和 kotlin 的版本号，在 libraries 段通过 version.ref 引用，这样修改一处就能更新所有引用该版本的声明，PR 里也能清晰审阅。
- 第二是 bundle 批量引用：比如把 spring-core 和 spring-context 组成 spring bundle，依赖里一行 implementation(libs.bundles.spring) 就能引入一组库。
- 第三是 BOM 对齐：用 platform(libs.spring.bom) 或者 enforcedPlatform 统一下传递依赖版本，前者可以被覆盖，后者是强制的，这个区别在排查冲突时很关键。
- 第四是按团队或领域拆分目录：在 settings.gradle.kts 的 dependencyResolutionManagement 里用 from(files(...)) 创建额外的 catalog，比如给测试域单独建 testLibs，实现按域拆分。
- 冲突处理：目录集中管理声明，最终解析版本还受依赖图、平台和约束影响。优先用 BOM 对齐，再补 constraints。通过 dependencyInsight 排查版本来源，必要时启用依赖锁定。迁移可逐模块替换硬编码坐标，并在 CI 对比解析结果。

**常见追问**：platform 和 enforcedPlatform 的差别？什么时候必须用 enforcedPlatform？

---

## 43. 抽象类和接口的区别？

> 原题 ID：`q3505`

**高频程度**：★★★★

**考察点**：考察面向对象抽象手段的语义差异与语法约束，以及设计时的选择依据。

**回答框架**：

1) 语义：抽象类是 is-a 的模板，接口是 can-do 的契约；2) 语法：单继承 vs 多实现，字段与方法修饰符差异；3) 演化：Java 8 的 default 方法、Java 9 的 private 方法；4) 选择依据：有共享状态和模板逻辑用抽象类，只定义能力用接口。

**参考回答**：

抽象类和接口都是面向对象中用于抽象、解耦和多态的手段，但设计意图不同。

- 第一，语义与关系：抽象类表示同一类事物的模板，强调 is-a，比如动物是抽象类，猫和狗继承它，共享 name、age 这些状态和 eat 这类通用行为；接口表示一种能力或契约，强调 can-do，比如会飞是接口，鸟、飞机、超人都能实现它，但它们并不属于同一继承体系。
- 第二，语法限制（以 Java 为例）：继承数量上，类只能 extends 一个抽象类，但可以 implements 多个接口；成员变量上，抽象类可以有普通字段、静态字段和任意访问修饰符，接口的字段默认是 public static final 也就是常量；方法上，抽象类可以同时包含抽象方法和具体方法，接口在 Java 8 之前只能有 public abstract 方法，Java 8 增加了 default 和 static 方法，Java 9 又增加了 private 方法用于抽取内部复用；构造器上，抽象类有构造器供子类 super 调用，接口没有构造器；修饰符上，抽象类中的抽象方法可为包级可见、protected 或 public，不能是 private。接口的抽象方法隐含 public。
- 第三，设计选择依据：如果多个子类需要共享状态（字段）和复用通用实现，或者需要定义带构造流程的模板方法，用抽象类更合适；如果只是定义一组能力契约，让不相关的类型都能具备，或者需要多继承行为，用接口更合适。现代设计的倾向是接口优先、组合优于继承：用接口定义契约，用组合或默认方法复用实现，这样耦合更低、更容易测试和替换。另外在 Go 里没有类和继承，只有接口和结构体嵌入，接口是隐式实现的，这实际上把接口的契约作用发挥得更纯粹。

**常见追问**：那 Java 8 的 default 方法会不会让接口和抽象类的界限模糊了？

---

## 44. 公平锁和非公平锁哪个性能更好？为什么？

> 原题 ID：`q3623`

**高频程度**：★★★★★

**考察点**：考察 Java ReentrantLock 的公平策略、获取和释放路径及吞吐与等待延迟的取舍。

**回答框架**：

比较竞争加锁时是否检查排队前驱，再说明共同的释放路径、tryLock 例外及选型。

**参考回答**：

Java 的 `ReentrantLock` 默认非公平，可用 `new ReentrantLock(true)` 启用公平策略。在有竞争的短临界区，非公平策略通常有更高吞吐量，公平策略往往使等待时间更稳定。差距取决于负载和调度，不能给出固定倍数。

- **加锁**。非公平策略允许新到的线程在锁空闲时直接 CAS 尝试获取，即使已有线程在排队。公平策略在竞争时会考虑是否已有等待者，优先让等待最久的线程获取。当前持有线程仍可以重入。无参 `tryLock()` 即使在公平锁上也允许插队。
- **解锁**。两种策略共享释放逻辑，持有者递减重入计数，完全释放后由 AQS 按需通知队列中的等待者。唤醒只使线程有机会继续竞争，实际运行还要等调度。非公平策略下，正在运行的新线程可能先拿到锁，缩短空闲窗口，也可能使早到线程反复等待。

吞吐优先可先评估非公平锁。需要抑制长期等待时可评估公平锁，同时测吞吐和尾部等待延迟。锁的公平性不保证线程调度严格按 FIFO 执行。

**常见追问**：公平 ReentrantLock 的无参 tryLock() 也遵守排队顺序吗？怎样测试吞吐与等待延迟？

---

## 45. 常用哪些内存分析工具定位内存泄漏和 GC 问题？

> 原题 ID：`q3397`

**高频程度**：★★★

**考察点**：根据内存增长趋势、GC 日志和堆快照定位对象保留链。

**回答框架**：

①jstat 和 GC 日志确认趋势。②jcmd 获取诊断信息，MAT 查看堆对象和引用链。③结合采样、NMT 和系统内存映射排查堆外问题。

**参考回答**：

内存分析工具用于定位内存泄漏、内存溢出、对象生命周期异常和 GC 压力问题，常见有 jcmd、jmap、jstat、MAT、VisualVM、JProfiler、Arthas、async-profiler 等。

内存分析工具的核心目标是回答三个问题：内存被谁占了、为什么没释放、GC 为什么频繁或停顿长。 常见工具分几类：

1. 命令行/JDK 自带：jps 看 Java 进程，jstat 看 GC 频率和各代使用量，jmap 导出堆快照或看直方图，jstack 看线程栈，jcmd 是更现代的聚合入口。
2. 堆快照分析：jhat 在 JDK 9 已移除，主流是 Eclipse MAT，能看支配树、直方图、Leak Suspects、GC Roots 引用链，快速定位大对象和泄漏点。
3. 可视化/采样：VisualVM、JProfiler、YourKit 可实时看堆、线程、CPU、GC，并支持采样或 instrumentation。
4. 在线诊断：Arthas 的 dashboard、heapdump、memory、profiler，async-profiler 的 alloc 和 wall-clock 模式，适合生产环境低开销排查。
5. Native/堆外：启动时启用 NMT，用 `jcmd <pid> VM.native_memory summary` 看 HotSpot 内存分类，结合 pmap 和进程 RSS 判断是否还需排查未被 NMT 覆盖的第三方本地分配。

通俗类比：内存像仓库，对象像货物。

- jstat 是看仓库每天进出多少货、爆仓频率；
- jmap 是给仓库拍全景照；
- MAT 是照片分析软件，能找出哪堆货最大、谁还拽着不放；
- Arthas/async-profiler 是实时监控摄像头。

典型场景：

- 频繁 Full GC 且老年代下不去：先 jstat 确认，再 jmap dump，MAT 找支配对象和 GC Roots。
- OOM: Java heap space：看堆快照中最大对象及引用链。
- OOM: Metaspace：排查动态代理、CGLIB、类加载器泄漏。
- OOM: Direct buffer memory：查 Netty、NIO、-XX:MaxDirectMemorySize。
- 内存缓慢增长：用 async-profiler alloc 采样分配热点，或多次 dump 对比。 回答时最好给出一次真实排查链路：告警 -> jstat 看 GC -> jmap dump -> MAT 支配树 -> 定位到静态 Map/ThreadLocal/缓存未清理 -> 修复并加监控。

**常见追问**：如何利用 MAT 引用链确认泄漏，并控制线上导出大堆快照时的停顿风险？

---

## 46. 为什么使用 MapStruct？

> 原题 ID：`q1976`

**高频程度**：★★★

**考察点**：编译期映射代码生成、类型检查和手工维护映射的成本。

**回答框架**：

①编译期生成实现。②映射规则与类型检查。③嵌套对象及字段差异。④比较手写代码、生成代码和反射的成本。

**参考回答**：

MapStruct 是一个编译期生成 Java Bean 映射代码的注解处理器，用它可以替代手写 getter/setter 或反射式映射，兼顾性能、类型安全和可维护性。

MapStruct 的核心定位是“编译期代码生成器”，而不是运行时框架。它通过 JSR 269 注解处理器在 javac 编译阶段读取 @Mapper 接口，为接口生成实现类，实现类里就是普通的 getter/setter 调用，没有反射、没有运行时代理。 为什么用它？可以从几个角度理解：

1. 性能：手写映射最快，但重复劳动多；BeanUtils.copyProperties 这类反射方案在热点路径上慢，且容易因字段名不一致而静默失败。MapStruct 生成的是编译后的字节码，调用开销接近手写代码。
2. 类型安全：字段名、类型不匹配在编译期就报错，而不是运行时才发现。
3. 可维护性：映射规则集中写在 @Mapper 接口里，字段增删改时编译器会提醒你更新映射，避免“漏拷贝”的隐蔽 bug。
4. 可调试：生成的实现类在 target/generated-sources 下可见，出问题可以直接看生成代码。

典型用法如下，编译后会生成逐字段赋值的 UserMapperImpl。

```java
@Mapper
public interface UserMapper {
    UserMapper INSTANCE = Mappers.getMapper(UserMapper.class);
    UserDTO toDto(User user);
    User toEntity(UserDTO dto);
}
```

对于字段名不同、类型不同、集合映射、嵌套映射，可以用 可重复的 @Mapping、@MappingTarget、@AfterMapping 等注解定制。

适用场景：DTO/VO/Entity 之间的转换、分层架构中的对象隔离、微服务接口参数转换、需要高性能且字段较多的映射。不适用场景：映射逻辑极其复杂、需要动态字段、或者团队更愿意用运行时反射方案快速原型。

**常见追问**：源字段改名后，如何让编译过程尽早暴露漏映射？

---

## 47. Entity 与 DTO 应如何安全、高效地映射？

> 原题 ID：`q1989`

**高频程度**：★★★

**考察点**：映射字段的白名单、空值语义、敏感数据隔离及性能。

**回答框架**：

①编译期生成映射，显式选择字段并防止敏感字段外泄。②用查询投影减少读取和分配。③控制懒加载边界，避免 N+1。④按场景取舍映射方式并验证性能。

**参考回答**：

在极致响应速度场景下，Entity↔DTO 映射应优先用编译期生成/手写映射（MapStruct、Record 构造器、显式 setter），避免运行时反射与对象分配，同时通过不可变 DTO、字段裁剪和懒加载控制保证安全与性能。

核心问题是：Entity 是持久化模型（带 ORM 代理、懒加载、双向关联、可变状态），DTO 是接口契约（稳定、可序列化、按需裁剪）。映射本质是“翻译”，如果每次请求都用反射框架（如 BeanUtils、ModelMapper）逐字段读写，会带来反射开销、临时对象、触发懒加载、甚至把内部字段泄露给前端。

追求极致响应速度时，原则是：

1) 编译期确定映射：MapStruct 在编译期生成 getter/setter 调用，无反射；Java 16+ 可用 record + 构造器/静态工厂，JIT 易内联。
2) 减少对象分配：DTO 用不可变对象，避免中间 Map/BeanWrapper；批量场景用投影（JPA Projection / MyBatis resultMap）直接查 DTO，跳过 Entity。
3) 控制加载边界：在事务内完成映射，避免在序列化阶段触发懒加载（N+1、LazyInitializationException）；用 fetch join / EntityGraph 一次取齐。
4) 安全：DTO 只暴露必要字段，防止 Mass Assignment 和内部字段泄露；入参用独立 Command/DTO 并做校验，出参不直接返回 Entity。

通俗类比：Entity 是后厨的原始食材和半成品（带保鲜膜、可能还没解冻），DTO 是端上桌的摆盘。映射就是装盘。反射框架像让服务员每次现场查菜谱再摆盘，慢且容易把后厨杂物端出去；编译期映射像提前印好摆盘图，直接照做。

例子：

- 反例：`BeanUtils.copyProperties(entity, dto)` 在循环里对 1 万条数据映射，反射+字符串匹配，CPU 高且可能触发 lazy。
- 正例：MapStruct 接口 `UserDto toDto(User entity)`，编译生成 `dto.setName(entity.getName())`；或 `new UserDto(entity.getId(), entity.getName())`。
- 更极致：查询直接返回 DTO：`@Query("select new com.x.UserDto(u.id,u.name) from User u where ...")`，零 Entity 实例化。

**常见追问**：列表查询返回 DTO 时，如何避免懒加载触发 N+1 查询和敏感字段泄露？

---

## 48. Java/Android 内存泄漏的原理是什么？LeakCanary 如何定位引用链？

> 原题 ID：`q2499`

**高频程度**：★★★

**考察点**：Java 对象可达性与 Android 生命周期泄漏诊断。

**回答框架**：

弱引用观察、GC 请求和堆引用链诊断。

**参考回答**：

Java/Android 中对象在业务生命周期结束后，如果仍从 GC Roots 经强引用链可达，就无法被正常回收。例如长期存在的回调持有已销毁的 Activity。弱引用本身不会阻止目标回收，但也不保证立即清除。

LeakCanary 对预计应被回收的对象建立受监视的弱引用，等待一段时间，检查引用是否已清除。`Runtime.getRuntime().gc()` 或 `System.gc()` 只请求回收，不能保证即时完成。仍被保留的对象达到相应条件后，工具采集堆转储并分析从 GC Roots 到目标的引用路径，标注可疑持有关系。

需结合生命周期判断是否真的泄漏，再针对监听器、任务或缓存释放引用并复测。暂时保留并不等同于永久泄漏。

**常见追问**：为什么弱引用暂时未清除不能直接证明发生了永久泄漏？

---

## 49. Spring 中 Bean 的生命周期是怎样的？循环依赖是如何处理的？

> 原题 ID：`q6858`

**高频程度**：★★★

**考察点**：Spring Bean 从实例化、属性填充、Aware/PostProcessor 回调、初始化到销毁的完整生命周期，以及基于三级缓存提前暴露早期引用解决单例 Setter 循环依赖的原理。

**回答框架**：

校正 Aware 和 BeanPostProcessor 时序及循环依赖限制。

**参考回答**：

典型 Spring 单例创建过程包括实例化、填充依赖、初始化和最终暴露。BeanNameAware、BeanClassLoaderAware、BeanFactoryAware 等由工厂直接回调。ApplicationContextAware 等通常在初始化前的 BeanPostProcessor 链中由 ApplicationContextAwareProcessor 处理。常见初始化回调依次包括 @PostConstruct、InitializingBean.afterPropertiesSet 和自定义 init 方法。随后执行初始化后处理器，可能返回代理。

容器关闭时，受管理的单例通常依次执行 @PreDestroy、DisposableBean.destroy 和自定义销毁方法。原型 Bean 的完整销毁通常由使用方负责。

允许循环引用时，部分单例的字段或 setter 环可通过提前暴露引用解决。实例化后登记对象工厂，确实需要时取得早期引用并缓存，初始化完成再放入成品单例缓存。后处理器可能提前创建代理，若早期对象与最终代理不一致仍可能失败。构造器相互依赖时两侧都没有可提前暴露的实例。优先拆分依赖，不能假定所有 Spring Boot 配置都允许循环引用。

**常见追问**：为什么 Spring Boot 2.6 开始默认关闭了循环依赖支持？如果在带有 @Async 注解的 Bean 上发生了循环依赖，为什么三级缓存有时依然会抛出 BeanCurrentlyInCreationException？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6b1a6aa80000000028010777)

---

## 50. 从 Java 8 升级到 Java 17 有哪些重要的语言特性、GC 演进与底层性能优化改进？

> 原题 ID：`q6859`

**高频程度**：★★★

**考察点**：Java 8 到 Java 17（LTS）跨代升级的核心语言特性、默认 GC 从 Parallel 到 G1 及 ZGC/Shenandoah 演进，以及 Compact Strings 等 JVM 底层性能红利。

**回答框架**：

区分版本里程碑、强封装例外和迁移验证。

**参考回答**：

从 Java 8 升级至 17，可使用模块系统、局部变量类型推断、switch 表达式、文本块、record、instanceof 模式匹配和 sealed 类等。它们分布在多个版本，迁移前应同步更新编译目标、构建插件和依赖。

HotSpot 在 JDK 9 引入紧凑字符串，常见服务器配置默认收集器由 Parallel 转向 G1。CMS 在 JDK 14 移除，JDK 17 可按发行版和平台评估 ZGC 等低停顿方案。JDK 17 中的 ZGC 属于非分代实现。应比较相同资源下的吞吐、尾延迟和堆外开销。

JDK 17 通过 JEP 403 强封装大多数 JDK 内部 API，依赖深反射的框架需升级或迁移。`sun.misc.Unsafe` 等部分关键内部 API 仍有例外，但不适合作为长期稳定契约。上线前还要核对已移除模块、GC 参数和容器资源识别。

**常见追问**：Java 17 中的非分代 ZGC 和 Java 21 的分代 ZGC 在高并发小对象分配场景下表现有何不同？在什么情况下你会选择 G1 而不是 ZGC？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6a7d2f5c0000000005028d24)

---

## 51. Java 中 HashMap 的底层数据结构是什么？哈希冲突处理与扩容机制是如何实现的？

> 原题 ID：`q6860`

**高频程度**：★★★

**考察点**：Java 8+ HashMap 数组+链表+红黑树混合底层结构、扰动哈希与 2 的幂次寻址、树化/退化阈值，以及扩容高位掩码位运算重哈希机制。

**回答框架**：

①数组、链表与红黑树。②扰动函数、null 键和桶定位。③普通 put 的树化与退化条件。④容量翻倍时的链表拆分。⑤并发安全边界。

**参考回答**：

**回答：**

JDK 8 及之后的 `HashMap` 底层采用 **“哈希桶数组（`Node<K,V>[] table`）+ 单向链表 + 红黑树（`TreeNode`）”** 的混合数据结构。它强制数组容量为 **$2^n$**，通过高位异或扰动函数与 `(n - 1) & hash` 位运算实现 $O(1)$ 桶定位；遇到哈希冲突时采用**尾插法**挂入链表，普通 put 向已有 **8** 个节点的链表追加新键 且数组总容量达到 **64** 时转为红黑树，在能按哈希或键比较确定查找方向时将查询复杂度从 $O(N)$ 优化至 **$O(\log N)$**。

**详细展开：**

**一、哈希计算与桶定位机制：**
1. **扰动函数：** `int h = key.hashCode(); hash = (h ^ (h >>> 16));`。将 `hashCode` 的高 16 位与低 16 位异或，让高位特征也能参与低位桶下标计算，显著降低小容量数组时的哈希碰撞率。
2. **位运算取模：** 因为容量 $n$ 始终为 $2^k$，`hash % n` 等价于 **`(n - 1) & hash`**，用单周期位与指令替代昂贵的除法取模。

**二、哈希冲突处理（链表与红黑树动态转换）：**
1. **冲突插入：** 定位到非空桶后，先比对首节点 `hash` 与 `key`（`==` 或 `equals`），命中则覆盖 value；未命中则遍历链表（JDK 8 改为**尾插法**，解决 JDK 7 头插法在并发扩容时的死循环问题）或红黑树节点。
2. **树化条件（双门槛）：** 普通 put 追加前**单桶链表长度 `>= 8`（`TREEIFY_THRESHOLD`）且数组总长度 `>= 64`（`MIN_TREEIFY_CAPACITY`）** 时才执行 `treeifyBin` 转红黑树；若数组长度 `< 64`，优先触发扩容打散冲突而非直接建树。
3. **退化条件：** 扩容拆分后某侧节点数 `<= 6`（`UNTREEIFY_THRESHOLD`）时该侧退化回链表。直接删除时还会考虑树形。8 与 6 之间留出滞回区间，防止节点在边界反复增删引发频繁树化/退化抖动。

**三、扩容机制（`resize()`，精妙的高低位拆分）：**
1. **触发时机：** 首次 `put` 懒初始化默认容量 16；当 `size > capacity * loadFactor`（默认负载因子 **0.75**，在空间利用率与碰撞概率间折中，依据泊松分布桶长达到 8 的概率不到千万分之一）时，按 **2 倍容量**扩容。
2. **零重算 Rehash 优化：** 由于容量翻倍（$n \to 2n$），元素的新下标只取决于 `hash` 中新增的那 1 个比特位，即判断 **`(e.hash & oldCap) == 0`**：
   - 结果为 `0`：元素留在**原索引位置 `j`**（挂入 `loHead/loTail` 链）；
   - 按位与结果为 `oldCap`（非零）：元素直接移到 **`j + oldCap`** 位置（挂入 `hiHead/hiTail` 链）。
   - 全程无需重新计算 `hashCode`，且保持链表原有相对顺序。

**加分项：**

- null 键的哈希为 0，映射到 0 号桶。默认容量 16、负载因子 0.75 时，通常在插入第 13 个不同键后按负载阈值扩容。

- **预设初始容量：** JDK 19 起可用 `HashMap.newHashMap(expectedSize)` 按预计映射数创建。早期版本可按负载因子估算初始容量并注意整数溢出。
- **并发访问：** HashMap 并非线程安全，并发修改可能丢失更新。可使用外部同步或 ConcurrentHashMap，后者在 JDK 8 的空桶上可用 CAS，普通非空桶更新时通常同步在首节点上。

> **⚠️ 雷区：** ① 很多人背“链表长度达到 8 就转红黑树”，漏掉了 **`table.length >= 64`** 的前置条件；② 作为 `HashMap` 的 Key，如果重写了 `equals()` 却没重写 `hashCode()`，会导致逻辑相等的两个对象落入不同桶而无法命中；更危险的是把可变对象当 Key 并在放入后修改参与哈希计算的字段，会使该条目难以通过修改后的键定位和删除。

**常见追问**：ConcurrentHashMap 在 JDK 8 中如何支持多线程协助扩容（ForwardingNode 与 transfer 步长分配），以及为什么它不允许 key 或 value 为 null？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6a7d2f5c0000000005028d24)

---

## 52. 在必须等待三个线程全部完成后再继续的场景中，如何使用 CountDownLatch、CyclicBarrier 和 Semaphore？

> 原题 ID：`q3609`

**高频程度**：★★★★

**考察点**：考察 CountDownLatch/CyclicBarrier/Semaphore 的语义差异与选型。

**回答框架**：

1) CountDownLatch：一等多的一次性倒计数门闩，最贴合「等三个线程全部完成」；2) CyclicBarrier：多等多的可循环栅栏，适合分阶段协同；3) Semaphore：许可证限流，只能靠 acquire 3 个许可间接实现且语义不贴切。

**参考回答**：

CountDownLatch 是「等别人做完」的一次性倒计数门闩，CyclicBarrier 是「大家到齐再一起走」的可循环栅栏，Semaphore 是「限流许可证」；等待三个线程全部完成应首选 CountDownLatch（或 CyclicBarrier），Semaphore 只能靠 acquire 三个许可来间接实现且语义不贴切。

场景：主线程（或某个协调线程）必须等 3 个工作线程全部执行完才能继续。

1) CountDownLatch（最贴合）
原理：内部维护一个 AQS 的 state 作为计数器，countDown() 用 CAS 递减，减到 0 时唤醒所有在 await() 上阻塞的线程；计数到 0 后不可重置。
用法：new CountDownLatch(3)，每个工作线程 finally 里 countDown()，主线程 await()（可带超时 await(5, TimeUnit.SECONDS)）。
类比：考试交卷，老师等 3 个人都交完才收卷走人；交完的人可以先走，老师只关心「交齐了没」。
适用：一等多、一次性、主线程汇总结果（如并行拉取三个下游接口后合并）。

2) CyclicBarrier（也可，但语义是「互相等」）
原理：基于 ReentrantLock + Condition，维护 count 和 generation；每个线程 await() 后 count 减 1，减到 0 时执行 barrierAction（可选），然后唤醒所有线程并重置进入下一代（可循环复用）。
用法：new CyclicBarrier(3)，三个工作线程各自 await()，谁最后到谁触发放行；主线程若也想被通知，可把参与方设为 4（3 个工作线程 + 主线程），或让主线程也 await。
类比：旅游团集合，导游（主线程）和 3 个游客都到齐才发车；下次还能再用。
适用：多轮次、需要所有参与方同步后同时继续（如分阶段并行计算）。

3) Semaphore（不推荐，但能实现）
原理：AQS 共享模式维护 permits，acquire() 拿许可（无则阻塞），release() 归还。
用法：new Semaphore(0)，每个工作线程在 finally 中执行一次 release()，主线程 acquire(3) 等三个许可。
初始没有许可，三个工作线程各交回一个完成信号。主线程拿到三个许可只说明任务已结束，成功与否要另行收集。CyclicBarrier 中还要处理等待线程中断或超时导致其他线程收到 BrokenBarrierException。
适用：限流、资源池（连接池、并发上限），不是为「等待完成」设计的。

- 选型结论：一次性等待用 CountDownLatch；
- 需要循环/多阶段同步用 CyclicBarrier；
- Semaphore 用于控制并发数量而非等待完成。

**常见追问**：CountDownLatch 和 CyclicBarrier 的核心区别是什么？

---
