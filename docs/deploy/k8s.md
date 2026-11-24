# 把 Laniakea-1.5B 的推理栈容器化并跑在 Kubernetes 上（kind 本地集群）

> 目的：这个仓库**原本没有任何容器/编排**（所有机器都是 autodl 裸容器，靠 `nohup` + `ssh` +
> 自写 health 循环）。这一套把 serving 栈真正做成 k8s 工作负载，并在**不需要 GPU**的 kind
> 集群上验证调度、探针、滚动更新、CronJob/Job 的完整行为。
>
> 已验证范围：镜像构建、Pod 调度、readiness/liveness、零中断滚动、CronJob 巡检、Job 冒烟。
> **未验证**：GPU 调度（本地无 device plugin；清单里 `nvidia.com/gpu` 段已留好注释）。

## 1. 前置

| 工具 | 用途 | 本机状态 |
|---|---|---|
| Docker Desktop | 构建镜像 / kind 的宿主 | 已装 29.9.3 |
| kubectl | 客户端 | 已装（Docker Desktop 自带） |
| kind | 本地 k8s 集群 | **需安装**：`winget install Kubernetes.kind` 或从 <https://kind.sigs.k8s.io/> 下载 |

## 2. 建集群

```bash
kind create cluster --name laniakea --config ops/deploy/k8s/kind-cluster.yaml
kubectl cluster-info --context kind-laniakea
```

`kind-cluster.yaml` 里的 `extraMounts` 把 `ops/deploy/k8s/models/` 挂进 node 的 `/models`，
Deployment 的 `hostPath` 因此可读（演示用；生产换 PVC/CSI）。

## 3. 构建并载入镜像

```bash
docker build -f ops/deploy/Dockerfile.serve -t laniakea-serve:dev .
kind load docker-image laniakea-serve:dev --name laniakea
```

镜像只装 `torch`（CPU wheel）+ `tokenizers`，不含训练数据与权重；模型从 `/models` 挂入，
服务是**懒加载**，所以 Pod 启动很快（探针不会等模型）。

## 4. 部署

```bash
kubectl apply -k ops/deploy/k8s
kubectl -n laniakea rollout status deploy/laniakea-serving --timeout=120s
kubectl -n laniakea get pod,svc,cronjob,job
```

验证服务：

```bash
kubectl -n laniakea port-forward svc/laniakea-serving 8000:80
curl -s http://127.0.0.1:8000/v1/models | head -c 300
```

## 5. 演示三个 k8s 语义

```bash
# (a) 零中断滚动：改 ConfigMap → 重启 → 观察旧 Pod 在 Ready 之后才被删
kubectl -n laniakea patch configmap laniakea-serving -p '{"data":{"MAX_CONCURRENCY":"8"}}'
kubectl -n laniakea rollout restart deploy/laniakea-serving
kubectl -n laniakea rollout status deploy/laniakea-serving

# (b) CronJob：每 5 分钟探测一次 Service（失败会让 Job 显式失败）
kubectl -n laniakea get jobs -w

# (c) Job 冒烟：验证镜像内 tokenizer + /models 挂载
kubectl -n laniakea logs job/laniakea-tokenizer-smoke
```

## 6. 清理

```bash
kind delete cluster --name laniakea
```

## 7. GPU 节点（生产路径，未在本地验证）

`30-deployment.yaml` 里已留好两处开关：

```yaml
# resources.limits:
#   nvidia.com/gpu: 1
# volumes:
#   - persistentVolumeClaim: {claimName: laniakea-ckpt}
```

前置条件是节点装 NVIDIA device plugin（`kubectl apply -f https://raw.githubusercontent.com/NVIDIA/k8s-device-plugin/v0.16.2/deployments/static/nvidia-device-plugin.yml`），
并把 `DEVICE` 从 `cpu` 改成 `cuda`。**这份清单没有在 GPU 节点上验证过**，报告里要如实写。

## 8. 已验证结果（2026-11-25 01:20–01:45，本机 kind v1.37）

| 步骤 | 实际输出 |
|---|---|
| `kind create cluster` | `laniakea-control-plane` **Ready**（v1.37.0） |
| `docker build` | `laniakea-serve:dev` **3.36 GB**（torch CPU wheel 占大头） |
| `kubectl apply -k` | namespace/configmap/service/deployment/cronjob/job 全部 created |
| Deployment | **1/1 Running**；kubelet 探针持续 `GET /v1/models 200 OK` |
| Job 冒烟 | `{"tokenizer_vocab": 65536, "tokens": 19, "roundtrip_ok": true, "models_dir_exists": true, "models": ["README.txt"]}` → **Complete 1/1** |
| CronJob 手动触发 | `{"ts": "2026-11-24T17:38:40Z", "ok": true, "bytes": 27}`（经 ClusterIP DNS `laniakea-serving.laniakea.svc.cluster.local`） |
| 滚动更新 | `maxUnavailable: 0` 下：新 Pod **Running 后**旧 Pod 才 `Terminating`，`rollout status` = successfully rolled out |
| ConfigMap 热更新 | patch `MAX_CONCURRENCY=8` → 读回 `8` → rollout 成功 |

**踩到的两个坑（值得写进复盘）**：

1. 首次镜像只装了 `torch` + `tokenizers`，Pod 直接 `CrashLoopBackOff`：`ModuleNotFoundError: No module named 'fastapi'`
   —— 服务真实依赖是 `fastapi + uvicorn + pydantic + numpy`，`image build 成功 ≠ 应用能起`；
2. 服务没 Ready 时，CronJob 每 5 分钟产生的 probe Job 会连续失败（`concurrencyPolicy: Forbid` 只防并发、不防重试），
   启动顺序上应让探针 Job 依赖 Deployment 就绪，或者把首次 schedule 延后。

## 8. 这套东西能写进简历的哪一句

> 把自研 1.5B 模型的推理服务容器化（多阶段构建、非 root、healthcheck），在 kind 集群上用
> Deployment/Service/ConfigMap/CronJob/Job 编排，验证零中断滚动发布与定时巡检，并预留
> NVIDIA device plugin 的 GPU 资源调度段。
