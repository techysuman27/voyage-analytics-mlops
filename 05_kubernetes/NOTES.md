# Phase 7: Kubernetes for scalability

> **One-line summary for the video:** "Kubernetes runs two copies of the API container behind one Service
> address, checks each copy with the readiness and liveness endpoints, and adds copies when CPU rises. I
> proved it with traffic running: deleting a pod, rolling out a new version and rolling back cost zero failed
> requests out of 8,128, and under load the autoscaler went from 2 to 5 pods, raising throughput by 57%
> and cutting median latency by 37%."

---

## 1. Where this sits in the pipeline

```
 6 Docker image voyage-api:0.1.x ──▶ [7 Kubernetes: Deployment (2–5 pods) + Service + Autoscaler] ◀── 9 Jenkins deploys here
                                                   ▲
                                   users / Streamlit app call http://localhost:8080
```
Docker gave us **one** container. A real service needs several copies, automatic restarts, updates without
downtime and more copies when traffic grows. That is Kubernetes' job. Brief objective covered: **4 (Kubernetes
for scalability and varying load)**.

## 2. Files

| File | What it does |
|---|---|
| `05_kubernetes/namespace.yml` | A separate area `voyage` for everything of this project |
| `05_kubernetes/deployment.yml` | 2 pods of `voyage-api`, rolling-update rules, CPU/memory requests and limits, 3 probes, locked-down security |
| `05_kubernetes/service.yml` | One stable address (`localhost:8080`) that load-balances over the ready pods |
| `05_kubernetes/hpa.yml` | Autoscaler: 2–5 pods, target 60% CPU |
| `05_kubernetes/metrics-server/` | Official metrics-server v0.9.1 (unmodified) + a visible one-flag patch for Docker Desktop |
| `05_kubernetes/resilience_demo.py` | `heal`, `rollout`, `undo`, each with live traffic and a failed-request count |
| `05_kubernetes/load_test.py` | Load + cool-down, sampled every 5 s; saves timeline, summary and chart |
| `05_kubernetes/results/` | `smoke_test_k8s.txt`, `heal.json`, `rollout.json`, `undo.json`, `rollout_again.json`, `autoscale_timeline.csv`, `autoscale_summary.json`, `load_balancing.txt`, `cluster_state.txt` |
| `docs/images/p7_c01_autoscaling.png` | The autoscaling chart |
| `tests/test_kubernetes_config.py` | 6 tests on the manifests (replicas, zero-downtime rule, probes, resources, security, wiring) |
| `03_flask_api/voyage_api.py` | API 1.1.0: every response says which pod answered (`X-Served-By`) |

## 3. Concepts, explained simply

### Kubernetes in one sentence
- **In simple words:** you describe *what you want* ("2 healthy copies of this image, reachable at this
  address"); Kubernetes keeps checking reality against that description and fixes any difference, forever.
- **Analogy:** a restaurant manager. You say "always two chefs on the line"; if one goes home sick, the manager
  calls in another. You never tell the manager *how*, only *what*.

### The building blocks we use
| Thing | What it is | Ours |
|---|---|---|
| **Cluster / node** | the machines Kubernetes manages | Docker Desktop: one node, `docker-desktop`, v1.36.1 |
| **Pod** | the smallest unit: one running container (plus its settings) | one copy of the API |
| **Deployment** | "keep N pods of this recipe running; replace them safely when the recipe changes" | `voyage-api`, 2 pods |
| **ReplicaSet** | the Deployment's helper for one version of the recipe | one per image version (kept for rollback) |
| **Service** | a stable address that load-balances over the *ready* pods | `localhost:8080` |
| **HorizontalPodAutoscaler** | adds/removes pods based on measured CPU | 2–5 pods, 60% target |
| **Namespace** | a named area for one project | `voyage` |

### Requests and limits
- **Request** = the share the pod is guaranteed (we ask for 0.25 CPU core, 192 MB). The scheduler uses it to place
  pods, and the autoscaler measures CPU **as a percentage of it**.
- **Limit** = the hard ceiling (1 core, 384 MB): a runaway pod can't starve the others.

### The three probes (they use the Phase 5 endpoints)
- **Startup** (`/health/ready`, up to 60 s): "has it finished loading the model?" The other probes wait for it.
- **Readiness** (`/health/ready`): "send it traffic?" Not ready = removed from the Service, not restarted.
- **Liveness** (`/health/live`): "is it stuck?" Failing = container restarted.

### Rolling update and rollback
- Changing the image makes Kubernetes start a new pod, wait until it is **ready**, then stop an old one, one at a
  time (`maxSurge: 1`, `maxUnavailable: 0`): there are always enough ready pods, so users notice nothing.
- `kubectl rollout undo` does the same in reverse, to the previous recipe (kept as an old ReplicaSet).

### Autoscaling and metrics-server
- **metrics-server** measures each pod's CPU and memory every 15 s; the **HPA** reads it every 15 s and computes
  `wanted pods = current pods × (current CPU% / 60%)`, between 2 and 5.
- **Scale-up** reacts immediately; **scale-down** waits for 60 s of calm (stabilisation window) so pods aren't
  added and removed back and forth.

### Load balancing works on connections
- The Service picks a pod when a **connection** opens. One client that keeps a connection open stays on one pod
  (measured: 100 of 100 requests on the same pod); new connections spread (47 / 53). Real traffic, with many
  users and short connections, spreads naturally; our load test reconnects every 20 requests to behave like that.

### Security settings
- Pods must run as non-root (user 10001), can't gain privileges, have a **read-only filesystem** and no Linux
  capabilities: if the app were compromised, it could change almost nothing.

## 4. Results

### Deploy and smoke test
| Measure | Value |
|---|---|
| First deploy (2 pods, local image, nothing downloaded) | **18 s** |
| Smoke test through the Service | **10/10**, incl. all 490 prices identical to the PC |
| Memory per pod | about 130 MB; Kubernetes itself uses about **1.5 CPU cores and 2.1 GB** at rest on this PC |

### Resilience, with traffic running (4 clients, fresh connection per request)
| Experiment | Took | Requests during it | Failed |
|---|---|---|---|
| Delete a pod (self-healing) | replacement ready after **26.4 s** | 728 | **0** |
| Rolling update 0.1.0 → 0.1.1 | 98 s | 2,550 (1,302 answered by 1.0.0, 1,248 by 1.1.0) | **0** |
| Rollback (`kubectl rollout undo`) → 0.1.0 | 76 s | 2,426 | **0** |
| Roll forward again → 0.1.1 | 78 s | 2,424 | **0** |
| **Total** | | **8,128** | **0** |

The rollout history records every step (revision 3 = 0.1.0, revision 4 = 0.1.1).

### Autoscaling under load (`results/autoscale_*`, chart `p7_c01_autoscaling.png`)
12 clients, 20 flights per request, 3 min of load then 2.5 min of quiet.

| Moment | What happened |
|---|---|
| t = 0–46 s | 2 pods; CPU reads "0%" because metrics need 15–30 s and the pods were new (no reading yet) |
| t = 51 s | autoscaler reads **295%** of target → wants **5 pods** (its maximum) |
| t = 57–74 s | throughput **dips** (35–57 req/s): 3 new pods load the model on the same 4-core PC |
| t = 80 s | **5 pods ready**, all answering |
| load end | still 138–174% CPU: 5 is the cap, and this PC is saturated |
| ~50 s after load stopped | back to **2 pods** ("All metrics below target") |

| | 2 pods (first 15 s) | 5 pods (last 30 s of load) | Change |
|---|---|---|---|
| Requests / s (×20 flights) | 86.8 | **136.0** (≈2,700 flights/s) | **+57%** |
| Median latency | 130.1 ms | **82.5 ms** | **−37%** |
| Errors | 0 | 0 | |

**Honest limits:** one machine, so extra pods share the same 4 cores; the gain comes from using more cores in
parallel (each pod is a separate Python process). The scale-up took ~30 s plus ~30 s of metric delay. On a real
cluster you would add nodes, raise `maxReplicas`, and keep a warm spare.

### Tests
**55 passed** (6 new manifest tests).

## 5. Problems hit (symptom → cause → how found → fix → lesson)

| # | Symptom | Cause | How we found it | Fix | Lesson |
|---|---|---|---|---|---|
| 1 | `kubectl top nodes`: "Metrics API not available"; metrics-server pod 0/1 ready | Docker Desktop's node certificate doesn't include the node IP: log said `x509: cannot validate certificate for 192.168.65.3` | Applied the official file unchanged first, then read the metrics-server log | `kustomization.yml` adds `--kubelet-insecure-tls`, kept visible and separate from the untouched official file | Try the standard first and read the log; keep local workarounds explicit, never on production |
| 2 | During the self-healing demo the autoscaler went to **4 pods** | The demo traffic itself (~40 req/s ≈ 0.46 core) was above 60% of the small 0.25-core request; new pods loading the model added CPU | `kubectl describe hpa`: "185% (464m) / 60%, New size: 4" | None needed: correct behaviour; it scaled back to 2 sixty seconds after traffic stopped | Read the controller's own reason before calling it a bug |
| 3 | The autoscaler reacted ~45 s after load began | metrics every 15 s + HPA check every 15 s + no history for just-started pods | Timeline: CPU "0%" until t = 46 s | Accepted; documented. A shorter metric resolution or a warm spare pod would cut it | Autoscaling is not instant: keep headroom (min 2 pods) |
| 4 | Throughput dipped while scaling up | 3 new pods loading models on the same 4-core node, competing with serving pods and the load generator | Timeline t = 57–74 s | On one PC, unavoidable; on a cluster new pods land on other nodes | Know whether a limit is in your design or in your hardware |
| 5 | A load-balancing check: all 100 requests on one pod | One kept-open connection = one pod; the Service balances connections | Compared kept-open vs new-connection-per-request: 100/0 vs 47/53 | Load test reconnects every 20 requests | Test with realistic client behaviour |
| 6 | PowerShell refused to set `Connection: close` | `Invoke-WebRequest` blocks that header | Error message | Did the check in Python | Pick the tool that lets you test what you mean |

## 6. How to run it

Kubernetes must be on (Docker Desktop → Settings → Kubernetes → Enable, cluster type Kubeadm). From the repo folder:

```powershell
kubectl apply -k 05_kubernetes/metrics-server
```
```powershell
kubectl apply -f 05_kubernetes/namespace.yml -f 05_kubernetes/deployment.yml -f 05_kubernetes/service.yml -f 05_kubernetes/hpa.yml
```
```powershell
kubectl get deploy,pods,svc,hpa -n voyage
```
```powershell
& "$HOME\venvs\voyage\Scripts\python.exe" -I 04_docker/smoke_test.py --base http://localhost:8080
```
```powershell
& "$HOME\venvs\voyage\Scripts\python.exe" -I 05_kubernetes/resilience_demo.py heal
```
```powershell
& "$HOME\venvs\voyage\Scripts\python.exe" -I 05_kubernetes/load_test.py --workers 12 --load 180 --cooldown 150
```
Remove everything of this project: `kubectl delete namespace voyage`.

## 7. What to show in the video (section 5, *MLOps Pipeline & Deployment*, about 1 min of it)
1. `kubectl get deploy,pods,svc,hpa -n voyage`: 2 pods, the Service on localhost:8080, the autoscaler 2–5.
2. `resilience_demo.py heal` live: a pod is deleted, a new one appears, "failed: 0".
3. The autoscaling chart: "load starts, CPU rises to 295%, the autoscaler asks for 5 pods, throughput goes up 57%,
   latency down 37%, and it scales back to 2 when the load stops."
4. One sentence on rolling updates: "7,400 requests during an update, a rollback and a second update: zero failures."

## 8. Check yourself (likely interview questions)
1. **Why Kubernetes on top of Docker?** Docker runs one container; Kubernetes keeps several running, restarts
   failed ones, updates them without downtime, load-balances, and adds copies when traffic grows.
2. **Pod vs Deployment vs Service?** Pod = one running copy; Deployment = "keep N copies of this recipe and update
   them safely"; Service = one stable address in front of the ready copies.
3. **Readiness vs liveness probe?** Readiness failing = stop sending traffic to that pod; liveness failing = restart
   the container. A pod still loading its model is alive but not ready.
4. **How do you update without downtime?** Rolling update with `maxUnavailable: 0` and readiness probes: a new pod
   must be ready before an old one stops. Measured: 0 failed requests out of 2,550.
5. **How do you roll back?** `kubectl rollout undo deployment/voyage-api`: the previous ReplicaSet comes back the
   same safe way (76 s, 0 failures).
6. **How does the autoscaler decide?** It compares average pod CPU with the target (60% of the 0.25-core request)
   and scales proportionally, between 2 and 5 pods; scale-down waits 60 s of calm.
7. **Why did throughput dip while scaling up?** New pods spend CPU loading the model, and on one 4-core machine they
   compete with the serving pods. In a cluster they'd start on other nodes.
8. **How would you scale this for a large travel platform?** Several nodes (cloud), more replicas and a higher
   max, autoscaling on request rate or latency (not just CPU), a container registry, a warm minimum of pods,
   batching requests, caching quotes for popular routes, and monitoring with alerts.
9. **What is `--kubelet-insecure-tls`, and would you use it in production?** It skips metrics-server's certificate
   check of the node. Needed on Docker Desktop because the node certificate lacks its IP. In production you'd fix
   the certificates instead.
