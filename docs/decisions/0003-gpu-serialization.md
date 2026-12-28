# 0003 — Serialize GPU work with a machine-wide flock

- **Status:** accepted (2026-12-28)
- **Context:** One 16 GB GPU, several pipelines and several coding agents working in parallel.
- **Options:** (a) trust everyone to coordinate; (b) PID lock file; (c) OS advisory lock (`flock`); (d) a job-queue daemon.
- **Decision:** (c), in `orimiru_common.gpu`, entered automatically by the pipeline runner. Lock file in `~/.local/state/orimiru/` (per machine, not per checkout) with a JSON sidecar naming the holder.
- **Why:** the kernel drops a flock when the process dies, so there are no stale locks to clean up and no reason to ever kill another process; no daemon to run.
- **Trade-offs:** advisory — code that bypasses the runner is not stopped (rule + review instead); no priorities or fairness; lock is per job, so a multi-sample run holds it throughout.
- **Revisit when:** jobs become long enough that queue order or preemption matters.
