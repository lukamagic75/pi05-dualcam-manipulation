#!/usr/bin/env bash
set -uo pipefail

# Zero-token watcher & post-training evaluator for remote FSDP2 runs.
# Never sends terminating signals to TARGET_PID; only probes via `kill -0`.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src/track3:${REPO_ROOT}/src/plan_b:${PYTHONPATH:-}"

TARGET_PID="${TARGET_PID:-}"
RUN_TAG="${RUN_TAG:-r7}"
RUN_TAG_UPPER="$(printf '%s' "$RUN_TAG" | tr '[:lower:]' '[:upper:]')"
RUN_NAME="${RUN_NAME:-stage2-80ep-full8-fast-p34-r7-1200steps}"
POLL_INTERVAL="${POLL_INTERVAL:-120}"
REMOTE_HOST="${PI05_REMOTE_HOST:-gpu-server}"
REMOTE_ROOT="${PI05_REMOTE_ROOT:-./workspace/track3}"
REMOTE_RUN_DIR="${PI05_REMOTE_RUN_DIR:-${REMOTE_ROOT}/runs/${RUN_NAME}}"
REMOTE_LOG="${PI05_REMOTE_LOG:-${REMOTE_ROOT}/runs/${RUN_NAME}.log}"
TARGET_STEPS="${TARGET_STEPS:-1200}"
CKPT_SPECS="${PI05_CKPT_SPECS:-export-001000:step1000,export-final:step1200,export-000800:step0800}"

LOCAL_PY="${PI05_LOCAL_PYTHON:-python3}"
FULL8_SCRIPT="${REPO_ROOT}/src/track3/eval_stage2_full8_physical.py"
PARALLEL_SCRIPT="${REPO_ROOT}/src/track3/run_track3_eval_parallel.py"
UNSEEN_REG="${REPO_ROOT}/configs/unseen_10_poses.json"
EVAL_OUT_ROOT="${PI05_EVAL_OUT_ROOT:-${REPO_ROOT}/eval_out/${RUN_TAG}}"
DIGEST_LOCAL="${PI05_DIGEST_LOCAL:-${EVAL_OUT_ROOT}/EVAL_DIGEST.md}"
DIGEST_REMOTE="${PI05_DIGEST_REMOTE:-${REMOTE_RUN_DIR}/EVAL_DIGEST.md}"
ALERT_REMOTE="${PI05_ALERT_REMOTE:-${REMOTE_RUN_DIR}/WATCHER_ALERT.md}"

ERR_REGEX='\b(NaN|nan|OutOfMemoryError|RuntimeError|Traceback)\b'
MODE="auto"
SELF_TEST=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="${2:-auto}"; shift 2 ;;
    --pid) TARGET_PID="${2:-}"; shift 2 ;;
    --run-tag) RUN_TAG="${2:-$RUN_TAG}"; shift 2 ;;
    --target-steps) TARGET_STEPS="${2:-$TARGET_STEPS}"; shift 2 ;;
    --self-test) SELF_TEST=1; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ "$MODE" == "auto" ]]; then
  if [[ -d "$REMOTE_RUN_DIR" ]] && ! "$LOCAL_PY" -c "import mujoco" 2>/dev/null; then
    MODE="remote"
  else
    MODE="local"
  fi
fi

ts() { date '+%Y-%m-%d %H:%M:%S %Z'; }

ckpt_list_csv() {
  local IFS=,
  local out=()
  for spec in $CKPT_SPECS; do
    out+=("${spec%%:*}")
  done
  echo "${out[*]}"
}

verify_remote_exports() {
  local ckpts_csv
  ckpts_csv="$(ckpt_list_csv)"
  ssh -o BatchMode=yes -o ConnectTimeout=20 "$REMOTE_HOST" 'bash -s' -- "$REMOTE_RUN_DIR" "$TARGET_STEPS" "$ckpts_csv" <<'EOF'
set -euo pipefail
RUN_DIR="$1"
TARGET_STEPS="$2"
CKPTS_CSV="$3"
python3 - "$RUN_DIR" "$TARGET_STEPS" "$CKPTS_CSV" <<'PY'
import json, pathlib, sys
run_dir = pathlib.Path(sys.argv[1])
target_steps = int(sys.argv[2])
ckpts = [c.strip() for c in sys.argv[3].split(",") if c.strip()]
metrics_path = run_dir / "train_metrics.jsonl"
assert metrics_path.is_file(), f"missing {metrics_path}"
last = json.loads(metrics_path.read_text().splitlines()[-1])
assert int(last["step"]) >= target_steps, f"stopped early at step {last['step']} < {target_steps}"
checked = {}
for ckpt in ckpts:
    cdir = run_dir / ckpt
    assert cdir.is_dir(), f"missing {cdir}"
    manifest_p = cdir / "manifest.json"
    assert manifest_p.is_file(), f"missing {manifest_p}"
    manifest = json.loads(manifest_p.read_text())
    models = manifest.get("models", {})
    for w in ("ema", "raw"):
        assert w in models, f"{ckpt} manifest missing {w}"
        wdir = cdir / w
        assert wdir.is_dir() and any(wdir.iterdir()), f"{ckpt}/{w} empty or missing"
        sf = wdir / "model.safetensors"
        assert sf.is_file() and sf.stat().st_size > 1_000_000_000, f"{ckpt}/{w}/model.safetensors invalid"
    checked[ckpt] = {"ema_sha": models["ema"][:12], "raw_sha": models["raw"][:12]}
print(json.dumps({"last_step": last["step"], "last_loss": last["global_loss"], "ckpts": checked}))
PY
EOF
}

verify_host_exports_local() {
  local ckpts_csv
  ckpts_csv="$(ckpt_list_csv)"
  python3 - "$REMOTE_RUN_DIR" "$TARGET_STEPS" "$ckpts_csv" <<'PY'
import json, pathlib, sys, time
run_dir = pathlib.Path(sys.argv[1])
target_steps = int(sys.argv[2])
ckpts = [c.strip() for c in sys.argv[3].split(",") if c.strip()]
metrics_path = run_dir / "train_metrics.jsonl"
assert metrics_path.is_file(), f"missing {metrics_path}"
last = json.loads(metrics_path.read_text().splitlines()[-1])
assert int(last["step"]) >= target_steps, f"stopped early at step {last['step']} < {target_steps}"
checked = {}
for ckpt in ckpts:
    cdir = run_dir / ckpt
    assert cdir.is_dir(), f"missing {cdir}"
    manifest = json.loads((cdir / "manifest.json").read_text())
    models = manifest.get("models", {})
    for w in ("ema", "raw"):
        assert w in models, f"{ckpt} manifest missing {w}"
        sf = cdir / w / "model.safetensors"
        assert sf.is_file() and sf.stat().st_size > 1_000_000_000, f"{ckpt}/{w}/model.safetensors invalid"
    checked[ckpt] = {"ema_sha": models["ema"][:12], "raw_sha": models["raw"][:12]}
out = {"verified_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "last_step": last["step"], "last_loss": last["global_loss"], "ckpts": checked}
(run_dir / "CKPTS_VERIFIED.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out))
PY
}

write_digest() {
  local mode="$1"
  local msg="$2"
  local eval_dirs_csv="$3"
  local p1_dir="$4"
  python3 - "$DIGEST_LOCAL" "$RUN_TAG" "$mode" "$msg" "$eval_dirs_csv" "$p1_dir" <<'PY'
import json, pathlib, sys, time
out_p = pathlib.Path(sys.argv[1])
run_tag, mode, msg, dirs_csv, p1_dir = sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6]
lines = [
    f"# {run_tag.upper()} Eval Digest ({time.strftime('%Y-%m-%d %H:%M:%S %Z')})",
    f"- 状态: `{mode}` | {msg}",
]
for raw_d in [x for x in dirs_csv.split(",") if x.strip()]:
    d = pathlib.Path(raw_d)
    sum_p = d / "FULL8_SUMMARY.json"
    if not sum_p.is_file():
        lines.append(f"- `{d.name}`: 未生成 FULL8_SUMMARY.json")
        continue
    data = json.loads(sum_p.read_text())
    cont_pass = cont_tot = iso_pass = iso_tot = 0
    max_renv = 0.0
    fails = []
    paths = [f"`{sum_p}`"]
    for r in data.get("results", []):
        res_p = d / r["subdir"] / "RESULT.json"
        kf_p = d / r["subdir"] / str(r.get("keyframes", "keyframes.png"))
        paths.append(f"`{res_p}` | `{kf_p}`")
        pp = r.get("physical_pairs", [])
        if r.get("mode") == "continuous":
            cont_pass += int(r.get("physical_pairs_passed", 0))
            cont_tot += 4
        else:
            iso_pass += int(r.get("physical_pairs_passed", 0))
            iso_tot += len(pp) or 1
        for p in pp:
            renv = float((p.get("peak_penetration_mm") or {}).get("robot_environment", 0.0))
            max_renv = max(max_renv, renv)
            if not p.get("physical_pass"):
                loc = r.get("failure_location")
                err = r.get("first_runtime_error") or "no_err"
                fails.append(f"{r['subdir']}[P{p['stage']}:lift={p['true_max_lift_mm']:.1f}mm,xy={p['end_xy_error_mm']:.1f}mm,loc={loc},err={err[:48]}]")
        if not pp and r.get("error"):
            fails.append(f"{r['subdir']}[{r['error'][:60]}]")
    lines.append(f"## {d.name}: cont `{cont_pass}/{cont_tot}` | iso `{iso_pass}/{iso_tot}` | max_r_env `{max_renv:.2f}mm` ({data.get('wall_s')}s)")
    if fails:
        lines.append("- 失败特征: " + "; ".join(fails[:4]))
    else:
        lines.append("- 失败特征: 无 (全阶段物理通过)")
    lines.append("- 摘要路径: " + paths[0])
    for item in paths[1:]:
        lines.append(f"  - {item}")

if p1_dir.strip():
    pd = pathlib.Path(p1_dir)
    ps_p = pd / "PARALLEL_SUMMARY.json"
    if ps_p.is_file():
        ps = json.loads(ps_p.read_text())
        lines.append(f"## Pair1 十摆位+单腕复验 ({pd.name}): ok `{ps.get('succeeded')}/{ps.get('total_jobs')}`")
        lines.append(f"- 汇总路径: `{ps_p}`")
        for r in ps.get("results", []):
            kf = pd / r["subdir"] / "keyframes.png"
            rj = pd / r["subdir"] / "REPORT.json"
            xy_s, rel_s, renv_s = str(r.get("end_xy_mm")), "?", "?"
            if rj.is_file():
                rep = json.loads(rj.read_text())
                lsc = (rep.get("live_stage_checks") or [{}])[0]
                g = lsc.get("gates") or {}
                xy_v = lsc.get("end_xy_error_mm")
                renv_v = (lsc.get("peak_penetration_mm") or {}).get("robot_environment")
                xy_s = f"{xy_v:.2f}mm" if xy_v is not None else "None"
                rel_s = f"{bool(g.get('supported_release'))}/{bool(g.get('stable'))}"
                renv_s = f"{renv_v:.2f}mm" if renv_v is not None else "None"
            lines.append(f"- `{r['subdir']}`: t1={r.get('tier_1_passed')} xy={xy_s} rel/stab={rel_s} r_env={renv_s} | `{rj}` | `{kf}`")

if len(lines) > 50:
    lines = lines[:49] + [f"- ...(truncated from {len(lines)} lines to enforce <=50 line limit)"]
out_p.parent.mkdir(parents=True, exist_ok=True)
out_p.write_text("\n".join(lines) + "\n")
print(f"Wrote digest ({len(lines)} lines) -> {out_p}")
PY
}

check_full8_gate() {
  local sum_json="$1"
  python3 - "$sum_json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
by_sub = {r["subdir"]: r for r in data.get("results", [])}
req = [
    ("train_131_000_continuous_p1_4", 4),
    ("dev_131_001_continuous_p1_4", 4),
    ("dev_131_001_isolated_pair3", 1),
    ("dev_131_001_isolated_pair4", 1),
]
ok = True
max_renv = 0.0
for sub, need in req:
    r = by_sub.get(sub)
    if not r or r.get("status") != "ok" or r.get("first_runtime_error") is not None:
        ok = False
        continue
    if int(r.get("physical_pairs_passed", 0)) != need:
        ok = False
    for p in r.get("physical_pairs", []):
        max_renv = max(max_renv, float((p.get("peak_penetration_mm") or {}).get("robot_environment", 0.0)))
if max_renv > 0.005:
    ok = False
print("PASS" if ok else "FAIL")
PY
}

if [[ "$SELF_TEST" == "1" ]]; then
  TMP_DIR="$(mktemp -d)"
  trap 'rm -rf "$TMP_DIR"' EXIT
  EVAL_DIR="${TMP_DIR}/eval_full8"
  mkdir -p "${EVAL_DIR}/train_131_000_continuous_p1_4" "${EVAL_DIR}/dev_131_001_continuous_p1_4" \
           "${EVAL_DIR}/dev_131_001_isolated_pair3" "${EVAL_DIR}/dev_131_001_isolated_pair4"
  cat > "${EVAL_DIR}/FULL8_SUMMARY.json" <<'JSON'
{
  "wall_s": 120.5,
  "results": [
    {"subdir": "train_131_000_continuous_p1_4", "mode": "continuous", "status": "ok", "first_runtime_error": null, "physical_pairs_passed": 4, "physical_pairs": [{"stage": 1, "physical_pass": true, "true_max_lift_mm": 40.0, "end_xy_error_mm": 1.2, "peak_penetration_mm": {"robot_environment": 0.0}}]},
    {"subdir": "dev_131_001_continuous_p1_4", "mode": "continuous", "status": "ok", "first_runtime_error": null, "physical_pairs_passed": 3, "physical_pairs": [{"stage": 3, "physical_pass": false, "true_max_lift_mm": 2.0, "end_xy_error_mm": 80.0, "peak_penetration_mm": {"robot_environment": 0.0}}], "failure_location": "pair3"},
    {"subdir": "dev_131_001_isolated_pair3", "mode": "isolated", "status": "ok", "first_runtime_error": null, "physical_pairs_passed": 0, "physical_pairs": [{"stage": 3, "physical_pass": false, "true_max_lift_mm": 5.0, "end_xy_error_mm": 70.0, "peak_penetration_mm": {"robot_environment": 0.0}}], "failure_location": "pair3"},
    {"subdir": "dev_131_001_isolated_pair4", "mode": "isolated", "status": "ok", "first_runtime_error": null, "physical_pairs_passed": 1, "physical_pairs": [{"stage": 4, "physical_pass": true, "true_max_lift_mm": 35.0, "end_xy_error_mm": 3.1, "peak_penetration_mm": {"robot_environment": 0.0}}]}
  ]
}
JSON
  DIGEST_LOCAL="${TMP_DIR}/DIGEST.md"
  write_digest "SELF_TEST" "验证 FULL8_SUMMARY 解析与<=50行约束" "$EVAL_DIR" ""
  wc -l "$DIGEST_LOCAL"
  head -n 50 "$DIGEST_LOCAL"
  echo "Gate on fixture: $(check_full8_gate "${EVAL_DIR}/FULL8_SUMMARY.json")"
  exit 0
fi

if [[ -z "$TARGET_PID" ]]; then
  echo "Require TARGET_PID (via env TARGET_PID or --pid <PID>)" >&2
  exit 2
fi

if [[ "$MODE" == "remote" ]]; then
  echo "[$(ts)] Starting remote-host local watcher for PID=${TARGET_PID} (poll=${POLL_INTERVAL}s)"
  while kill -0 "$TARGET_PID" 2>/dev/null; do
    TAIL_TXT="$(tail -n 100 "$REMOTE_LOG" 2>/dev/null || true)"
    MATCHES="$(printf '%s\n' "$TAIL_TXT" | grep -E "$ERR_REGEX" || true)"
    if [[ -n "$MATCHES" ]]; then
      {
        echo "# ${RUN_TAG_UPPER} Watcher Alert ($(ts))"
        echo "PID=${TARGET_PID} log tail matched anomaly pattern:"
        printf '%s\n' "$MATCHES" | head -n 10
      } > "$ALERT_REMOTE"
      echo "[$(ts)] ALERT triggered -> $ALERT_REMOTE" >&2
      exit 1
    fi
    sleep "$POLL_INTERVAL"
  done

  echo "[$(ts)] PID=${TARGET_PID} exited; validating log tail & exports"
  TAIL_TXT="$(tail -n 100 "$REMOTE_LOG" 2>/dev/null || true)"
  MATCHES="$(printf '%s\n' "$TAIL_TXT" | grep -E "$ERR_REGEX" || true)"
  if [[ -n "$MATCHES" ]]; then
    {
      echo "# ${RUN_TAG_UPPER} Post-Exit Alert ($(ts))"
      printf '%s\n' "$MATCHES" | head -n 10
    } > "$ALERT_REMOTE"
    exit 1
  fi
  if ! verify_host_exports_local; then
    echo "# ${RUN_TAG_UPPER} Export Verification Failed ($(ts))" > "$ALERT_REMOTE"
    exit 1
  fi
  if ! "$LOCAL_PY" -c "import mujoco" 2>/dev/null; then
    {
      echo "# ${RUN_TAG_UPPER} Remote Export Verification Complete ($(ts))"
      echo "- 训练 PID=${TARGET_PID} 已正常结束，目标 checkpoint 校验完整。"
      echo "- 训练机无 MuJoCo，闭环仿真由本地评估端 watcher 自动执行并覆盖本摘要。"
    } > "$DIGEST_REMOTE"
    echo "[$(ts)] Remote exports verified; waiting for local MuJoCo watcher."
    exit 0
  fi
  exit 0
fi

echo "[$(ts)] Starting local watcher (mode=${MODE}) for ${REMOTE_HOST} PID=${TARGET_PID}"
while true; do
  PROBE="$(ssh -o BatchMode=yes -o ConnectTimeout=15 "$REMOTE_HOST" "if kill -0 ${TARGET_PID} 2>/dev/null; then echo ALIVE; else echo DEAD; fi; echo ---TAIL---; tail -n 100 '${REMOTE_LOG}' 2>/dev/null || true" 2>&1)"
  SSH_RC=$?
  if [[ "$SSH_RC" -ne 0 ]]; then
    echo "[$(ts)] SSH probe transient error (rc=${SSH_RC}); retrying in ${POLL_INTERVAL}s"
    sleep "$POLL_INTERVAL"
    continue
  fi
  STATE_LINE="$(printf '%s\n' "$PROBE" | head -n 1)"
  TAIL_TXT="$(printf '%s\n' "$PROBE" | sed '1,/^---TAIL---$/d')"
  MATCHES="$(printf '%s\n' "$TAIL_TXT" | grep -E "$ERR_REGEX" || true)"
  if [[ -n "$MATCHES" ]]; then
    write_digest "ALERT" "日志尾部命中异常关键字，已停止自动评测" "" ""
    scp -q "$DIGEST_LOCAL" "${REMOTE_HOST}:${DIGEST_REMOTE}" || true
    echo "[$(ts)] ALERT detected in log tail" >&2
    exit 1
  fi
  if [[ "$STATE_LINE" == "DEAD" ]]; then
    echo "[$(ts)] Remote PID=${TARGET_PID} exited; confirming clean step=${TARGET_STEPS} and exports..."
    break
  fi
  sleep "$POLL_INTERVAL"
done

if ! verify_remote_exports; then
  write_digest "FAILED_EXPORT" "训练退出但目标 checkpoint 或 step=${TARGET_STEPS} 校验失败" "" ""
  scp -q "$DIGEST_LOCAL" "${REMOTE_HOST}:${DIGEST_REMOTE}" || true
  exit 1
fi

EVAL_DIRS=()
PASS_EXPORT=""
PASS_TAG=""
P1_OUT=""
IFS=',' read -r -a CKPT_ITEMS <<< "$CKPT_SPECS"

RUN_WRAPPER=()
if command -v caffeinate >/dev/null 2>&1; then
  RUN_WRAPPER=(caffeinate -dims)
fi

for ITEM in "${CKPT_ITEMS[@]}"; do
  CKPT="${ITEM%%:*}"
  TAG="${ITEM##*:}"
  OUT_DIR="${EVAL_OUT_ROOT}/${RUN_TAG}_${TAG}_full8_physical_ema"
  EXPORT_PATH="${REMOTE_RUN_DIR}/${CKPT}"
  mkdir -p "$EVAL_OUT_ROOT"
  echo "[$(ts)] Running Full-8 physical eval on ${CKPT} (ema) -> ${OUT_DIR}"
  "${RUN_WRAPPER[@]}" "$LOCAL_PY" "$FULL8_SCRIPT" \
    --export "$EXPORT_PATH" \
    --output-root "$OUT_DIR" \
    --weights ema \
    --gpus 0,1,2,3 \
    --noise-avg 4 \
    --commit 8 \
    --host "$REMOTE_HOST" \
    --actor-timeout 1200 \
    --overwrite \
    --jobs train_131_000:continuous:1-4 dev_131_001:continuous:1-4 dev_131_001:isolated:3 dev_131_001:isolated:4 \
    > "${OUT_DIR}.log" 2>&1 || true
  EVAL_DIRS+=("$OUT_DIR")

  if [[ -f "${OUT_DIR}/FULL8_SUMMARY.json" ]] && [[ "$(check_full8_gate "${OUT_DIR}/FULL8_SUMMARY.json")" == "PASS" ]]; then
    PASS_EXPORT="$EXPORT_PATH"
    PASS_TAG="$TAG"
    echo "[$(ts)] GATE PASSED (8/8 phys=True, r_env=0.00mm) on ${CKPT}! Running Pair 1 10-pose + wrist-only..."
    P1_OUT="${EVAL_OUT_ROOT}/${RUN_TAG}_${TAG}_p1_10pose_wrist_ema"
    "${RUN_WRAPPER[@]}" "$LOCAL_PY" "$PARALLEL_SCRIPT" \
      --export "$EXPORT_PATH" \
      --output-root "$P1_OUT" \
      --cases dev_131_001 dev_131_002 dev_131_003 dev_131_004 dev_131_005 dev_131_006 dev_131_007 dev_131_008 dev_131_009 dev_131_010 \
      --weights ema \
      --spec "dev_131_001:ema:drop:dev_131_001_ema_wristonly" \
      --registration "$UNSEEN_REG" \
      --gpus 0,1,2,3 \
      --verify-mode full \
      --noise-avg 4 \
      --commit 8 \
      --host "$REMOTE_HOST" \
      --actor-timeout 1200 \
      --overwrite \
      > "${P1_OUT}.log" 2>&1 || true
    break
  fi
done

DIRS_CSV="$(IFS=,; echo "${EVAL_DIRS[*]}")"
if [[ -n "$PASS_EXPORT" ]]; then
  write_digest "GATE_PASSED" "已通过 8/8 (robot_env=0.00mm) [${PASS_TAG}] 并完成 Pair 1 十摆位+单腕复验" "$DIRS_CSV" "$P1_OUT"
else
  write_digest "EVAL_DONE_NO_8OF8" "已完成门控评测，未达 8/8 门控" "$DIRS_CSV" ""
fi
scp -q "$DIGEST_LOCAL" "${REMOTE_HOST}:${DIGEST_REMOTE}" || true
echo "[$(ts)] Watcher finished."
