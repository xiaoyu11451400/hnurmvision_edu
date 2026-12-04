#!/usr/bin/env bash
# 自动开火测试：启动仿真器 + 自瞄程序，按 F8/F6/F7/F9 跑指定靶型并导出计分。
#
# 用法:
#   scripts/auto_fire_test.sh <static|translating|rotating|all> [时长秒] [--speed <m/s>]
#
# 示例:
#   scripts/auto_fire_test.sh translating 30
#   scripts/auto_fire_test.sh all 15
#   scripts/auto_fire_test.sh translating 30 --speed 1.0   # 考核的 1 m/s 往复
#
# 说明:
#   - 会临时生成 /tmp/auto_fire_config.yaml（allow_fire: true），不改仓库配置；
#   - --speed 会临时修改 simulation/simulator/config.toml 的往复速度，退出时自动恢复；
#   - 结果（日志 + 计分 JSON）写到 simulation/log/auto_fire/<时间戳>/；
#   - 需要图形界面（DISPLAY），按键优先用 /tmp/xinject/xinject，其次 xdotool。
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
SIM_ROOT="$ROOT/simulation"
SIM_DIR="$SIM_ROOT/simulator"
TRAINING="$ROOT/build/training"
BASE_CONFIG="$ROOT/configs/simulation.yaml"
FIRE_CONFIG="/tmp/auto_fire_config.yaml"
CONFIG_BACKUP=""

TARGET=""
DURATION=30
SPEED=""

usage() {
  sed -n '2,16p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  exit 1
}

target_index() {
  case "$1" in
    static) echo 0 ;;
    translating) echo 1 ;;
    rotating) echo 2 ;;
    *) return 1 ;;
  esac
}

# ---------- 参数 ----------
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage ;;
    --speed) SPEED="${2:?--speed 需要数值}"; shift 2 ;;
    --speed=*) SPEED="${1#--speed=}"; shift ;;
    *)
      if [[ -z "$TARGET" ]]; then TARGET="$1"
      elif [[ "$DURATION" == "30" && "$1" =~ ^[0-9]+$ ]]; then DURATION="$1"
      else echo "未知参数: $1" >&2; usage
      fi
      shift ;;
  esac
done

[[ -n "$TARGET" ]] || usage
[[ "$TARGET" == "all" || -n "$(target_index "$TARGET" 2>/dev/null || true)" ]] || {
  echo "靶型必须是 static / translating / rotating / all" >&2; usage; }
[[ -x "$TRAINING" ]] || { echo "找不到 $TRAINING，请先构建：cmake --build build -j" >&2; exit 1; }
[[ -f "$BASE_CONFIG" ]] || { echo "找不到 $BASE_CONFIG" >&2; exit 1; }
[[ -n "${DISPLAY:-}" ]] || { echo "没有 DISPLAY，无法操作仿真窗口" >&2; exit 1; }

# ---------- 按键注入 ----------
key_tool=""
if [[ -x /tmp/xinject/xinject ]]; then
  key_tool="xinject"
elif command -v xdotool >/dev/null 2>&1; then
  key_tool="xdotool"
else
  echo "需要 /tmp/xinject/xinject 或 xdotool 来发送 F 键" >&2
  exit 1
fi

send_key() {
  if [[ "$key_tool" == "xinject" ]]; then
    /tmp/xinject/xinject focus daedalus >/dev/null 2>&1 || true
    /tmp/xinject/xinject key "$1"
  else
    local win
    win=$(xdotool search --name daedalus | head -n1)
    [[ -n "$win" ]] || { echo "找不到 daedalus 窗口" >&2; return 1; }
    xdotool windowactivate --sync "$win" key "$1"
  fi
}

cleanup() {
  pkill -x training >/dev/null 2>&1 || true
  sleep 0.3
  pkill -x daedalus >/dev/null 2>&1 || true
  if [[ -n "$CONFIG_BACKUP" && -f "$CONFIG_BACKUP" ]]; then
    cp "$CONFIG_BACKUP" "$SIM_DIR/config.toml"
    rm -f "$CONFIG_BACKUP"
  fi
}
trap cleanup EXIT INT TERM

# ---------- 配置 ----------
sed 's/^allow_fire: false/allow_fire: true/' "$BASE_CONFIG" > "$FIRE_CONFIG"

if [[ -n "$SPEED" ]]; then
  # 往复峰值速度 v = A * 2π/T，按 config.toml 里的周期换算振幅。
  period=$(awk -F'=' '/^[[:space:]]*translation_period[[:space:]]*=/{gsub(/[[:space:]]/,"",$2); print $2}' "$SIM_DIR/config.toml")
  period=${period:-4.0}
  amplitude=$(awk -v v="$SPEED" -v t="$period" 'BEGIN{printf "%.5f", v*t/(2*3.141592653589793)}')
  CONFIG_BACKUP=$(mktemp /tmp/sim_config.XXXXXX.toml)
  cp "$SIM_DIR/config.toml" "$CONFIG_BACKUP"
  sed -i -E "s/^([[:space:]]*translation_amplitude[[:space:]]*=[[:space:]]*)[0-9.]+/\1${amplitude}/" "$SIM_DIR/config.toml"
  echo "往复峰值速度 ${SPEED} m/s -> 振幅 ${amplitude} m (周期 ${period} s)"
fi

OUT="$SIM_ROOT/log/auto_fire/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
echo "结果目录: $OUT"

# ---------- 启动 ----------
pkill -x training >/dev/null 2>&1 || true
pkill -x daedalus >/dev/null 2>&1 || true
sleep 1

echo "启动仿真器..."
nohup "$ROOT/scripts/run_simulator.sh" > "$OUT/sim.log" 2>&1 &
sleep 10

echo "启动自瞄程序..."
nohup bash -c "source /opt/ros/humble/setup.bash; \
  source '$SIM_ROOT/install_interfaces/setup.bash'; \
  export ROS_DOMAIN_ID=89; \
  exec '$TRAINING' '$FIRE_CONFIG'" > "$OUT/train.log" 2>&1 &
sleep 8

# ---------- 逐项测试 ----------
run_one() {
  local name="$1" index="$2"
  echo "=== $name (${DURATION}s) ==="
  send_key F8; sleep 0.5
  for ((i = 0; i < index; ++i)); do send_key F6; sleep 0.5; done
  # 考核规则：切换靶后给 2 s 重建瞄准模型，期间不计 DPS。
  sleep 2
  send_key F7
  sleep "$DURATION"
  send_key F7; sleep 0.5
  send_key F9; sleep 1

  local scores="$SIM_DIR/training_scores.json"
  if [[ -f "$scores" ]]; then
    cp "$scores" "$OUT/scores_${name}.json"
    python3 - "$OUT/scores_${name}.json" "$name" <<'PY'
import json, sys
path, name = sys.argv[1], sys.argv[2]
names = {0: "static", 1: "translating", 2: "rotating"}
data = json.load(open(path))
rows = [t for t in data.get("targets", []) if t.get("shots", 0) > 0]
if not rows:
    print(f"{name}: 没有计分记录（检查 allow_fire / 窗口焦点）")
for t in rows:
    actual = names.get(t.get("target"), f"target{t.get('target')}")
    if actual != name:
        print(f"警告: 请求 {name}，但仿真计分实际是 {actual}（F6 按键可能未生效），"
              f"本次结果按 {actual} 计")
    print(f"{name}({actual}): shots={t['shots']} hits={t['hits']} "
          f"acc={t['accuracy_percent']:.1f}% dps={t['dps']:.1f} "
          f"off_target={t['off_target']} test={t['test_seconds']:.1f}s")
PY
  else
    echo "$name: 未找到 training_scores.json（F9 导出失败？）"
  fi
}

if [[ "$TARGET" == "all" ]]; then
  run_one static 0
  run_one translating 1
  run_one rotating 2
else
  run_one "$TARGET" "$(target_index "$TARGET")"
fi

echo "=== 完成 ==="
echo "日志:   $OUT/sim.log, $OUT/train.log"
echo "计分:   $OUT/scores_*.json"
echo "调试:   grep '\[gate\]\|\[lesson05\]' $OUT/train.log"
