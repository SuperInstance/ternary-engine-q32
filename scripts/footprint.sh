#!/usr/bin/env bash
# Rust crate footprint on Cortex-M33 (thumbv8m.main-none-eabihf), release opt=s.
# Extracts the rlib object and reports section sizes with the arm-zephyr toolchain.
set -u
cd "$(dirname "$0")/.."
TARGET=thumbv8m.main-none-eabihf
TOOLS=/home/proart/.arduino15/packages/zephyr/tools/arm-zephyr-eabi/1.0.1/bin
export PATH="$TOOLS:$PATH"
WORK=scratch/footprint
mkdir -p "$WORK"

cargo build --release --target "$TARGET" 2>&1 | tail -n 2
( cd "$WORK" && ar x "../../target/$TARGET/release/libternary_engine.rlib" )
OBJ=$(ls "$WORK"/*.rcgu.o 2>/dev/null | head -n 1)
if [ -z "$OBJ" ]; then
  echo "no .rcgu.o found in $WORK"; exit 1
fi

echo
echo "== Berkeley size =="
arm-zephyr-eabi-size "$OBJ"
echo
echo "== flash (text+rodata+exidx) / RAM (data+bss) =="
arm-zephyr-eabi-size -A "$OBJ" | python3 -c '
import sys
p={"text":0,"rodata":0,"exidx":0,"data":0,"bss":0}
for line in sys.stdin:
    f=line.split()
    if len(f)>=2:
        s=f[0]
        try: n=int(f[1])
        except ValueError: continue
        if s.startswith(".text"): p["text"]+=n
        elif s.startswith(".rodata"): p["rodata"]+=n
        elif s.startswith(".ARM.exidx"): p["exidx"]+=n
        elif s.startswith(".data"): p["data"]+=n
        elif s.startswith(".bss"): p["bss"]+=n
print(p)
print("flash=", p["text"]+p["rodata"]+p["exidx"], "B  RAM=", p["data"]+p["bss"], "B")
'
