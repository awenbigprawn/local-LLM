#!/usr/bin/env python3
"""Watch the GPU in the terminal: utilization, memory activity, PCIe traffic and power as curves.

Usage: scripts/gpu_monitor.py [--interval 1] [--gpu 0] [--csv FILE]      (Ctrl+C to quit)

Reads the counters the NVIDIA driver already keeps (NVML, via ctypes; standard library only),
so it puts no work on the GPU and doesn't slow down what runs there. It runs at low CPU
priority and asks the driver once per interval.

What the numbers mean (they are easy to misread):
  GPU 利用率   share of the time in which at least one kernel was running. 100% does NOT mean
              every SM is busy: one small kernel on 1 of the SMs also counts as 100%.
  显存忙碌     share of the time the memory controller was reading/writing. A duty cycle, not
              bytes per second / peak bandwidth: 30% does not mean 70% of the bandwidth is free.
  PCIe        host -> GPU traffic (GB/s, and % of what the current link can carry). With MoE
              experts kept in RAM (--n-cpu-moe), this is where they are uploaded to the GPU.
              The driver measures it over 20 ms per reading, so it is jumpy.
  功耗         power draw / power limit. The best cheap hint of how much of the chip is
              actually working: busy SMs draw power, idle ones barely do.
How many SMs are busy right now is not reported for this GPU: the driver only has that
(GPM metrics) on Hopper and newer, or through DCGM's profiling counters.
"""

import argparse
import collections
import csv
import ctypes as C
import os
import re
import shutil
import signal
import sys
import time
import unicodedata

# ---------------------------------------------------------------- NVML (driver) bindings

nvml = C.CDLL("libnvidia-ml.so.1")


class _Util(C.Structure):
    _fields_ = [("gpu", C.c_uint), ("memory", C.c_uint)]


class _Mem(C.Structure):
    _fields_ = [("total", C.c_ulonglong), ("free", C.c_ulonglong), ("used", C.c_ulonglong)]


class _Sample(C.Structure):
    _fields_ = [("timeStamp", C.c_ulonglong), ("value", C.c_ulonglong)]  # value: 8-byte union


class _ProcUtil(C.Structure):
    _fields_ = [("pid", C.c_uint), ("timeStamp", C.c_ulonglong), ("smUtil", C.c_uint),
                ("memUtil", C.c_uint), ("encUtil", C.c_uint), ("decUtil", C.c_uint)]


class _ProcInfo(C.Structure):
    _fields_ = [("pid", C.c_uint), ("usedGpuMemory", C.c_ulonglong),
                ("gpuInstanceId", C.c_uint), ("computeInstanceId", C.c_uint)]


def _check(ret, what):
    if ret != 0:
        msg = nvml.nvmlErrorString
        msg.restype = C.c_char_p
        raise RuntimeError(f"{what}: {msg(ret).decode()}")


def _uint(fn, h, *args):
    v = C.c_uint()
    return v.value if fn(h, *args, C.byref(v)) == 0 else None


GPU_UTIL_SAMPLES, MEM_UTIL_SAMPLES = 1, 2          # nvmlSamplingType_t
NVML_ERROR_INSUFFICIENT_SIZE, NVML_ERROR_NOT_FOUND = 7, 6


def samples(h, kind, since_us):
    """Utilization samples (%) the driver recorded after since_us (it keeps several per
    second): smoother than one reading per interval. Returns [(timestamp_us, value)]."""
    vtype, n = C.c_int(), C.c_uint(0)
    ret = nvml.nvmlDeviceGetSamples(h, kind, C.c_ulonglong(since_us), C.byref(vtype), C.byref(n), None)
    if ret not in (0, NVML_ERROR_INSUFFICIENT_SIZE) or n.value == 0:
        return []
    buf = (_Sample * n.value)()
    if nvml.nvmlDeviceGetSamples(h, kind, C.c_ulonglong(since_us), C.byref(vtype), C.byref(n), buf) != 0:
        return []
    return [(s.timeStamp, s.value & 0xFFFFFFFF) for s in buf[:n.value] if s.timeStamp > since_us]


def processes(h, since_us):
    """[(pid, name, used VRAM bytes, SM % in the last interval)] of compute processes."""
    n = C.c_uint(0)
    nvml.nvmlDeviceGetComputeRunningProcesses_v3(h, C.byref(n), None)
    procs = {}
    if n.value:
        buf = (_ProcInfo * (n.value + 4))()
        n = C.c_uint(n.value + 4)
        if nvml.nvmlDeviceGetComputeRunningProcesses_v3(h, C.byref(n), buf) == 0:
            for p in buf[:n.value]:
                procs[p.pid] = [p.usedGpuMemory, None]
    m = C.c_uint(0)
    if nvml.nvmlDeviceGetProcessUtilization(h, None, C.byref(m), C.c_ulonglong(since_us)) == NVML_ERROR_INSUFFICIENT_SIZE:
        ubuf = (_ProcUtil * m.value)()
        if nvml.nvmlDeviceGetProcessUtilization(h, ubuf, C.byref(m), C.c_ulonglong(since_us)) == 0:
            for u in ubuf[:m.value]:
                if u.pid in procs:
                    procs[u.pid][1] = max(procs[u.pid][1] or 0, u.smUtil)
    out = []
    for pid, (mem, sm) in procs.items():
        try:
            name = open(f"/proc/{pid}/comm").read().strip()
        except OSError:
            name = "?"
        out.append((pid, name, mem, sm))
    return sorted(out, key=lambda r: -r[2])


def sm_count(index):
    """Number of SMs and CUDA cores, from the CUDA driver. cuInit + attribute queries
    create no context and allocate nothing on the GPU."""
    try:
        cu = C.CDLL("libcuda.so.1")
        dev, sms, major, minor = C.c_int(), C.c_int(), C.c_int(), C.c_int()
        if cu.cuInit(0) or cu.cuDeviceGet(C.byref(dev), index):
            return None
        cu.cuDeviceGetAttribute(C.byref(sms), 16, dev)    # CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
        cu.cuDeviceGetAttribute(C.byref(major), 75, dev)  # COMPUTE_CAPABILITY_MAJOR
        cu.cuDeviceGetAttribute(C.byref(minor), 76, dev)  # COMPUTE_CAPABILITY_MINOR
        per_sm = {(7, 5): 64, (8, 0): 64, (8, 6): 128, (8, 7): 128, (8, 9): 128, (9, 0): 128}
        cores = per_sm.get((major.value, minor.value))
        return sms.value, (sms.value * cores if cores else None), f"{major.value}.{minor.value}"
    except OSError:
        return None


PCIE_LANE_GBPS = {1: 0.25, 2: 0.5, 3: 0.985, 4: 1.969, 5: 3.938, 6: 7.877}  # per lane, per direction


def pcie(h):
    """(GB/s host->GPU, GB/s GPU->host, link generation, link width). The driver samples 20 ms
    per call (blocking), so take two host->GPU readings for a steadier value. A laptop GPU
    slows its link down when idle, so the link is read every time."""
    v = C.c_uint()
    rx = []
    for _ in range(2):
        if nvml.nvmlDeviceGetPcieThroughput(h, 1, C.byref(v)) == 0:   # NVML_PCIE_UTIL_RX_BYTES, KB/s
            rx.append(v.value / 1e6)
    tx = v.value / 1e6 if nvml.nvmlDeviceGetPcieThroughput(h, 0, C.byref(v)) == 0 else None
    return (sum(rx) / len(rx) if rx else None, tx,
            _uint(nvml.nvmlDeviceGetCurrPcieLinkGeneration, h), _uint(nvml.nvmlDeviceGetCurrPcieLinkWidth, h))


# ---------------------------------------------------------------- drawing

BLOCKS = " ▁▂▃▄▅▆▇█"
RESET, DIM, BOLD = "\033[0m", "\033[2m", "\033[1m"


def color(v):
    return "\033[32m" if v < 50 else "\033[33m" if v < 85 else "\033[31m"


def chart(title, values, height, width, now, now_text=None):
    """A bar chart of percentages, newest on the right, one column per interval."""
    vals = list(values)[-width:]
    vals = [None] * (width - len(vals)) + vals
    lines = [f"{BOLD}{title}{RESET}  {color(now)}{now_text or f'{now:5.1f}%'}{RESET}"]
    for row in range(height, 0, -1):
        label = {height: "100", (height + 1) // 2: " 50", 1: "  0"}.get(row, "   ")
        cells = []
        for v in vals:
            if v is None:
                cells.append(" ")
                continue
            eighths = round(v / 100 * height * 8) - (row - 1) * 8
            ch = BLOCKS[max(0, min(8, eighths))]
            cells.append(color(v) + ch + RESET if ch != " " else (DIM + "·" + RESET if row == 1 else " "))
        lines.append(f"{DIM}{label}│{RESET}{''.join(cells)}")
    return lines


_TOKEN = re.compile(r"(\033\[[0-9;?]*[A-Za-z])|(.)", re.S)


def fit(line, cols):
    """Cut a line to `cols` screen columns. Color codes take no room and CJK characters two;
    cutting by len() would chop colored lines short, or in the middle of a color code."""
    out, used = [], 0
    for m in _TOKEN.finditer(line):
        if m.group(1):
            out.append(m.group(1))
            continue
        w = 2 if unicodedata.east_asian_width(m.group(2)) in "WF" else 1
        if used + w > cols:
            break
        out.append(m.group(2))
        used += w
    return "".join(out) + RESET


def human(nbytes):
    return f"{nbytes / 2**30:.1f} GiB"


# ---------------------------------------------------------------- main loop

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--interval", type=float, default=1.0, help="刷新间隔（秒，默认 1）")
    ap.add_argument("--gpu", type=int, default=0, help="第几块 GPU（默认 0）")
    ap.add_argument("--csv", help="同时把每次的读数追加到这个 CSV 文件")
    args = ap.parse_args()

    os.nice(10)  # never compete with the programs we are watching
    _check(nvml.nvmlInit_v2(), "nvmlInit")
    h = C.c_void_p()
    _check(nvml.nvmlDeviceGetHandleByIndex_v2(args.gpu, C.byref(h)), "GPU")
    name = C.create_string_buffer(96)
    nvml.nvmlDeviceGetName(h, name, 96)
    sm = sm_count(args.gpu)
    max_sm_clock = _uint(nvml.nvmlDeviceGetMaxClockInfo, h, 1)          # NVML_CLOCK_SM

    writer = None
    if args.csv:
        new = not os.path.exists(args.csv)
        f = open(args.csv, "a", newline="")
        writer = csv.writer(f)
        if new:
            writer.writerow(["time", "gpu_util", "mem_util", "power_w", "sm_clock_mhz", "temp_c", "vram_used_gib",
                             "pcie_rx_gbps", "pcie_tx_gbps"])

    hist = collections.defaultdict(lambda: collections.deque(maxlen=1000))
    last_us = int(time.time() * 1e6) - int(args.interval * 1e6)
    sys.stdout.write("\033[?1049h\033[?25l")  # alternate screen, hide cursor
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        while True:
            t0 = time.time()
            now_us = int(t0 * 1e6)
            g = [v for _, v in samples(h, GPU_UTIL_SAMPLES, last_us)]
            m = [v for _, v in samples(h, MEM_UTIL_SAMPLES, last_us)]
            if not g or not m:  # driver without sample buffers: one reading per interval
                u = _Util()
                nvml.nvmlDeviceGetUtilizationRates(h, C.byref(u))
                g, m = g or [u.gpu], m or [u.memory]
            gpu, mem = sum(g) / len(g), sum(m) / len(m)
            power = (_uint(nvml.nvmlDeviceGetPowerUsage, h) or 0) / 1000
            # read every time: laptops move the limit with temperature (e.g. 55 W hot, 90 W cool)
            power_limit = (_uint(nvml.nvmlDeviceGetEnforcedPowerLimit, h) or 0) / 1000
            power_pct = 100 * power / power_limit if power_limit else 0
            clock = _uint(nvml.nvmlDeviceGetClockInfo, h, 1)
            temp = _uint(nvml.nvmlDeviceGetTemperature, h, 0)
            vram = _Mem()
            nvml.nvmlDeviceGetMemoryInfo(h, C.byref(vram))
            procs = processes(h, last_us)
            rx, tx, gen, lanes = pcie(h)
            link = PCIE_LANE_GBPS.get(gen, 0) * (lanes or 0)
            pcie_pct = 100 * rx / link if rx is not None and link else 0
            last_us = now_us
            for k, v in (("gpu", gpu), ("mem", mem), ("pwr", power_pct), ("pcie", pcie_pct)):
                hist[k].append(v)
            if writer:
                writer.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), f"{gpu:.1f}", f"{mem:.1f}",
                                 f"{power:.1f}", clock, temp, f"{vram.used / 2**30:.2f}",
                                 "" if rx is None else f"{rx:.2f}", "" if tx is None else f"{tx:.2f}"])
                f.flush()

            cols, rows = shutil.get_terminal_size((100, 40))
            width = max(10, cols - 6)
            spare = rows - 15 - min(len(procs), 4)
            h_gpu = max(3, min(12, spare // 2))
            h_small = max(0, min(6, (spare - h_gpu) // 3))
            out = [f"{BOLD}{name.value.decode()}{RESET}   " + (
                f"{sm[0]} 个 SM（{sm[1]} 个 CUDA 核心，计算能力 {sm[2]}）" if sm and sm[1] else
                f"{sm[0]} 个 SM" if sm else "")]
            out.append(f"{DIM}每格 {args.interval:g} 秒，最右边是现在；Ctrl+C 退出{RESET}")
            out += chart("GPU 利用率（有核函数在跑的时间占比）", hist["gpu"], h_gpu, width, gpu)
            if h_small:
                out += chart("显存忙碌（读写的时间占比，不是带宽占比）", hist["mem"], h_small, width, mem)
                out += chart(f"PCIe 内存→GPU（Gen{gen} x{lanes}，上限约 {link:.1f} GB/s）", hist["pcie"],
                             h_small, width, pcie_pct,
                             None if rx is None else f"{rx:5.2f} GB/s（{pcie_pct:.0f}%）" + (
                                 "" if tx is None else f"{RESET}{DIM}   反方向 GPU→内存 {tx:.2f} GB/s"))
                out += chart(f"功耗（占上限 {power_limit:.0f} W）", hist["pwr"], h_small, width, power_pct)
            out.append("")
            out.append(f"功耗 {power:5.1f} W   SM 频率 {clock} / {max_sm_clock} MHz   温度 {temp}°C   "
                       f"显存 {human(vram.used)} / {human(vram.total)}")
            if sm:
                out.append(f"{DIM}SM 忙/闲：这张卡的驱动查不到。利用率 100% 也可能只有部分 SM 在忙，功耗更能反映实际负载。{RESET}")
            if procs:
                out.append(f"{BOLD}使用 GPU 的进程{RESET}")
                for pid, pname, pmem, psm in procs[:4]:
                    out.append(f"  {pid:>7}  {pname[:20]:20s}  显存 {human(pmem):>9}  "
                               f"{'' if psm is None else f'SM 时间占比 {psm}%'}")
            sys.stdout.write("\033[H\033[2J" + "\n".join(fit(line, cols) for line in out[:rows - 1]))
            sys.stdout.flush()
            time.sleep(max(0.05, args.interval - (time.time() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\033[?25h\033[?1049l")
        nvml.nvmlShutdown()


if __name__ == "__main__":
    main()
