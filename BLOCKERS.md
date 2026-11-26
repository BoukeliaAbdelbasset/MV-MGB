# Blockers & Environment Constraints Log (Constitutional Law 1)

## Active Hardware Sensor Permission Block: Intel RAPL (`package-0`)

- **Component:** Direct CPU package electrical power & energy profiling (`scripts/phase2/run_calibration_openset_triage_hw_xai.py --part hw`, target metric: `hardware_profiling.energy_per_100k_seqs.mv_mgb`).
- **Observed Error:** `PermissionError` reading `/sys/class/powercap/intel-rapl:0/energy_uj` (also `/sys/class/powercap/intel-rapl:0:0/energy_uj`, `/sys/class/powercap/intel-rapl:0:1/energy_uj`).
- **Root Cause Verified:**
  - `/sys/class/powercap/intel-rapl:0/energy_uj` has Linux kernel permissions `-r-------- 1 root root` (`0400 root:root`).
  - `/proc/sys/kernel/perf_event_paranoid` is `4` and `/sys/class/hwmon/` exposes no CPU package power sensor.
  - Non-interactive `sudo -n true` is unavailable, and bypassing OS permission checks is strictly prohibited.
- **Handling Under Constitutional Law 1:**
  - No CPU wattage (`W`) or CPU energy (`kWh / 100k` or `uJ / seq`) has been fabricated, estimated from TDP, or carried over from stale R0 drafts.
  - `artifacts/raw/hardware_profile.json` and `artifacts/results_master.json` record `"sensor": "intel_rapl_blocked_permission_denied"` with `null` values for CPU package energy.
  - All GPU energy metrics (`ncrna_deep`, `transformer`, `rinalmo_micro`, `rnafm`) were legitimately measured directly on hardware via `pynvml` (`RTX A2000 12GB`), and all CPU latencies/throughputs (`B=1` stages, 10k batch streaming, and 4-core `taskset -c 0-3` edge cap with `3.261 GB` peak RSS) are empirically measured and reported.
- **Unblock Action (Requires Workstation Root Privilege):**
  - Run `sudo chmod a+r /sys/class/powercap/intel-rapl:0/energy_uj` and re-execute `python -u scripts/phase2/run_calibration_openset_triage_hw_xai.py --part hw`, `python scripts/compile_master_registry.py`, and `python tests/audit_invariants.py --master artifacts/results_master.json`.

