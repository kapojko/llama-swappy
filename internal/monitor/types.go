// Package monitor implements the optional hardware heartbeat of
// llama-swappy: periodic sampling of GPUs, CPU, RAM and disk devices,
// JSONL logging with daily rotation, and the /llama-swappy/monitor
// endpoint payload (current values, last-minute averages, daily and
// weekly maxima).
//
// The design follows the fail-safe doctrine of the strata-monitor
// heartbeat this feature is modeled after: a probe failure never kills
// the sampler — the affected field is simply omitted from that sample.
// Backends are per-platform (NVML on Windows, sysfs on Linux) and are
// only constructed when monitoring is enabled in the config, so a
// disabled monitor performs no hardware access at all.
package monitor

import "time"

// RecordType is the JSON "type" discriminator of JSONL log records.
type RecordType = string

// SampleType marks a periodic sample record in the JSONL log.
const SampleType RecordType = "sample"

// ModelLoadedType and ModelUnloadedType are the record types written
// when the model manager loads or unloads a model, so the hardware
// log also carries the application-side timeline.
const (
	ModelLoadedType   = "model_loaded"
	ModelUnloadedType = "model_unloaded"
)

// GPUSample is one GPU's state at a sample instant. Fields the
// platform or driver does not provide are nil and omitted from JSON.
// AMD (sysfs): TempC is the edge sensor, JunctionTempC and MemTempC
// the junction and memory sensors; FanRPM is the raw fan tachometer
// and FanPct the commanded duty (hwmon pwm1, 0-255, as percent);
// ID is the stable identity (unique_id, else the PCI slot address).
// NVIDIA (NVML): TempC is the GPU sensor, MemTempC the memory sensor
// when reported, FanPct the fan duty in percent (NVML has no RPM
// query), ID the device UUID. SMClk*/MemClk* are the current and
// maximum core/memory clocks — the pair is the throttle witness
// (current far below max under 100% load means clock- or
// power-capping).
type GPUSample struct {
	Index         int      `json:"index"`
	ID            string   `json:"id,omitempty"`
	Name          string   `json:"name"`
	TempC         *float64 `json:"tempC,omitempty"`
	JunctionTempC *float64 `json:"junctionTempC,omitempty"`
	MemTempC      *float64 `json:"memTempC,omitempty"`
	UtilPct       *float64 `json:"utilPct,omitempty"`
	VRAMUsedMiB   *uint64  `json:"vramUsedMiB,omitempty"`
	VRAMTotalMiB  *uint64  `json:"vramTotalMiB,omitempty"`
	PowerW        *float64 `json:"powerW,omitempty"`
	FanRPM        *int     `json:"fanRpm,omitempty"`
	FanPct        *float64 `json:"fanPct,omitempty"`
	FanRpmDelta   *int     `json:"fanRpmDelta,omitempty"`
	SMClkMHz      *uint32  `json:"smClkMHz,omitempty"`
	SMClkMaxMHz   *uint32  `json:"smClkMaxMHz,omitempty"`
	MemClkMHz     *uint32  `json:"memClkMHz,omitempty"`
	MemClkMaxMHz  *uint32  `json:"memClkMaxMHz,omitempty"`
}

// CPUSample is the CPU state. Name is the processor model string
// (read once and cached — it never changes while the process runs).
// UtilPct is the overall utilization across all cores (not load
// average, so it is portable). TempC is the hottest package sensor
// where the platform exposes one.
type CPUSample struct {
	Name    string   `json:"name,omitempty"`
	UtilPct *float64 `json:"utilPct,omitempty"`
	TempC   *float64 `json:"tempC,omitempty"`
}

// RAMSample is main memory and swap usage.
type RAMSample struct {
	UsedMiB      *uint64 `json:"usedMiB,omitempty"`
	TotalMiB     *uint64 `json:"totalMiB,omitempty"`
	SwapUsedMiB  *uint64 `json:"swapUsedMiB,omitempty"`
	SwapTotalMiB *uint64 `json:"swapTotalMiB,omitempty"`
}

// DiskKind is the interface family of a disk. The value is a plain
// string (not a typed constant) so consumers can compare it without
// importing anything; unknown buses are reported as "unknown" rather
// than guessed.
const (
	// DiskKindNVMe is an NVMe namespace (Linux nvmeXnY, Windows with
	// STORAGE_BUS_TYPE BusTypeNvme).
	DiskKindNVMe = "nvme"
	// DiskKindSATA is an SATA/ATA disk (Linux sdX, Windows
	// BusTypeSata/BusTypeAta).
	DiskKindSATA = "sata"
	// DiskKindUnknown is a disk whose bus type the platform did not
	// reveal (or a bus outside the nvme/sata families).
	DiskKindUnknown = "unknown"
)

// DiskSample is one disk device: its interface family, its product
// model where the platform exposes it, its temperature where the
// platform exposes it without privileges, whether it is a rotating
// disk (HDD) where the platform knows, and the read/write throughput
// since the previous sample. Fields the platform does not provide are
// nil/empty and omitted; the device itself is always listed once it is
// detected, so a machine with an unreadable sensor still shows the
// disk.
type DiskSample struct {
	Name       string   `json:"name"`
	Kind       string   `json:"kind"`
	Model      string   `json:"model,omitempty"`
	TempC      *float64 `json:"tempC,omitempty"`
	Rotational *bool    `json:"rotational,omitempty"`
	ReadBps    *float64 `json:"readBps,omitempty"`
	WriteBps   *float64 `json:"writeBps,omitempty"`
}

// Sample is one full heartbeat: all GPUs, the CPU, RAM, all disk
// devices and the model the proxy itself has loaded ("idle" when the
// loader is up with nothing loaded). It is the unit stored in the
// JSONL log and served by the monitor endpoint.
type Sample struct {
	Type  RecordType   `json:"type"`
	TS    time.Time    `json:"ts"`
	GPUs  []GPUSample  `json:"gpus,omitempty"`
	CPU   *CPUSample   `json:"cpu,omitempty"`
	RAM   *RAMSample   `json:"ram,omitempty"`
	Disks []DiskSample `json:"disks,omitempty"`
	Model string       `json:"model"`
}

// FanStats is one GPU's fan activity over a statistics window,
// computed at read time from the sample sequence (never stored in
// the JSONL log): Switches counts the 0 <-> nonzero RPM transitions
// between consecutive samples — the start/stop cycling that should
// stay in the tens per day, not the hundreds — and FanOnSeconds is
// the time-weighted total spinning time. Only GPUs that reported a
// fan tachometer at least once get a row, so machines without RPM
// (NVML) have no fan stats at all.
type FanStats struct {
	Index        int     `json:"index"`
	ID           string  `json:"id,omitempty"`
	Switches     int     `json:"switches"`
	FanOnSeconds float64 `json:"fanOnSeconds"`
}

// AppStartedType marks the application start record in the JSONL log.
const AppStartedType RecordType = "app_started"

// PoweroffInitiatedType and PoweroffFailedType mark the records
// written when the idle poweroff command is executed or fails;
// PoweroffResetType the record written when the counter is reset to
// the just-started state (POST /llama-swappy/reset).
const (
	PoweroffInitiatedType RecordType = "poweroff_initiated"
	PoweroffFailedType    RecordType = "poweroff_failed"
	PoweroffResetType     RecordType = "poweroff_reset"
)

// ModelEvent is an application-side record in the JSONL log: a model
// was loaded or unloaded (swap, idle TTL, crash, shutdown or manual
// unload — the log does not distinguish, the timestamps line up with
// the proxy's own stderr log).
type ModelEvent struct {
	Type  string    `json:"type"` // ModelLoadedType | ModelUnloadedType
	TS    time.Time `json:"ts"`
	Model string    `json:"model"`
}

// AppStarted is the record written once when the application starts.
type AppStarted struct {
	Type    RecordType `json:"type"`
	TS      time.Time  `json:"ts"`
	Version string     `json:"version"`
}

// PoweroffAction is the record written when the idle poweroff command
// is executed (poweroff_initiated) or fails (poweroff_failed, with the
// error; counting stops after a failure).
type PoweroffAction struct {
	Type    RecordType `json:"type"` // PoweroffInitiatedType | PoweroffFailedType
	TS      time.Time  `json:"ts"`
	Command string     `json:"command"`
	Error   string     `json:"error,omitempty"`
}

// PoweroffReset is the record written when POST /llama-swappy/reset
// returns the idle poweroff counter to the just-started state
// (countdown cancelled, disarmed, note and error cleared).
type PoweroffReset struct {
	Type     RecordType `json:"type"`
	TS       time.Time  `json:"ts"`
	Previous string     `json:"previous"` // state before the reset
}
