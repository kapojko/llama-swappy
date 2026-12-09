package monitor

import (
	"encoding/json"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"sync"
	"time"
)

// fileNamePrefix and fileDateRe define the log file naming scheme:
// one JSONL file per calendar day, monitor-YYYY-MM-DD.jsonl, which
// sorts lexicographically by date — the daily "biggest" and weekly
// "biggest" windows map directly onto the newest file and the last
// seven files.
const (
	fileNamePrefix = "monitor-"
	fileNameExt    = ".jsonl"
)

var fileDateRe = regexp.MustCompile(`^monitor-(\d{4}-\d{2}-\d{2})\.jsonl$`)

// maxSyncInterval bounds how long an unsynced "boring" sample tail may
// age: a sample that triggers neither the force predicate below nor
// this timer is still written (the content is never gated) but stays
// in the page cache for up to maxSyncInterval — the same trade
// journald's SyncIntervalSec makes. The interesting tails are forced
// to disk immediately (see writeSample), so what can be up to 30 s
// old is by construction never the decisive datum of a freeze or a
// hard reset. A torn final line is already tolerated by the reader
// (stats.go decodeSamples skips a truncated line — the machine died
// mid-write).
const maxSyncInterval = 30 * time.Second

// Force thresholds for the drift check in driftFromSynced: how far
// the current sample may move from the last SYNCED one before its
// unsynced tail must not age further. Deliberately absent from the
// predicate: RAM usage, CPU utilization and GPU clocks (all jitter
// on idle ticks), and disk throughput (the log observes its own
// writes) — missing a force there only costs fsyncs, it can never
// lose data, because the content is never gated.
const (
	forceUtilPts = 10.0  // utilization points
	forcePowerW  = 25.0  // watts
	forceTempC   = 3.0   // degrees Celsius, any sensor
	forceVRAMMiB = 512.0 // MiB of VRAM in use
)

// logFile is the file interface logWriter writes to: *os.File in
// production, a fake in tests that can fail Write/Sync on demand.
type logFile interface {
	Write(b []byte) (int, error)
	Sync() error
	Close() error
}

// logWriter appends JSON records to the day's file. The strata-
// monitor property is kept — the log is written on the assumption it
// will be read after a hard reset — but the per-line fsync is
// replaced by a priority schedule (writeSample): every line is still
// written the moment it is collected, and the fsync happens either
// immediately (force predicate, event records, file roll, previous
// failure) or at least once per maxSyncInterval. What the schedule
// removes is the ext4 journal commit per record, not any byte of
// content. The writer rolls to a new file at midnight and deletes
// files older than the retention window at every roll.
type logWriter struct {
	log           *slog.Logger
	dir           string
	retentionDays int
	now           func() time.Time

	mu  sync.Mutex
	day string
	f   logFile

	lastSync    time.Time // of the last successful fsync
	syncs       int       // fsync counter, so tests can assert the schedule
	failed      bool      // the previous write or sync failed
	lastWritten *Sample   // the previous sample line (death-signature baseline)
	lastSynced  *Sample   // the last sample that made it to disk (drift baseline)
}

func newLogWriter(dir string, retentionDays int, log *slog.Logger) *logWriter {
	if retentionDays <= 0 {
		retentionDays = 7
	}
	return &logWriter{
		log:           log,
		dir:           dir,
		retentionDays: retentionDays,
		now:           time.Now,
	}
}

// write marshals rec as one JSONL line into the current day's file
// and syncs it unconditionally. It is the path for the application-
// side event records (model load/unload, app start, poweroff actions)
// — those are rare and decisive, so they keep the old write+Sync
// behaviour. Periodic samples go through writeSample, whose fsync is
// scheduled. A write error is returned to the caller, which
// rate-limits its logging; the writer itself keeps going (the next
// write may succeed once the transient cause, e.g. a full disk, is
// gone) and remembers the failure, which forces the next sync.
func (w *logWriter) write(rec any) error {
	line, err := json.Marshal(rec)
	if err != nil {
		return fmt.Errorf("marshal: %w", err)
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	if _, err := w.writeLineLocked(line); err != nil {
		w.failed = true
		return err
	}
	if err := w.syncLocked(); err != nil {
		w.failed = true
		return err
	}
	w.failed = false
	return nil
}

// writeSample appends one periodic sample record and decides when its
// bytes must reach the disk. The content is never gated — every
// sample becomes one line, byte-for-byte what the old unconditional
// path produced; only the fsync timing changes. The sync happens
// immediately when any of these holds:
//
//   - the file just rolled (a fresh descriptor must not inherit a
//     stale sync timestamp);
//   - this is the first sample, or the previous write/sync failed
//     (retry loudly rather than sit in "relaxed" mode);
//   - deathSignature(prevWritten, s): the 2026-12-01 freeze shape —
//     a GPU field that was present is now absent, a GPU disappeared,
//     or the GPU index/id set changed;
//   - driftFromSynced(lastSynced, s): the sample moved far enough
//     from the last SYNCED one that its tail must not age further
//     (the load-start ramp stays durable).
//
// Otherwise the line stays in the page cache for up to maxSyncInterval.
func (w *logWriter) writeSample(s Sample) error {
	line, err := json.Marshal(s)
	if err != nil {
		return fmt.Errorf("marshal: %w", err)
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	rolled, err := w.writeLineLocked(line)
	if err != nil {
		w.failed = true
		return err
	}
	prevWritten, prevSynced, prevFailed := w.lastWritten, w.lastSynced, w.failed
	w.lastWritten = &s
	now := w.now()
	if rolled || prevWritten == nil || prevFailed ||
		now.Sub(w.lastSync) >= maxSyncInterval ||
		deathSignature(prevWritten, &s) || driftFromSynced(prevSynced, &s) {
		if err := w.syncLocked(); err != nil {
			w.failed = true
			return err
		}
		w.lastSynced = &s
	}
	w.failed = false
	return nil
}

// writeLineLocked rolls if the day changed and appends one line to
// the current file, reporting whether a roll happened. The caller
// must hold w.mu.
func (w *logWriter) writeLineLocked(line []byte) (bool, error) {
	day := w.now().Format("2006-01-02")
	rolled := false
	if w.f == nil || day != w.day {
		if err := w.rollLocked(day); err != nil {
			return false, err
		}
		rolled = true
	}
	if _, err := w.f.Write(append(line, '\n')); err != nil {
		return rolled, fmt.Errorf("write: %w", err)
	}
	return rolled, nil
}

// syncLocked fsyncs the current file and refreshes the schedule.
// The caller must hold w.mu.
func (w *logWriter) syncLocked() error {
	if w.f == nil {
		return nil
	}
	if err := w.f.Sync(); err != nil {
		return fmt.Errorf("sync: %w", err)
	}
	w.lastSync = w.now()
	w.syncs++
	return nil
}

// deathSignature reports the freeze shape between the previous
// sample line and the current one: a GPU entry disappeared, the GPU
// index/id set changed, or a GPU field that was present in the
// previous line is now absent. It is compared against the PREVIOUS
// LINE (not the last synced one): the decisive 2026-12-01 datum was
// the tick where every GPU field turned null, and that transition
// must be durable within one interval regardless of the sync
// schedule.
func deathSignature(prev, cur *Sample) bool {
	if prev == nil || cur == nil {
		return false
	}
	if len(prev.GPUs) != len(cur.GPUs) {
		return true
	}
	byIndex := make(map[int]*GPUSample, len(cur.GPUs))
	for i := range cur.GPUs {
		byIndex[cur.GPUs[i].Index] = &cur.GPUs[i]
	}
	for i := range prev.GPUs {
		p := &prev.GPUs[i]
		c, ok := byIndex[p.Index]
		if !ok || c.ID != p.ID {
			return true
		}
		if gone(p.TempC, c.TempC) || gone(p.JunctionTempC, c.JunctionTempC) ||
			gone(p.MemTempC, c.MemTempC) || gone(p.UtilPct, c.UtilPct) ||
			gone(p.VRAMUsedMiB, c.VRAMUsedMiB) || gone(p.VRAMTotalMiB, c.VRAMTotalMiB) ||
			gone(p.PowerW, c.PowerW) || gone(p.FanRPM, c.FanRPM) ||
			gone(p.FanPct, c.FanPct) || gone(p.SMClkMHz, c.SMClkMHz) ||
			gone(p.SMClkMaxMHz, c.SMClkMaxMHz) || gone(p.MemClkMHz, c.MemClkMHz) ||
			gone(p.MemClkMaxMHz, c.MemClkMaxMHz) {
			return true
		}
	}
	return false
}

// gone reports whether a field that was present in prev is now absent.
func gone[T any](prev, cur *T) bool { return prev != nil && cur == nil }

// driftFromSynced reports whether the current sample moved far enough
// from the last SYNCED sample (not merely the previous one) that its
// unsynced tail must not age further: a slow creep of one degree per
// tick never trips a per-tick threshold, so the baseline is the last
// sample that is actually on disk. GPUs pair by Index (a set change
// is deathSignature's business, drift skips unpaired GPUs); disks
// pair by Name. Only the fields a degradation shows up in: GPU
// utilization, power, temperatures, VRAM in use, a fan crossing zero,
// CPU temperature and disk temperature.
func driftFromSynced(prevSynced, cur *Sample) bool {
	if prevSynced == nil || cur == nil {
		return false
	}
	if cur.CPU != nil && prevSynced.CPU != nil &&
		moved(prevSynced.CPU.TempC, cur.CPU.TempC, forceTempC) {
		return true
	}
	for i := range cur.GPUs {
		c := &cur.GPUs[i]
		p := findGPU(prevSynced.GPUs, c.Index)
		if p == nil {
			continue
		}
		if moved(p.UtilPct, c.UtilPct, forceUtilPts) ||
			moved(p.PowerW, c.PowerW, forcePowerW) ||
			moved(p.TempC, c.TempC, forceTempC) ||
			moved(p.JunctionTempC, c.JunctionTempC, forceTempC) ||
			moved(p.MemTempC, c.MemTempC, forceTempC) ||
			movedU(p.VRAMUsedMiB, c.VRAMUsedMiB, forceVRAMMiB) ||
			fanZeroCrossed(p.FanRPM, c.FanRPM) {
			return true
		}
	}
	for i := range cur.Disks {
		c := &cur.Disks[i]
		for j := range prevSynced.Disks {
			p := &prevSynced.Disks[j]
			if p.Name == c.Name && moved(p.TempC, c.TempC, forceTempC) {
				return true
			}
		}
	}
	return false
}

// moved reports whether two present floats differ by at least thresh.
func moved(prev, cur *float64, thresh float64) bool {
	if prev == nil || cur == nil {
		return false
	}
	d := *cur - *prev
	if d < 0 {
		d = -d
	}
	return d >= thresh
}

// movedU is moved for unsigned-integer fields (VRAM MiB).
func movedU(prev, cur *uint64, thresh float64) bool {
	if prev == nil || cur == nil {
		return false
	}
	d := float64(int64(*cur) - int64(*prev))
	if d < 0 {
		d = -d
	}
	return d >= thresh
}

// fanZeroCrossed reports a fan RPM crossing zero (0 <-> nonzero) —
// the start/stop cycling canary; a nil tachometer on either side is
// not a crossing (NVML has no RPM query at all).
func fanZeroCrossed(prev, cur *int) bool {
	if prev == nil || cur == nil {
		return false
	}
	return (*prev == 0) != (*cur == 0)
}

// findGPU returns the GPU with the given index, or nil.
func findGPU(gpus []GPUSample, index int) *GPUSample {
	for i := range gpus {
		if gpus[i].Index == index {
			return &gpus[i]
		}
	}
	return nil
}

// rollLocked closes the previous day's file, creates the new one and
// enforces the retention window. The caller must hold w.mu.
func (w *logWriter) rollLocked(day string) error {
	if w.f != nil {
		_ = w.f.Close()
		w.f = nil
	}
	if err := os.MkdirAll(w.dir, 0o755); err != nil {
		return fmt.Errorf("create log dir: %w", err)
	}
	f, err := os.OpenFile(w.filePath(day), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return fmt.Errorf("open log file: %w", err)
	}
	w.f = f
	w.day = day
	// The new descriptor starts unsynced: writeSample forces the sync
	// on the roll itself, so no stale lastSync is ever inherited.
	w.deleteOldLocked()
	return nil
}

// close flushes the still-unsynced tail and closes the current file,
// if any. With the relaxed sync schedule up to maxSyncInterval of
// "boring" tail can be pending at shutdown; the flush keeps the
// graceful-stop behaviour as durable as the old per-line fsync was.
func (w *logWriter) close() {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.f != nil {
		_ = w.syncLocked() // best effort: a failing flush must not block the close
		_ = w.f.Close()
		w.f = nil
	}
}

// filePath is the log file of the given day.
func (w *logWriter) filePath(day string) string {
	return filepath.Join(w.dir, fileNamePrefix+day+fileNameExt)
}

// deleteOldLocked removes log files older than retentionDays days.
// Failures are logged and skipped: retention must never stop the
// heartbeat. The caller must hold w.mu.
func (w *logWriter) deleteOldLocked() {
	entries, err := os.ReadDir(w.dir)
	if err != nil {
		return
	}
	today := w.now().Truncate(24 * time.Hour)
	cutoff := today.AddDate(0, 0, -(w.retentionDays - 1))
	for _, e := range entries {
		m := fileDateRe.FindStringSubmatch(e.Name())
		if m == nil {
			continue
		}
		date, err := time.ParseInLocation("2006-01-02", m[1], today.Location())
		if err != nil {
			continue
		}
		if date.Before(cutoff) {
			if err := os.Remove(filepath.Join(w.dir, e.Name())); err == nil {
				w.log.Info("monitor: old log deleted", "file", e.Name())
			}
		}
	}
}

// recentFiles returns the paths of the newest n day files (the
// current day first is not guaranteed, only the newest n), sorted by
// date ascending. It is the file list behind the daily/weekly maxima.
func (w *logWriter) recentFiles(n int) []string {
	entries, err := os.ReadDir(w.dir)
	if err != nil {
		return nil
	}
	var days []string
	for _, e := range entries {
		if fileDateRe.MatchString(e.Name()) {
			days = append(days, e.Name())
		}
	}
	sort.Strings(days)
	if len(days) > n {
		days = days[len(days)-n:]
	}
	out := make([]string, 0, len(days))
	for _, d := range days {
		out = append(out, filepath.Join(w.dir, d))
	}
	return out
}

// todayFile returns the path of today's log file (which may not exist
// yet — the reader treats a missing file as no samples).
func (w *logWriter) todayFile() string {
	return w.filePath(w.now().Format("2006-01-02"))
}
