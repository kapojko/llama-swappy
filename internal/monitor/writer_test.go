package monitor

import (
	"encoding/json"
	"errors"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// testLogger discards output; backends under test log through it.
func testLogger() *slog.Logger {
	return slog.New(slog.NewTextHandler(io.Discard, nil))
}

func TestWriterRollsPerDayAndDeletesOld(t *testing.T) {
	dir := t.TempDir()
	now := time.Date(2026, 1, 2, 23, 59, 50, 0, time.UTC)
	w := newLogWriter(dir, 7, testLogger())
	w.now = func() time.Time { return now }
	defer w.close()

	// An ancient file well outside the retention window, plus one just
	// inside it: only the ancient one must go.
	old := filepath.Join(dir, "monitor-2019-06-01.jsonl")
	recent := filepath.Join(dir, "monitor-2025-12-28.jsonl")
	for _, p := range []string{old, recent} {
		if err := os.WriteFile(p, []byte("{}\n"), 0o600); err != nil {
			t.Fatal(err)
		}
	}

	if err := w.write(ModelEvent{Type: ModelLoadedType, TS: now, Model: "m1"}); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dir, "monitor-2026-01-02.jsonl")); err != nil {
		t.Fatalf("day file not created: %v", err)
	}
	if _, err := os.Stat(old); !os.IsNotExist(err) {
		t.Error("ancient log file was not deleted")
	}
	if _, err := os.Stat(recent); err != nil {
		t.Error("log file inside the retention window was deleted")
	}

	// Cross midnight: a second file appears, the first is untouched.
	now = now.Add(20 * time.Second) // 2026-01-03 00:00:10
	if err := w.write(ModelEvent{Type: ModelUnloadedType, TS: now, Model: "m1"}); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dir, "monitor-2026-01-03.jsonl")); err != nil {
		t.Fatalf("next day file not created: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dir, "monitor-2026-01-02.jsonl")); err != nil {
		t.Error("previous day file disappeared")
	}
}

func TestWriterCreatesMissingDir(t *testing.T) {
	// A logDir that does not exist yet — including parents — is
	// created on the first write.
	dir := filepath.Join(t.TempDir(), "deeply", "nested", "logs")
	w := newLogWriter(dir, 7, testLogger())
	defer w.close()
	if err := w.write(ModelEvent{Type: ModelLoadedType, TS: time.Now(), Model: "m1"}); err != nil {
		t.Fatalf("write into a missing dir: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dir, "monitor-"+time.Now().Format("2006-01-02")+".jsonl")); err != nil {
		t.Fatalf("log file not created: %v", err)
	}
}

// failFile wraps a real file so tests can make Write or Sync fail on
// demand — the only way to exercise the "a failure forces the next
// sync" path without a broken disk.
type failFile struct {
	*os.File
	failWrite bool
	failSync  bool
}

func (f *failFile) Write(b []byte) (int, error) {
	if f.failWrite {
		return 0, errors.New("injected write failure")
	}
	return f.File.Write(b)
}

func (f *failFile) Sync() error {
	if f.failSync {
		return errors.New("injected sync failure")
	}
	return f.File.Sync()
}

// swapFile replaces the writer's file with a failFile wrapping the
// given descriptor, so a test can flip the failure switches.
func swapFile(t *testing.T, w *logWriter, real *os.File, mutate func(*failFile)) *failFile {
	t.Helper()
	w.mu.Lock()
	defer w.mu.Unlock()
	ff := &failFile{File: real}
	w.f = ff
	mutate(ff)
	return ff
}

// realFileOf returns the writer's current descriptor as *os.File.
func realFileOf(t *testing.T, w *logWriter) *os.File {
	t.Helper()
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.f.(*os.File)
}

// utilSample builds a one-GPU sample whose only varying field is the
// GPU utilization — everything else stays present and identical, so
// no death-signature or drift trip is accidental.
func utilSample(ts time.Time, util float64) Sample {
	u := util
	return Sample{Type: SampleType, TS: ts, GPUs: []GPUSample{{Index: 0, Name: "g", UtilPct: &u}}, Model: "idle"}
}

func TestWriterSyncSchedule(t *testing.T) {
	dir := t.TempDir()
	base := time.Date(2026, 1, 2, 12, 0, 0, 0, time.UTC)
	now := base
	w := newLogWriter(dir, 7, testLogger())
	w.now = func() time.Time { return now }
	defer w.close()

	// The first sample has no baseline to compare against: forced.
	if err := w.writeSample(utilSample(now, 0)); err != nil {
		t.Fatal(err)
	}
	if w.syncs != 1 {
		t.Fatalf("syncs = %d after the first sample, want 1", w.syncs)
	}

	// Boring ticks inside the 30 s window (util moves <= 5 pts per
	// tick, drift threshold is 10): written, not synced.
	for i := 1; i <= 5; i++ {
		now = now.Add(5 * time.Second)
		if err := w.writeSample(utilSample(now, float64(i))); err != nil {
			t.Fatal(err)
		}
	}
	if w.syncs != 1 {
		t.Errorf("syncs = %d after 5 boring ticks, want 1", w.syncs)
	}

	// The window elapses: the timer forces the next write's sync.
	now = base.Add(30 * time.Second)
	if err := w.writeSample(utilSample(now, 6)); err != nil {
		t.Fatal(err)
	}
	if w.syncs != 2 {
		t.Errorf("syncs = %d after the window elapsed, want 2", w.syncs)
	}

	// Drift against the last SYNCED sample: util 6 -> 60 is 54 pts.
	now = now.Add(5 * time.Second)
	if err := w.writeSample(utilSample(now, 60)); err != nil {
		t.Fatal(err)
	}
	if w.syncs != 3 {
		t.Errorf("syncs = %d after the drift force, want 3", w.syncs)
	}

	// Death signature: the GPU's only field (utilPct) turns nil.
	now = now.Add(5 * time.Second)
	dead := Sample{Type: SampleType, TS: now, GPUs: []GPUSample{{Index: 0, Name: "g"}}, Model: "idle"}
	if err := w.writeSample(dead); err != nil {
		t.Fatal(err)
	}
	if w.syncs != 4 {
		t.Errorf("syncs = %d after the death signature, want 4", w.syncs)
	}

	// A remembered failure forces the next sync even when the sample
	// itself is boring and inside the window.
	now = now.Add(5 * time.Second)
	w.mu.Lock()
	w.failed = true
	w.mu.Unlock()
	if err := w.writeSample(utilSample(now, 8)); err != nil {
		t.Fatal(err)
	}
	if w.syncs != 5 {
		t.Errorf("syncs = %d after the failure force, want 5", w.syncs)
	}

	// Back to boring: no sync inside the window (and the failed flag
	// was cleared by the forced sync above).
	now = now.Add(5 * time.Second)
	if err := w.writeSample(utilSample(now, 9)); err != nil {
		t.Fatal(err)
	}
	if w.syncs != 5 {
		t.Errorf("syncs = %d after a boring tick post-recovery, want 5", w.syncs)
	}

	// The midnight roll forces a sync on the fresh descriptor.
	now = base.Add(24 * time.Hour)
	if err := w.writeSample(utilSample(now, 10)); err != nil {
		t.Fatal(err)
	}
	if w.syncs != 6 {
		t.Errorf("syncs = %d after the roll, want 6", w.syncs)
	}
}

func TestWriterEventWriteAlwaysSyncs(t *testing.T) {
	dir := t.TempDir()
	base := time.Date(2026, 1, 2, 12, 0, 0, 0, time.UTC)
	now := base
	w := newLogWriter(dir, 7, testLogger())
	w.now = func() time.Time { return now }
	defer w.close()

	if err := w.writeSample(utilSample(now, 0)); err != nil {
		t.Fatal(err)
	}
	if w.syncs != 1 {
		t.Fatalf("syncs = %d, want 1", w.syncs)
	}
	// Event records keep the unconditional write+Sync path: three of
	// them inside the window mean three syncs.
	for i := 0; i < 3; i++ {
		now = now.Add(time.Second)
		if err := w.write(ModelEvent{Type: ModelLoadedType, TS: now, Model: "m"}); err != nil {
			t.Fatal(err)
		}
	}
	if w.syncs != 4 {
		t.Errorf("syncs = %d after 3 events, want 4", w.syncs)
	}
}

func TestWriterFailureForcesNextSync(t *testing.T) {
	dir := t.TempDir()
	base := time.Date(2026, 1, 2, 12, 0, 0, 0, time.UTC)
	now := base
	w := newLogWriter(dir, 7, testLogger())
	w.now = func() time.Time { return now }
	defer w.close()

	if err := w.writeSample(utilSample(now, 0)); err != nil {
		t.Fatal(err)
	}
	first := w.syncs

	real := realFileOf(t, w)

	// A write error is returned and remembered; the line is not there.
	now = now.Add(5 * time.Second)
	swapFile(t, w, real, func(ff *failFile) { ff.failWrite = true })
	if err := w.writeSample(utilSample(now, 1)); err == nil {
		t.Fatal("writeSample with a failing Write returned nil")
	}

	// The next boring, in-window sample is forced by the failure.
	now = now.Add(5 * time.Second)
	swapFile(t, w, real, func(ff *failFile) { ff.failWrite = false })
	if err := w.writeSample(utilSample(now, 2)); err != nil {
		t.Fatal(err)
	}
	if w.syncs != first+1 {
		t.Errorf("syncs = %d after the failure-forced sync, want %d", w.syncs, first+1)
	}

	// Same for a sync error: the failed write/sync is retried loudly.
	// (A drift-sized util jump forces the sync so the failing Sync is
	// actually reached inside the window.)
	now = now.Add(5 * time.Second)
	swapFile(t, w, real, func(ff *failFile) { ff.failSync = true })
	if err := w.writeSample(utilSample(now, 40)); err == nil {
		t.Fatal("writeSample with a failing Sync returned nil")
	}
	now = now.Add(5 * time.Second)
	swapFile(t, w, real, func(ff *failFile) { ff.failSync = false })
	if err := w.writeSample(utilSample(now, 4)); err != nil {
		t.Fatal(err)
	}
	if w.syncs != first+2 {
		t.Errorf("syncs = %d after the sync-failure recovery, want %d", w.syncs, first+2)
	}
}

func TestWriterCloseFlushesPendingTail(t *testing.T) {
	dir := t.TempDir()
	base := time.Date(2026, 1, 2, 12, 0, 0, 0, time.UTC)
	now := base
	w := newLogWriter(dir, 7, testLogger())
	w.now = func() time.Time { return now }

	// First sample syncs; the second is a boring in-window tick whose
	// tail is still pending when close() runs.
	if err := w.writeSample(utilSample(now, 0)); err != nil {
		t.Fatal(err)
	}
	now = now.Add(5 * time.Second)
	if err := w.writeSample(utilSample(now, 1)); err != nil {
		t.Fatal(err)
	}
	if w.syncs != 1 {
		t.Fatalf("syncs = %d before close, want 1", w.syncs)
	}
	w.close()
	if w.syncs != 2 {
		t.Errorf("syncs = %d after close, want 2 (the pending tail is flushed)", w.syncs)
	}
}

// TestWriterContentUnchanged is the guarantee the whole design rests
// on: the relaxed sync schedule changes fsync timing only — the file
// holds exactly the same bytes, one line per record, as the old
// unconditional write path produced (json.Marshal of the same
// records, in order).
func TestWriterContentUnchanged(t *testing.T) {
	dir := t.TempDir()
	w := newLogWriter(dir, 7, testLogger())
	defer w.close()

	base := time.Now().UTC().Truncate(time.Millisecond)
	temp := 42.5
	vram := uint64(1024)
	fan := 0
	samples := []Sample{
		{Type: SampleType, TS: base, GPUs: []GPUSample{{Index: 0, Name: "g", TempC: &temp, FanRPM: &fan}}, Model: "idle"},
		{Type: SampleType, TS: base.Add(5 * time.Second), GPUs: []GPUSample{{Index: 0, Name: "g", TempC: &temp, VRAMUsedMiB: &vram}}, Model: "m1"},
		{Type: SampleType, TS: base.Add(10 * time.Second), Model: "idle"},
	}
	events := []ModelEvent{
		{Type: ModelLoadedType, TS: base.Add(5 * time.Second), Model: "m1"},
		{Type: ModelUnloadedType, TS: base.Add(9 * time.Second), Model: "m1"},
	}
	for _, s := range samples {
		if err := w.writeSample(s); err != nil {
			t.Fatal(err)
		}
	}
	for _, e := range events {
		if err := w.write(e); err != nil {
			t.Fatal(err)
		}
	}

	data, err := os.ReadFile(w.todayFile())
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(string(data)), "\n")
	if len(lines) != len(samples)+len(events) {
		t.Fatalf("log has %d lines, want %d", len(lines), len(samples)+len(events))
	}
	for i, s := range samples {
		want, err := json.Marshal(s)
		if err != nil {
			t.Fatal(err)
		}
		if lines[i] != string(want) {
			t.Errorf("sample line %d:\n got  %s\n want %s", i, lines[i], want)
		}
	}
	for i, e := range events {
		want, err := json.Marshal(e)
		if err != nil {
			t.Fatal(err)
		}
		if lines[len(samples)+i] != string(want) {
			t.Errorf("event line %d:\n got  %s\n want %s", i, lines[len(samples)+i], want)
		}
	}
}

func TestWriterRecentFiles(t *testing.T) {
	dir := t.TempDir()
	w := newLogWriter(dir, 7, testLogger())
	for _, day := range []string{"2026-01-01", "2026-01-02", "2026-01-03", "2026-01-05"} {
		if err := os.WriteFile(filepath.Join(dir, "monitor-"+day+".jsonl"), []byte("{}\n"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	// Non-log files in the directory must be ignored.
	if err := os.WriteFile(filepath.Join(dir, "notes.txt"), []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	files := w.recentFiles(3)
	if len(files) != 3 {
		t.Fatalf("recentFiles(3) = %v, want 3 files", files)
	}
	want := "monitor-2026-01-02.jsonl"
	if filepath.Base(files[0]) != want {
		t.Errorf("files[0] = %s, want %s (ascending, newest three)", filepath.Base(files[0]), want)
	}
	if files := w.recentFiles(10); len(files) != 4 {
		t.Errorf("recentFiles(10) = %d files, want 4", len(files))
	}
}
