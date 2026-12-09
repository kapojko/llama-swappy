package monitor

import (
	"context"
	"encoding/json"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"llama-swappy/internal/config"
	"llama-swappy/internal/model"
)

// fakes for the platform backends; no hardware is touched.

type fakeGPU struct{ out []GPUSample }

func (f *fakeGPU) name() string        { return "fake-gpu" }
func (f *fakeGPU) sample() []GPUSample { return f.out }
func (f *fakeGPU) close()              {}

type fakeSys struct{}

func (f *fakeSys) name() string { return "fake-sys" }
func (f *fakeSys) sample() (*CPUSample, *RAMSample) {
	util := 42.0
	total := uint64(100)
	used := uint64(37)
	return &CPUSample{UtilPct: &util}, &RAMSample{TotalMiB: &total, UsedMiB: &used}
}

type fakeDisks struct{}

func (f *fakeDisks) name() string { return "fake-disks" }
func (f *fakeDisks) sample() []DiskSample {
	t := 40.5
	r := 1024.0
	return []DiskSample{{Name: "nvme0n1", Kind: DiskKindNVMe, TempC: &t, ReadBps: &r}}
}

// newTestMonitor builds a Monitor around the fakes, with the JSONL
// writer pointed at a temp dir.
func newTestMonitor(t *testing.T, interval time.Duration) (*Monitor, string) {
	t.Helper()
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	dir := t.TempDir()
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	fan := 1200
	m := &Monitor{
		log:      log,
		interval: interval,
		gpus:     []gpuSource{&fakeGPU{out: []GPUSample{{Index: 0, Name: "fake", FanRPM: &fan}}}},
		sys:      &fakeSys{},
		disks:    &fakeDisks{},
		writer:   newLogWriter(dir, 7, log),
		stats:    newStatsReader(log, interval),
		modelKey: "idle",
		ctx:      ctx,
		cancel:   cancel,
		done:     make(chan struct{}),
	}
	t.Cleanup(m.Stop)
	return m, dir
}

func TestMonitorLoopSamplesWritesAndStatus(t *testing.T) {
	m, dir := newTestMonitor(t, 10*time.Millisecond)
	m.Start()
	defer m.Stop()

	deadline := time.Now().Add(2 * time.Second)
	for {
		m.mu.Lock()
		n := len(m.ring)
		m.mu.Unlock()
		if n >= 3 {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("only %d samples after 2s", n)
		}
		time.Sleep(5 * time.Millisecond)
	}

	st := m.Status()
	if !st.Enabled || !st.HistoryAvailable {
		t.Fatalf("Status = %+v, want enabled with history", st)
	}
	if st.Now == nil {
		t.Fatal("Status.Now is nil")
	}
	if st.Now.Model != "idle" {
		t.Errorf("Model = %q, want idle", st.Now.Model)
	}
	if st.AvgMinute == nil {
		t.Fatal("Status.AvgMinute is nil")
	}
	if st.MaxDay == nil || st.MaxWeek == nil {
		t.Fatal("Status.MaxDay/MaxWeek is nil despite a written log")
	}
	if got := len(st.Now.GPUs); got != 1 || st.Now.GPUs[0].Name != "fake" {
		t.Errorf("GPUs = %+v, want one fake entry", st.Now.GPUs)
	}
	// The fake fan is steady: every ring sample after the first has a
	// delta of exactly 0 (present, not nil), and the same is true of
	// the averaged sample.
	if st.Now.GPUs[0].FanRpmDelta == nil || *st.Now.GPUs[0].FanRpmDelta != 0 {
		t.Errorf("Now FanRpmDelta = %v, want 0", st.Now.GPUs[0].FanRpmDelta)
	}
	if st.AvgMinute.GPUs[0].FanRpmDelta == nil || *st.AvgMinute.GPUs[0].FanRpmDelta != 0 {
		t.Errorf("AvgMinute FanRpmDelta = %v, want 0", st.AvgMinute.GPUs[0].FanRpmDelta)
	}
	// A steady fan never switches and the fan stats exist.
	if len(st.FanDay) != 1 || st.FanDay[0].Switches != 0 {
		t.Errorf("FanDay = %+v, want one row with 0 switches", st.FanDay)
	}
	if len(st.FanWeek) != 1 || st.FanWeek[0].Switches != 0 {
		t.Errorf("FanWeek = %+v, want one row with 0 switches", st.FanWeek)
	}
	if st.MaxDay.GPUs[0].Name != "fake" {
		t.Errorf("MaxDay GPUs = %+v, want the fake GPU read back from the log", st.MaxDay.GPUs)
	}

	// The log file exists, holds JSONL lines and only today's file.
	entries, err := os.ReadDir(dir)
	if err != nil || len(entries) != 1 {
		t.Fatalf("log dir entries = %v, err = %v; want exactly one day file", entries, err)
	}
	data, err := os.ReadFile(filepath.Join(dir, entries[0].Name()))
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(string(data)), "\n")
	if len(lines) < 3 {
		t.Fatalf("log has %d lines, want >= 3", len(lines))
	}
	var s Sample
	if err := json.Unmarshal([]byte(lines[0]), &s); err != nil {
		t.Fatalf("first line is not JSON: %v", err)
	}
	if s.Type != SampleType || s.Model != "idle" {
		t.Errorf("first line = %+v, want a sample record for idle", s)
	}
	// The derived fan delta never reaches the log: the JSONL schema
	// stays what the sampler collected.
	for i, line := range lines {
		if strings.Contains(line, "fanRpmDelta") {
			t.Errorf("log line %d carries the derived fanRpmDelta: %s", i, line)
		}
	}
}

// TestMonitorStatusFanStats writes a crafted start/stop sequence into
// the day's log and reads it back through the endpoint: the switch
// count, the fan-on time and the day-max fan delta must match the
// sequence. The gap rule itself is covered by TestFanPass in
// fan_test.go.
func TestMonitorStatusFanStats(t *testing.T) {
	m, _ := newTestMonitor(t, time.Hour) // no periodic sampling needed
	base := time.Now().UTC()
	riptr := func(v int) *int { return &v }
	seq := []int{0, 1000, 1000, 0, 0, 800}
	for i, rpm := range seq {
		s := Sample{Type: SampleType, TS: base.Add(time.Duration(i) * 5 * time.Second),
			GPUs: []GPUSample{{Index: 0, Name: "fake", FanRPM: riptr(rpm)}}, Model: "idle"}
		if err := m.writer.write(s); err != nil {
			t.Fatal(err)
		}
	}
	st := m.Status()
	if len(st.FanDay) != 1 {
		t.Fatalf("FanDay = %+v, want one row", st.FanDay)
	}
	f := st.FanDay[0]
	// Transitions: 0->1000, 1000->0, 0->800 = 3 switches.
	if f.Switches != 3 {
		t.Errorf("switches = %d, want 3", f.Switches)
	}
	// Spinning: intervals after samples 1 and 2 (1000 rpm) = 10s.
	if f.FanOnSeconds != 10 {
		t.Errorf("fanOnSeconds = %v, want 10", f.FanOnSeconds)
	}
	// The day max of the derived delta: |1000-0| = 1000.
	if st.MaxDay == nil || st.MaxDay.GPUs[0].FanRpmDelta == nil || *st.MaxDay.GPUs[0].FanRpmDelta != 1000 {
		t.Errorf("MaxDay FanRpmDelta = %v, want 1000", st.MaxDay.GPUs[0].FanRpmDelta)
	}
}

func TestMonitorModelEvents(t *testing.T) {
	m, dir := newTestMonitor(t, time.Hour) // no periodic samples needed
	m.ModelEvent(model.EventLoaded, "m1")
	m.ModelEvent(model.EventUnloaded, "m1")

	m.mu.Lock()
	modelKey := m.modelKey
	m.mu.Unlock()
	if modelKey != "idle" {
		t.Errorf("modelKey = %q, want idle after unload", modelKey)
	}
	entries, _ := os.ReadDir(dir)
	if len(entries) != 1 {
		t.Fatalf("log dir entries = %v, want one day file", entries)
	}
	data, _ := os.ReadFile(filepath.Join(dir, entries[0].Name()))
	lines := strings.Split(strings.TrimSpace(string(data)), "\n")
	if len(lines) != 2 {
		t.Fatalf("log has %d lines, want 2 events", len(lines))
	}
	var ev ModelEvent
	if err := json.Unmarshal([]byte(lines[0]), &ev); err != nil {
		t.Fatal(err)
	}
	if ev.Type != ModelLoadedType || ev.Model != "m1" {
		t.Errorf("event = %+v, want model_loaded m1", ev)
	}

	// The loaded state is visible in a collected sample.
	m.ModelEvent(model.EventLoaded, "m2")
	if s := m.collect(); s.Model != "m2" {
		t.Errorf("collect().Model = %q, want m2", s.Model)
	}
}

func TestMonitorNilReceiver(t *testing.T) {
	var m *Monitor
	m.ModelEvent(model.EventLoaded, "x") // must not panic
	m.AppStarted("1.10")
	m.PoweroffAction(true, "cmd", "")
	m.PoweroffReset("counting")
}

func TestMonitorAppStartedAndPoweroffAction(t *testing.T) {
	m, dir := newTestMonitor(t, time.Hour) // no periodic samples needed
	m.AppStarted("1.10")
	m.PoweroffAction(true, "/usr/bin/systemctl poweroff", "")
	m.PoweroffAction(false, "/usr/bin/systemctl poweroff", "exit status 1: Access denied")
	m.PoweroffReset("failed")

	entries, _ := os.ReadDir(dir)
	if len(entries) != 1 {
		t.Fatalf("log dir entries = %v, want one day file", entries)
	}
	data, _ := os.ReadFile(filepath.Join(dir, entries[0].Name()))
	lines := strings.Split(strings.TrimSpace(string(data)), "\n")
	if len(lines) != 4 {
		t.Fatalf("log has %d lines, want 4", len(lines))
	}
	var started AppStarted
	if err := json.Unmarshal([]byte(lines[0]), &started); err != nil {
		t.Fatal(err)
	}
	if started.Type != AppStartedType || started.Version != "1.10" {
		t.Errorf("record = %+v, want app_started 1.10", started)
	}
	var ok PoweroffAction
	if err := json.Unmarshal([]byte(lines[1]), &ok); err != nil {
		t.Fatal(err)
	}
	if ok.Type != PoweroffInitiatedType || ok.Command != "/usr/bin/systemctl poweroff" || ok.Error != "" {
		t.Errorf("record = %+v, want poweroff_initiated without error", ok)
	}
	var failed PoweroffAction
	if err := json.Unmarshal([]byte(lines[2]), &failed); err != nil {
		t.Fatal(err)
	}
	if failed.Type != PoweroffFailedType || failed.Error != "exit status 1: Access denied" {
		t.Errorf("record = %+v, want poweroff_failed with the error", failed)
	}
	var reset PoweroffReset
	if err := json.Unmarshal([]byte(lines[3]), &reset); err != nil {
		t.Fatal(err)
	}
	if reset.Type != PoweroffResetType || reset.Previous != "failed" {
		t.Errorf("record = %+v, want poweroff_reset from failed", reset)
	}
}

// TestMonitorSampleForceOnDeathSignature drives the heartbeat through
// the 2026-12-01 freeze shape — a GPU field that was present turns
// nil — and asserts the line is synced on that very tick (the
// writer's syncs counter) and present on disk. The boring tick in
// between must NOT sync: the schedule, not the content, is what
// changed.
func TestMonitorSampleForceOnDeathSignature(t *testing.T) {
	m, dir := newTestMonitor(t, time.Hour) // no periodic sampling needed
	g := m.gpus[0].(*fakeGPU)

	temp := 42.0
	g.out = []GPUSample{{Index: 0, Name: "fake", TempC: &temp}}
	m.sampleOnce()
	if m.writer.syncs != 1 {
		t.Fatalf("syncs = %d after the first sample, want 1", m.writer.syncs)
	}

	// Boring tick: 42 -> 43 degC is below the 3 degC drift threshold
	// and inside the sync window — written, not synced.
	temp = 43.0
	m.sampleOnce()
	if m.writer.syncs != 1 {
		t.Errorf("syncs = %d after a boring tick, want 1", m.writer.syncs)
	}

	// Death signature: the field goes nil — durable within one tick.
	g.out = []GPUSample{{Index: 0, Name: "fake"}}
	m.sampleOnce()
	if m.writer.syncs != 2 {
		t.Errorf("syncs = %d after the death signature, want 2", m.writer.syncs)
	}

	data, err := os.ReadFile(filepath.Join(dir, "monitor-"+time.Now().Format("2006-01-02")+".jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(string(data)), "\n")
	if len(lines) != 3 {
		t.Fatalf("log has %d lines, want 3", len(lines))
	}
	var s Sample
	if err := json.Unmarshal([]byte(lines[2]), &s); err != nil {
		t.Fatal(err)
	}
	if len(s.GPUs) != 1 || s.GPUs[0].TempC != nil {
		t.Errorf("last line = %+v, want the GPU present with its field omitted", s)
	}
}

// TestMonitorSampleForceOnLoadRamp: a load start (util 3 -> 60) is a
// big change against the last synced sample and must be durable
// immediately, not after the 30 s window.
func TestMonitorSampleForceOnLoadRamp(t *testing.T) {
	m, _ := newTestMonitor(t, time.Hour) // no periodic sampling needed
	g := m.gpus[0].(*fakeGPU)

	u3 := 3.0
	g.out = []GPUSample{{Index: 0, Name: "fake", UtilPct: &u3}}
	m.sampleOnce()
	if m.writer.syncs != 1 {
		t.Fatalf("syncs = %d after the first sample, want 1", m.writer.syncs)
	}

	u60 := 60.0
	g.out = []GPUSample{{Index: 0, Name: "fake", UtilPct: &u60}}
	m.sampleOnce()
	if m.writer.syncs != 2 {
		t.Errorf("syncs = %d after the load ramp, want 2 (forced)", m.writer.syncs)
	}
}

// TestMonitorSampleContentUnchanged is the monitor-level half of the
// content guarantee: N heartbeats produce exactly N lines, in order,
// and the writer's sync schedule never drops or reorders a record.
func TestMonitorSampleContentUnchanged(t *testing.T) {
	m, dir := newTestMonitor(t, time.Hour) // no periodic sampling needed
	for i := 0; i < 5; i++ {
		m.sampleOnce()
	}
	data, err := os.ReadFile(filepath.Join(dir, "monitor-"+time.Now().Format("2006-01-02")+".jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(string(data)), "\n")
	if len(lines) != 5 {
		t.Fatalf("log has %d lines, want 5", len(lines))
	}
	for i, line := range lines {
		var s Sample
		if err := json.Unmarshal([]byte(line), &s); err != nil {
			t.Fatalf("line %d is not JSON: %v", i, err)
		}
		if s.Type != SampleType || s.Model != "idle" || len(s.GPUs) != 1 {
			t.Errorf("line %d = %+v, want a sample record with the fake GPU", i, s)
		}
	}
}

func TestMonitorNewDisabled(t *testing.T) {
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	m, err := New(nil, log)
	if err != nil || m != nil {
		t.Fatalf("New(nil) = %v, %v; want nil, nil", m, err)
	}
	m, err = New(&config.MonitorConfig{}, log)
	if err != nil || m != nil {
		t.Fatalf("New(disabled) = %v, %v; want nil, nil", m, err)
	}
}

func TestMonitorNewEnabledNoLogDir(t *testing.T) {
	// Enabled without logDir: runs, but no writer and no history.
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	m, err := New(&config.MonitorConfig{Enabled: true, Interval: "1s"}, log)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(m.Stop)
	if m.writer != nil {
		t.Error("writer is set without logDir")
	}
	st := m.Status()
	if st.Enabled != true || st.HistoryAvailable {
		t.Errorf("Status = %+v, want enabled without history", st)
	}
	if st.Now != nil || st.AvgMinute != nil {
		t.Error("Status has data before Start")
	}
}
