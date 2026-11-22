package monitor

import (
	"testing"
	"time"
)

func iptrp(v int) *int { return &v }

func fanSample(ts time.Time, gpus ...GPUSample) Sample {
	return Sample{Type: SampleType, TS: ts, GPUs: gpus, Model: "idle"}
}

func TestEnrichFanDeltas(t *testing.T) {
	base := time.Date(2026, 1, 2, 10, 0, 0, 0, time.UTC)
	const iv = 5 * time.Second
	samples := []Sample{
		fanSample(base, GPUSample{Index: 0, Name: "g", FanRPM: iptrp(0)}),
		fanSample(base.Add(iv), GPUSample{Index: 0, Name: "g", FanRPM: iptrp(1000)}),
		fanSample(base.Add(2*iv), GPUSample{Index: 0, Name: "g", FanRPM: iptrp(1000)}),
		// Missing tachometer reading: no delta may be fabricated.
		fanSample(base.Add(3*iv), GPUSample{Index: 0, Name: "g"}),
		// The previous reading is missing: still no delta.
		fanSample(base.Add(4*iv), GPUSample{Index: 0, Name: "g", FanRPM: iptrp(900)}),
		// A gap beyond the pairing tolerance: no delta across it.
		fanSample(base.Add(60*iv), GPUSample{Index: 0, Name: "g", FanRPM: iptrp(900)}),
	}
	enrichFanDeltas(samples, iv)
	want := []*int{nil, iptrp(1000), iptrp(0), nil, nil, nil}
	for i, w := range want {
		got := samples[i].GPUs[0].FanRpmDelta
		switch {
		case w == nil && got != nil:
			t.Errorf("sample %d delta = %v, want nil", i, *got)
		case w != nil && got == nil:
			t.Errorf("sample %d delta = nil, want %v", i, *w)
		case w != nil && *w != *got:
			t.Errorf("sample %d delta = %v, want %v", i, *got, *w)
		}
	}
}

func TestEnrichFanDeltasPairsByID(t *testing.T) {
	base := time.Date(2026, 1, 2, 10, 0, 0, 0, time.UTC)
	const iv = 5 * time.Second
	// Two eras in one window: an old-era sample without IDs and a
	// new-era sample with IDs, sharing the same DRM indexes. The IDs
	// must keep the rows apart — the new-era card must not get a delta
	// against the old-era one.
	samples := []Sample{
		fanSample(base,
			GPUSample{Index: 1, Name: "old", FanRPM: iptrp(500)}),
		fanSample(base.Add(iv),
			GPUSample{Index: 1, ID: "serial-a", Name: "new", FanRPM: iptrp(1500)}),
		fanSample(base.Add(2*iv),
			GPUSample{Index: 1, ID: "serial-a", Name: "new", FanRPM: iptrp(1600)}),
	}
	enrichFanDeltas(samples, iv)
	if d := samples[1].GPUs[0].FanRpmDelta; d != nil {
		t.Errorf("cross-era delta = %v, want nil (different identities)", *d)
	}
	if d := samples[2].GPUs[0].FanRpmDelta; d == nil || *d != 100 {
		t.Errorf("same-id delta = %v, want 100", samples[2].GPUs[0].FanRpmDelta)
	}
}

func TestFanPass(t *testing.T) {
	base := time.Date(2026, 1, 2, 10, 0, 0, 0, time.UTC)
	const iv = 5 * time.Second
	ts := func(i int) time.Time { return base.Add(time.Duration(i) * iv) }
	samples := []Sample{
		fanSample(ts(0),
			GPUSample{Index: 1, ID: "a", FanRPM: iptrp(0)},
			GPUSample{Index: 2, ID: "b", FanRPM: iptrp(2000)},
			GPUSample{Index: 3, ID: "c"}), // no tachometer at all
		fanSample(ts(1),
			GPUSample{Index: 1, ID: "a", FanRPM: iptrp(1000)},
			GPUSample{Index: 2, ID: "b", FanRPM: iptrp(2000)},
			GPUSample{Index: 3, ID: "c"}),
		fanSample(ts(2),
			GPUSample{Index: 1, ID: "a", FanRPM: iptrp(1000)},
			GPUSample{Index: 2, ID: "b"}), // probe failure on b
		fanSample(ts(3),
			GPUSample{Index: 1, ID: "a", FanRPM: iptrp(0)},
			GPUSample{Index: 2, ID: "b", FanRPM: iptrp(2000)}),
		// A long gap (monitor restart): the pair across it is not a
		// fan event, and the time across it is not spinning time.
		fanSample(ts(3).Add(10 * time.Minute),
			GPUSample{Index: 1, ID: "a", FanRPM: iptrp(900)},
			GPUSample{Index: 2, ID: "b", FanRPM: iptrp(2000)}),
		fanSample(ts(3).Add(10*time.Minute + iv),
			GPUSample{Index: 1, ID: "a", FanRPM: iptrp(900)},
			GPUSample{Index: 2, ID: "b", FanRPM: iptrp(2000)}),
	}
	stats := fanPass(samples, iv)
	if len(stats) != 2 {
		t.Fatalf("fanPass = %+v, want 2 rows (a and b; c never reported)", stats)
	}
	a, b := stats[0], stats[1]
	if a.ID != "a" || b.ID != "b" {
		t.Fatalf("row order/ids = %q, %q", a.ID, b.ID)
	}
	// a: 0->1000 (switch), 1000->1000, 1000->0 (switch), gap, 900,
	// 900: 2 switches. Spinning: the intervals after the two 1000
	// rpm samples (10s) plus the interval between the two post-gap
	// 900 rpm samples (5s).
	if a.Switches != 2 {
		t.Errorf("a switches = %d, want 2", a.Switches)
	}
	if a.FanOnSeconds != 15 {
		t.Errorf("a fanOnSeconds = %v, want 15", a.FanOnSeconds)
	}
	// b: steady 2000 rpm apart from one missing reading; the missing
	// reading breaks the pair (no switch, no time charged), the gap
	// breaks it again — but the two post-gap samples pair with each
	// other, so 5s + 5s of spinning time.
	if b.Switches != 0 {
		t.Errorf("b switches = %d, want 0", b.Switches)
	}
	if b.FanOnSeconds != 10 {
		t.Errorf("b fanOnSeconds = %v, want 10", b.FanOnSeconds)
	}
}
