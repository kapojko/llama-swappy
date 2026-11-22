package monitor

import (
	"sort"
	"strconv"
	"time"
)

// The fan pass: read-time statistics over the fan tachometer, shared
// by the endpoint's ring and file windows. Two derived views live
// here:
//
//   - FanRpmDelta, |ΔRPM| against the previous sample of the same
//     GPU, set on the samples themselves so the generic combine
//     reduces it like any field (avgMinute, maxDay/maxWeek of the
//     worst 5-second fan step — the "hunting" metric);
//   - FanStats, the 0 <-> nonzero switch count and the time-weighted
//     spinning time per GPU, served as the fanDay/fanWeek blocks.
//
// Both walk the same sample pairs with the same two rules, inherited
// from the fail-safe doctrine: a missing tachometer reading (probe
// failure, absent GPU) never fabricates a delta, a switch or
// spinning time, and two samples only pair when they are close
// enough in time (a monitor restart gap must not count as a fan
// event). The JSONL log is never touched: the pass runs on the
// in-memory ring and on freshly decoded log samples only.

// fanPairGapFactor is how many sampling intervals two consecutive
// samples may span and still be treated as a pair. The regular
// cadence is one interval; a factor allows for scheduler jitter
// without pairing across a monitor downtime, whose length is unknown
// and whose first sample must not be charged as a fan event.
const fanPairGapFactor = 3

// gpuKey is the pairing identity of one GPU row: the stable ID when
// the backend provides one, else the DRM index — the same preference
// elemKey applies when combining samples, so both walks pair devices
// identically.
func gpuKey(g GPUSample) string {
	if g.ID != "" {
		return "id:" + g.ID
	}
	return "idx:" + strconv.Itoa(g.Index)
}

// paired reports whether two consecutive samples are close enough to
// form a fan pair.
func fanPaired(prevTS, curTS time.Time, interval time.Duration) bool {
	return interval <= 0 || curTS.Sub(prevTS) <= fanPairGapFactor*interval
}

// enrichFanDeltas sets FanRpmDelta on every sample of a window, in
// place: |ΔRPM| against the previous sample of the same GPU. The
// first sample of the window has no predecessor and keeps a nil
// delta; so does any sample whose GPU was absent from the previous
// one or whose tachometer reading is missing on either side.
func enrichFanDeltas(samples []Sample, interval time.Duration) {
	for i := 1; i < len(samples); i++ {
		setFanDelta(&samples[i-1], &samples[i], interval)
	}
}

// setFanDelta computes cur's per-GPU |ΔRPM| against prev and writes
// it into cur. It must only run on sample storage the caller owns
// (a fresh decode or a copied ring) — never on a shared cache entry
// the caller did not mean to change.
func setFanDelta(prev, cur *Sample, interval time.Duration) {
	if !fanPaired(prev.TS, cur.TS, interval) {
		return
	}
	for i := range cur.GPUs {
		if cur.GPUs[i].FanRPM == nil {
			continue
		}
		for j := range prev.GPUs {
			if gpuKey(prev.GPUs[j]) != gpuKey(cur.GPUs[i]) {
				continue
			}
			if prev.GPUs[j].FanRPM == nil {
				break // probe failed on one side: no delta
			}
			d := *cur.GPUs[i].FanRPM - *prev.GPUs[j].FanRPM
			if d < 0 {
				d = -d
			}
			cur.GPUs[i].FanRpmDelta = iptr(d)
			break
		}
	}
}

// fanPass reduces a sample window into per-GPU fan statistics: the
// 0 <-> nonzero RPM transitions between consecutive samples and the
// time-weighted spinning time (a sample's interval is charged to the
// fan state of the sample before it; the final sample's trailing
// interval is not counted). Only GPUs that reported a tachometer
// reading at least once get a row; GPUs are paired by the same
// identity rule as the combine pass. The input is not modified.
func fanPass(samples []Sample, interval time.Duration) []FanStats {
	type state struct {
		stats   FanStats
		seen    bool // at least one tachometer reading in the window
		hasPrev bool
		prevRPM int
		prevTS  time.Time
	}
	acc := map[string]*state{}
	for i := range samples {
		s := &samples[i]
		for j := range s.GPUs {
			g := &s.GPUs[j]
			key := gpuKey(*g)
			st := acc[key]
			if st == nil {
				st = &state{stats: FanStats{Index: g.Index, ID: g.ID}}
				acc[key] = st
			}
			if g.FanRPM == nil {
				// No reading this sample: the next one has no
				// predecessor to pair with.
				st.hasPrev = false
				continue
			}
			if st.hasPrev && fanPaired(st.prevTS, s.TS, interval) {
				if (st.prevRPM == 0) != (*g.FanRPM == 0) {
					st.stats.Switches++
				}
				if st.prevRPM > 0 {
					st.stats.FanOnSeconds += s.TS.Sub(st.prevTS).Seconds()
				}
			}
			st.seen = true
			st.hasPrev = true
			st.prevRPM = *g.FanRPM
			st.prevTS = s.TS
		}
	}
	out := make([]FanStats, 0, len(acc))
	for _, st := range acc {
		if st.seen {
			out = append(out, st.stats)
		}
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Index != out[j].Index {
			return out[i].Index < out[j].Index
		}
		return out[i].ID < out[j].ID
	})
	return out
}
