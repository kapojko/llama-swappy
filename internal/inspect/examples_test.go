package inspect

import (
	"path/filepath"
	"slices"
	"testing"
)

// TestExampleStrataScripts parses the Strata run scripts shipped in
// example/ and checks that every metadata hint line is passed
// correctly, including the --llama-swappy-reasoning-effort-{levels,
// rejected} pseudo-flags (the engine does not answer /props, so the
// lists can only come from the script).
func TestExampleStrataScripts(t *testing.T) {
	cases := []struct {
		script         string
		contextSize    int
		slots          int
		reasoning      bool
		vision         bool
		effort         string
		levels         []string
		rejected       []string
	}{
		{
			script:      "run_qwen4-35b-a3b_strata.sh",
			contextSize: 262144,
			slots:       1,
			reasoning:   true,
			vision:      true, // ': --vision' hint line
			effort:      "high",
			levels:      []string{"low", "high", "xhigh"},
			rejected:    []string{"minimal", "medium", "max"},
		},
		{
			script:      "run_inkling-2-mini_strata.sh",
			contextSize: 131072,
			slots:       1,
			reasoning:   true,
			vision:      false, // no --vision hint: the engine cannot read pictures
			effort:      "medium",
			levels:      []string{"none", "minimal", "low", "medium", "high", "max"},
			rejected:    nil, // no rejected hint line
		},
	}
	for _, tc := range cases {
		t.Run(tc.script, func(t *testing.T) {
			path := filepath.Join("..", "..", "example", tc.script)
			info, err := Inspect(path, 12390)
			if err != nil {
				t.Fatalf("Inspect(%s): %v", tc.script, err)
			}
			if info.ContextSize != tc.contextSize {
				t.Errorf("ContextSize = %d, want %d", info.ContextSize, tc.contextSize)
			}
			if info.Slots != tc.slots {
				t.Errorf("Slots = %d, want %d", info.Slots, tc.slots)
			}
			if info.Reasoning == nil || *info.Reasoning != tc.reasoning {
				t.Errorf("Reasoning = %v, want %v", info.Reasoning, tc.reasoning)
			}
			if tc.vision {
				if info.Vision == nil || !*info.Vision {
					t.Errorf("Vision = %v, want true", info.Vision)
				}
			} else if info.Vision != nil {
				t.Errorf("Vision = %v, want nil (no hint line)", *info.Vision)
			}
			if info.DefaultReasoningEffort != tc.effort {
				t.Errorf("DefaultReasoningEffort = %q, want %q",
					info.DefaultReasoningEffort, tc.effort)
			}
			if !slices.Equal(info.DeclaredReasoningEffortLevels, tc.levels) {
				t.Errorf("DeclaredReasoningEffortLevels = %v, want %v",
					info.DeclaredReasoningEffortLevels, tc.levels)
			}
			if !slices.Equal(info.DeclaredReasoningEffortRejected, tc.rejected) {
				t.Errorf("DeclaredReasoningEffortRejected = %v, want %v",
					info.DeclaredReasoningEffortRejected, tc.rejected)
			}
		})
	}
}