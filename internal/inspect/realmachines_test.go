package inspect

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"
)

// Real-machine fixtures: copies of the live llama-swap configs and their
// run scripts (testdata/machines/<machine>/, mirrored from the config
// backup repository). Every model of every machine config is parsed and
// checked against the table below, so a script change that breaks the
// metadata derivation fails the test on both Windows and Linux.
//
// The configs reference the scripts by their absolute on-machine paths
// (e.g. /home/yury/run_x.sh or D:\...\run_x.ps1); the test swaps each
// referenced script for its fixture copy before parsing.
//
// The YAML is decoded directly instead of via config.Load: the real
// configs carry machine-specific absolute paths (Linux log dirs on a
// Linux machine) that config.Validate would reject on another OS.

// wantModel is the metadata expected for one fixture model. A nil
// pointer means "not derived" (flag absent or unrecognized value).
type wantModel struct {
	contextSize int
	slots       int
	reasoning   *bool
	vision      *bool
	effort      string
	// levels / rejected are the effort level lists declared via the
	// --llama-swappy-reasoning-effort-* pseudo-flags (Strata hint
	// lines); nil when the script declares none.
	levels   []string
	rejected []string
	// modelFile is the weights file name (without a path) declared by
	// the script's first -m / --model occurrence; "" when none is
	// declared (e.g. Windows Strata scripts without a -m hint line).
	modelFile string
}

func wantBool(b bool) *bool { return &b }

var machineExpectations = map[string]map[string]wantModel{
	"DESKTOP-7BKBA4E_windows": {
		"ornith-1.5-9b": {
			contextSize: 106496, slots: 1, reasoning: wantBool(true),
			vision: nil, effort: "",
			modelFile: "Ornith-1.5-9B-Q4_K_M.gguf",
		},
		"inkling-2-mini": {
			// No --reasoning flag in the script (chat template carries it).
			contextSize: 32768, slots: 1, reasoning: nil,
			vision: nil, effort: "",
			modelFile: "Inkling-2-Mini-UD-Q2_K_XL.gguf",
		},
	},
	"ykapoyko-srv_linux": {
		"qwen3.8-27b": { // enabled: false, still parsed
			contextSize: 131072, slots: 1, reasoning: wantBool(true),
			vision: wantBool(true), effort: "medium",
			modelFile: "Qwen3.8-27B-UD-Q3_K_XL.gguf",
		},
		"daisyrose-27b": {
			contextSize: 131072, slots: 1, reasoning: wantBool(true),
			vision: wantBool(true), effort: "medium",
			modelFile: "DaisyRose-27B-Q3_K_XL.gguf",
		},
		"ornith-1.5-9b": {
			contextSize: 147456, slots: 1, reasoning: wantBool(true),
			vision: nil, effort: "",
			modelFile: "Ornith-1.5-9B-Q8_0.gguf",
		},
		"ling-3.0-tiny-np8": {
			// -c 196608 over -np 8 slots -> 24576 per request;
			// "--reasoning auto" is not an on/off value, so it is not derived.
			contextSize: 24576, slots: 8, reasoning: nil,
			vision: nil, effort: "",
			modelFile: "Ling-3.0-tiny-Q8_0.gguf",
		},
		"swift-1.5-qwen3.8-flash-next": {
			// Strata: metadata comes from the ': ...' no-op hint lines.
			contextSize: 131072, slots: 1, reasoning: wantBool(true),
			vision: wantBool(true), effort: "",
			modelFile: "Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
		},
		"qwen4-35b-a3b": {
			// Strata: level lists from the pseudo-flag hint lines.
			contextSize: 262144, slots: 1, reasoning: wantBool(true),
			vision: wantBool(true), effort: "high",
			levels:    []string{"low", "high", "xhigh"},
			rejected:  []string{"minimal", "medium", "max"},
			modelFile: "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
		},
		"inkling-2-mini": {
			// Maya: metadata from the hint lines; Maya cannot read
			// pictures, so no --vision hint.
			contextSize: 262144, slots: 1, reasoning: wantBool(true),
			vision: nil, effort: "high",
			levels:    []string{"none", "minimal", "low", "medium", "high", "max"},
			modelFile: "Inkling-2-Mini-UD-Q4_K_XL.gguf",
		},
		"nemochonk-nano-95b-a7b-preview": {
			// Strata native nemochonk engine: hint lines, the weights
			// file is the first -m occurrence (literal hint line beats
			// the later --model below with $D/$P variables).
			contextSize: 262144, slots: 1, reasoning: wantBool(true),
			vision: wantBool(true), effort: "high",
			levels:    []string{"low", "high", "max"},
			modelFile: "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf",
		},
	},
	"YKAPOYKO-WS_windows": {
		"qwen3.8-27b": {
			contextSize: 167936, slots: 1, reasoning: wantBool(true),
			vision: wantBool(true), effort: "medium",
			modelFile: "Qwen3.8-27B-UD-Q4_K_M.gguf",
		},
		"qwen3.8-flash-next": {
			// Strata: metadata from the llama-swappy-metadata hint line.
			// No -m hint yet (Windows scripts are updated later).
			contextSize: 204800, slots: 1, reasoning: wantBool(true),
			vision: wantBool(true), effort: "",
		},
		"qwen4-35b-a3b": {
			// Strata: metadata from the hint line; no -m hint yet.
			contextSize: 262144, slots: 1, reasoning: wantBool(true),
			vision: wantBool(true), effort: "high",
			levels:   []string{"low", "high", "xhigh"},
			rejected: []string{"minimal", "medium", "max"},
		},
		"inkling-2-mini": {
			// Maya: hint line; Maya cannot read pictures, no --vision
			// hint. No -m hint yet.
			contextSize: 262144, slots: 1, reasoning: wantBool(true),
			vision: nil, effort: "high",
			levels: []string{"none", "minimal", "low", "medium", "high", "max"},
		},
		"inkling-2-mini-llama": {
			// llama.cpp variant (disabled): -m from the $serverArgs.
			contextSize: 262144, slots: 1, reasoning: wantBool(true),
			vision: wantBool(true), effort: "medium",
			modelFile: "Inkling-2-Mini-UD-Q4_K_XL.gguf",
		},
		"ornith-1.5-9b": { // enabled: false, still parsed
			contextSize: 262144, slots: 1, reasoning: wantBool(true),
			vision: nil, effort: "",
			modelFile: "Ornith-1.5-9B-Q8_0.gguf",
		},
	},
}

// TestRealMachineScriptsParse parses every model of every real-machine
// fixture config and compares the derived metadata with the table.
func TestRealMachineScriptsParse(t *testing.T) {
	checkMachineConfigs(t, filepath.Join("..", "..", "testdata", "machines"), machineExpectations)
}

// checkMachineConfigs parses every model of every machine config found
// directly under root (<machine>/llama-swap-config.yaml) and checks the
// metadata against want. Every run_* script in a machine directory must
// be referenced by the config, so a newly added script cannot slip
// through untested.
func checkMachineConfigs(t *testing.T, root string, want map[string]map[string]wantModel) {
	t.Helper()
	machines, err := os.ReadDir(root)
	if err != nil {
		t.Fatalf("read %s: %v", root, err)
	}
	if len(machines) != len(want) {
		t.Fatalf("%s holds %d machines, want %d (fixture and table out of sync)",
			root, len(machines), len(want))
	}
	for _, md := range machines {
		if !md.IsDir() {
			continue
		}
		machine := md.Name()
		wantModels, ok := want[machine]
		if !ok {
			t.Errorf("machine %q: no expectations table entry", machine)
			continue
		}
		cfgPath := filepath.Join(root, machine, "llama-swap-config.yaml")
		data, err := os.ReadFile(cfgPath)
		if err != nil {
			t.Errorf("machine %q: read config: %v", machine, err)
			continue
		}
		var cf struct {
			StartPort int `yaml:"startPort"`
			Models    map[string]struct {
				Cmd string `yaml:"cmd"`
			} `yaml:"models"`
		}
		if err := yaml.Unmarshal(data, &cf); err != nil {
			t.Errorf("machine %q: parse config: %v", machine, err)
			continue
		}
		referencedScripts := map[string]bool{}
		if len(cf.Models) != len(wantModels) {
			t.Errorf("machine %q: config holds %d models, table has %d",
				machine, len(cf.Models), len(wantModels))
		}
		for key, m := range cf.Models {
			want, ok := wantModels[key]
			if !ok {
				t.Errorf("machine %q model %q: no expectations entry", machine, key)
				continue
			}
			// Swap the machine-absolute script path for the fixture copy.
			tokens := ScriptTokens(m.Cmd, cf.StartPort)
			if len(tokens) != 1 {
				t.Errorf("machine %q model %q: %d script tokens in cmd, want 1: %v",
					machine, key, len(tokens), tokens)
				continue
			}
			// The cmd may carry a Windows path while the test runs on
			// Linux (or vice versa): take the base name under both
			// separators.
			base := scriptBase(tokens[0])
			fixture := filepath.Join(root, machine, base)
			if _, err := os.Stat(fixture); err != nil {
				t.Errorf("machine %q model %q: fixture script missing: %v", machine, key, err)
				continue
			}
			referencedScripts[base] = true
			info, err := Inspect(strings.ReplaceAll(m.Cmd, tokens[0], fixture), cf.StartPort)
			if err != nil {
				t.Errorf("machine %q model %q: Inspect: %v", machine, key, err)
				continue
			}
			if info.ContextSize != want.contextSize {
				t.Errorf("machine %q model %q: ContextSize = %d, want %d",
					machine, key, info.ContextSize, want.contextSize)
			}
			if info.Slots != want.slots {
				t.Errorf("machine %q model %q: Slots = %d, want %d",
					machine, key, info.Slots, want.slots)
			}
			if !sameBool(info.Reasoning, want.reasoning) {
				t.Errorf("machine %q model %q: Reasoning = %v, want %v",
					machine, key, boolVal(info.Reasoning), boolVal(want.reasoning))
			}
			if !sameBool(info.Vision, want.vision) {
				t.Errorf("machine %q model %q: Vision = %v, want %v",
					machine, key, boolVal(info.Vision), boolVal(want.vision))
			}
			if info.DefaultReasoningEffort != want.effort {
				t.Errorf("machine %q model %q: DefaultReasoningEffort = %q, want %q",
					machine, key, info.DefaultReasoningEffort, want.effort)
			}
			if !slices.Equal(info.DeclaredReasoningEffortLevels, want.levels) {
				t.Errorf("machine %q model %q: DeclaredReasoningEffortLevels = %v, want %v",
					machine, key, info.DeclaredReasoningEffortLevels, want.levels)
			}
			if !slices.Equal(info.DeclaredReasoningEffortRejected, want.rejected) {
				t.Errorf("machine %q model %q: DeclaredReasoningEffortRejected = %v, want %v",
					machine, key, info.DeclaredReasoningEffortRejected, want.rejected)
			}
			if info.ModelFile != want.modelFile {
				t.Errorf("machine %q model %q: ModelFile = %q, want %q",
					machine, key, info.ModelFile, want.modelFile)
			}
		}
		// Every run script in the fixture directory must be referenced by
		// the config, so a newly added script cannot slip through untested.
		entries, err := os.ReadDir(filepath.Join(root, machine))
		if err != nil {
			t.Errorf("machine %q: read dir: %v", machine, err)
			continue
		}
		for _, e := range entries {
			name := e.Name()
			if strings.HasPrefix(name, "run_") && !referencedScripts[name] {
				t.Errorf("machine %q: script %q is not referenced by any model cmd", machine, name)
			}
		}
	}
}

// scriptBase returns the file name of a path written with either
// slash direction, regardless of the host OS.
func scriptBase(p string) string {
	if i := strings.LastIndexAny(p, `/\`); i >= 0 {
		return p[i+1:]
	}
	return p
}

func sameBool(a, b *bool) bool {
	if a == nil || b == nil {
		return a == nil && b == nil
	}
	return *a == *b
}

func boolVal(b *bool) string {
	if b == nil {
		return "nil"
	}
	if *b {
		return "true"
	}
	return "false"
}
