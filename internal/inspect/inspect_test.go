package inspect

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
)

const bashScript = `#!/bin/bash

# Paths
MODEL_PATH="$HOME/models/test/model.gguf"
SERVER_BIN="$HOME/llama.cpp/build/bin/llama-server"

# Check if model exists
if [ ! -f "$MODEL_PATH" ]; then
    echo "Error: Model not found at $MODEL_PATH"
    exit 1
fi

# Server run arguments
SERVER_ARGS=(
    -m "$MODEL_PATH"
    --host 0.0.0.0
    --port ${PORT:-12380}

    --n-gpu-layers all

    #-c 98304
    #-c 114688
    -c 131072
    -ctk q4_0 -ctv q4_0
    -np 1

    # -b 2048 -ub 512

    --reasoning on
    --reasoning-preserve

    --chat-template-kwargs {\"reasoning_effort\":\"high\"}
    --temp 1.0
    --threads $(nproc)
)

# Run the server
$SERVER_BIN "${SERVER_ARGS[@]}"
`

func writeFile(t *testing.T, name, content string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatalf("write %s: %v", name, err)
	}
	return path
}

func TestInspectBashScript(t *testing.T) {
	path := writeFile(t, "run.sh", bashScript)
	info, err := Inspect("env PORT=${PORT} "+path, 12390)
	if err != nil {
		t.Fatalf("Inspect: %v", err)
	}
	// The last uncommented -c wins over the commented-out values.
	if info.ContextSize != 131072 {
		t.Errorf("ContextSize = %d, want 131072", info.ContextSize)
	}
	if info.Reasoning == nil || !*info.Reasoning {
		t.Errorf("Reasoning = %v, want true", info.Reasoning)
	}
	if info.MaxTokens != 0 {
		t.Errorf("MaxTokens = %d, want 0 (not set in script)", info.MaxTokens)
	}
	if info.Vision != nil {
		t.Errorf("Vision = %v, want nil (no mmproj flag)", *info.Vision)
	}
	// The fixture sets --chat-template-kwargs {\"reasoning_effort\":\"high\"}.
	if info.DefaultReasoningEffort != "high" {
		t.Errorf("DefaultReasoningEffort = %q, want high", info.DefaultReasoningEffort)
	}
}

func TestInspectDefaultReasoningEffort(t *testing.T) {
	cases := []struct {
		name   string
		script string
		want   string
	}{
		{
			name:   "bash kwargs with escaped quotes",
			script: `exec llama-server --chat-template-kwargs {\"reasoning_effort\":\"high\"}`,
			want:   "high",
		},
		{
			name:   "powershell kwargs as separate tokens",
			script: "& llama-server '--chat-template-kwargs', '{\\\"reasoning_effort\\\":\\\"medium\\\"}'",
			want:   "medium",
		},
		{
			name:   "reasoning-effort flag, separate value token",
			script: "exec llama-server --reasoning-effort medium",
			want:   "medium",
		},
		{
			name:   "reasoning-effort equals form",
			script: "exec llama-server --reasoning-effort=xhigh",
			want:   "xhigh",
		},
		{
			name:   "reasoning-effort none disables thinking",
			script: "exec llama-server --reasoning-effort none",
			want:   "none",
		},
		{
			name:   "kwargs none",
			script: `exec llama-server --chat-template-kwargs {\"reasoning_effort\":\"none\"}`,
			want:   "none",
		},
		{
			name:   "reasoning-effort default keeps the template default",
			script: "exec llama-server --reasoning-effort default",
			want:   "",
		},
		{
			name:   "unknown level ignored",
			script: "exec llama-server --reasoning-effort bogus",
			want:   "",
		},
		{
			name:   "malformed kwargs json ignored",
			script: `exec llama-server --chat-template-kwargs {not json}`,
			want:   "",
		},
		{
			name:   "kwargs without the reasoning_effort key ignored",
			script: `exec llama-server --chat-template-kwargs {\"foo\":\"bar\"}`,
			want:   "",
		},
		{
			name:   "last uncommented occurrence wins",
			script: "exec llama-server --reasoning-effort high --chat-template-kwargs {\\\"reasoning_effort\\\":\\\"low\\\"}",
			want:   "low",
		},
		{
			name:   "commented-out value ignored",
			script: "# llama-swappy-metadata --reasoning-effort high\nexec llama-server --reasoning-effort medium",
			want:   "medium",
		},
		{
			name:   "no effort flags",
			script: "exec llama-server --reasoning on --reasoning-preserve",
			want:   "",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			// Run scripts (bash and PowerShell) are parsed line by line;
			// parse the script file the same way Inspect does for a cmd
			// that references a wrapper script.
			path := writeFile(t, "run.sh", tc.script+"\n")
			info, err := Inspect("env PORT=${PORT} "+path, 12390)
			if err != nil {
				t.Fatalf("Inspect: %v", err)
			}
			if info.DefaultReasoningEffort != tc.want {
				t.Errorf("DefaultReasoningEffort = %q, want %q", info.DefaultReasoningEffort, tc.want)
			}
		})
	}
}

func TestInspectCRLFLineEndings(t *testing.T) {
	crlf := "# comment\r\nSERVER_ARGS=(\r\n    #-c 4096\r\n    -c 65536\r\n    --reasoning off\r\n)\r\n"
	path := writeFile(t, "run.sh", crlf)
	info, err := Inspect(path, 0)
	if err != nil {
		t.Fatalf("Inspect: %v", err)
	}
	if info.ContextSize != 65536 {
		t.Errorf("ContextSize = %d, want 65536", info.ContextSize)
	}
	if info.Reasoning == nil || *info.Reasoning {
		t.Errorf("Reasoning = %v, want false", info.Reasoning)
	}
}

func TestInspectPowerShellScript(t *testing.T) {
	ps1 := `# PowerShell wrapper
$MODEL = "$HOME\models\test\model.gguf"
$args = @(
    '-m', $MODEL,
    '--host', '0.0.0.0',
    '-c', '147456',
    '--max-tokens', '8192',
    '--reasoning', 'on'
)
& llama-server @args
`
	path := writeFile(t, "run.ps1", ps1)
	info, err := Inspect("pwsh -File "+path, 0)
	if err != nil {
		t.Fatalf("Inspect: %v", err)
	}
	if info.ContextSize != 147456 {
		t.Errorf("ContextSize = %d, want 147456", info.ContextSize)
	}
	if info.MaxTokens != 8192 {
		t.Errorf("MaxTokens = %d, want 8192", info.MaxTokens)
	}
	if info.Reasoning == nil || !*info.Reasoning {
		t.Errorf("Reasoning = %v, want true", info.Reasoning)
	}
}

func TestInspectCtxSizeEqualsForm(t *testing.T) {
	path := writeFile(t, "run.sh", "#!/bin/bash\nllama-server --ctx-size=8192 --reasoning=true\n")
	info, err := Inspect(path, 0)
	if err != nil {
		t.Fatalf("Inspect: %v", err)
	}
	if info.ContextSize != 8192 {
		t.Errorf("ContextSize = %d, want 8192", info.ContextSize)
	}
	if info.Reasoning == nil || !*info.Reasoning {
		t.Errorf("Reasoning = %v, want true", info.Reasoning)
	}
}

func TestInspectNoContextFlag(t *testing.T) {
	path := writeFile(t, "run.sh", "#!/bin/bash\nllama-server -m model.gguf --reasoning\n")
	info, err := Inspect(path, 0)
	if err != nil {
		t.Fatalf("Inspect: %v", err)
	}
	// Absent -c leaves ContextSize unknown (not an error); bare
	// --reasoning means on.
	if info.ContextSize != 0 {
		t.Errorf("ContextSize = %d, want 0 (unknown)", info.ContextSize)
	}
	if info.Reasoning == nil || !*info.Reasoning {
		t.Errorf("Reasoning = %v, want true (bare flag)", info.Reasoning)
	}
}

func TestInspectParallelSlots(t *testing.T) {
	// -c is the total context; llama-server divides it equally among
	// the -np slots, so the per-request context is c/np. The script
	// intentionally sets -np before -c to check order independence,
	// with a commented-out -np that must be ignored.
	script := "#!/bin/bash\n" +
		"llama-server -m model.gguf\n" +
		"    #-np 2\n" +
		"    -np 4\n" +
		"    -c 147456\n"
	path := writeFile(t, "run.sh", script)
	info, err := Inspect(path, 0)
	if err != nil {
		t.Fatalf("Inspect: %v", err)
	}
	if info.Slots != 4 {
		t.Errorf("Slots = %d, want 4", info.Slots)
	}
	if info.ContextSize != 36864 { // 147456 / 4
		t.Errorf("ContextSize = %d, want 36864 (total divided by slots)", info.ContextSize)
	}
	// MaxTokens derivation must use the per-request context.
	if got := MaxTokens(0, info); got != 36864 {
		t.Errorf("MaxTokens = %d, want 36864", got)
	}
}

func TestInspectParallelEqualsForm(t *testing.T) {
	path := writeFile(t, "run.sh", "#!/bin/bash\nllama-server --parallel=2 -c 8192\n")
	info, err := Inspect(path, 0)
	if err != nil {
		t.Fatalf("Inspect: %v", err)
	}
	if info.Slots != 2 {
		t.Errorf("Slots = %d, want 2", info.Slots)
	}
	if info.ContextSize != 4096 { // 8192 / 2
		t.Errorf("ContextSize = %d, want 4096", info.ContextSize)
	}
}

func TestInspectNoParallelFlag(t *testing.T) {
	// Without -np/--parallel the context stays as-is and Slots is 0
	// (llama-server then runs a single slot).
	path := writeFile(t, "run.sh", "#!/bin/bash\nllama-server -c 8192\n")
	info, err := Inspect(path, 0)
	if err != nil {
		t.Fatalf("Inspect: %v", err)
	}
	if info.Slots != 0 {
		t.Errorf("Slots = %d, want 0 (flag absent)", info.Slots)
	}
	if info.ContextSize != 8192 {
		t.Errorf("ContextSize = %d, want 8192", info.ContextSize)
	}
}

func TestInspectMissingFile(t *testing.T) {
	if _, err := Inspect("env PORT=${PORT} /nonexistent/run.sh", 12390); err == nil {
		t.Fatal("expected error for missing script")
	}
}

func TestInspectBinaryFile(t *testing.T) {
	// A .sh file with binary content must be rejected.
	path := writeFile(t, "run.sh", "\x00\x01\x02not-a-text-file\x00")
	if _, err := Inspect(path, 0); err == nil {
		t.Fatal("expected error for binary script")
	}
}

func TestInspectDirectCommandLine(t *testing.T) {
	// No wrapper script: the cmd itself is parsed as server args.
	info, err := Inspect(`llama-server -m model.gguf --port ${PORT} -c 8192 --reasoning off`, 12390)
	if err != nil {
		t.Fatalf("Inspect: %v", err)
	}
	if info.ContextSize != 8192 {
		t.Errorf("ContextSize = %d, want 8192", info.ContextSize)
	}
	if info.Reasoning == nil || *info.Reasoning {
		t.Errorf("Reasoning = %v, want false", info.Reasoning)
	}
}

func TestInspectPortSubstitution(t *testing.T) {
	// The ${PORT} placeholder in the script path must be substituted
	// with the port before the file is read.
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "run_12390.sh"),
		[]byte("#!/bin/bash\nllama-server -c 1024\n"), 0o600); err != nil {
		t.Fatalf("write script: %v", err)
	}
	info, err := Inspect("env PORT=${PORT} "+filepath.Join(dir, `run_${PORT}.sh`), 12390)
	if err != nil {
		t.Fatalf("Inspect: %v", err)
	}
	if info.ContextSize != 1024 {
		t.Errorf("ContextSize = %d, want 1024", info.ContextSize)
	}
}

func TestMaxTokensResolution(t *testing.T) {
	cases := []struct {
		name     string
		explicit int
		info     Info
		want     int
	}{
		{"explicit wins", 4096, Info{ContextSize: 131072}, 4096},
		{"script max-tokens", 0, Info{ContextSize: 131072, MaxTokens: 16384}, 16384},
		{"derived from context", 0, Info{ContextSize: 40960}, 40960},
		{"derived from large context", 0, Info{ContextSize: 131072}, 131072},
		{"unknown context, nothing else", 0, Info{}, 0},
		{"explicit with unknown context", 8192, Info{}, 8192},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := MaxTokens(tc.explicit, tc.info); got != tc.want {
				t.Errorf("MaxTokens = %d, want %d", got, tc.want)
			}
		})
	}
}

func TestInspectVisionFromMmproj(t *testing.T) {
	// An mmproj file makes llama-server read images. The value is a
	// variable, and --mmproj-offload next to it must not confuse the
	// parsing.
	script := "#!/bin/bash\n" +
		"MMPROJ=\"$HOME/models/mmproj-BF16.gguf\"\n" +
		"llama-server -m model.gguf -mm \"$MMPROJ\" --mmproj-offload\n"
	path := writeFile(t, "run.sh", script)
	info, err := Inspect(path, 0)
	if err != nil {
		t.Fatalf("Inspect: %v", err)
	}
	if info.Vision == nil || !*info.Vision {
		t.Errorf("Vision = %v, want true (-mm)", info.Vision)
	}
}

func TestInspectVisionPowerShellMmproj(t *testing.T) {
	// PowerShell array syntax: '-mm', $mmprojPath
	ps1 := `$mmprojPath = 'D:\Models\mmproj-BF16.gguf'
$serverArgs = @(
    '-m', $modelPath
    '-mm', $mmprojPath
    '--mmproj-offload'
)
`
	path := writeFile(t, "run.ps1", ps1)
	info, err := Inspect("powershell -File "+path, 0)
	if err != nil {
		t.Fatalf("Inspect: %v", err)
	}
	if info.Vision == nil || !*info.Vision {
		t.Errorf("Vision = %v, want true (-mm)", info.Vision)
	}
}

func TestInspectVisionMmprojEqualsForm(t *testing.T) {
	path := writeFile(t, "run.sh", "#!/bin/bash\nllama-server -m model.gguf --mmproj=/models/mmproj.gguf\n")
	info, err := Inspect(path, 0)
	if err != nil {
		t.Fatalf("Inspect: %v", err)
	}
	if info.Vision == nil || !*info.Vision {
		t.Errorf("Vision = %v, want true (--mmproj=...)", info.Vision)
	}
}

func TestInspectNoMmprojFlag(t *testing.T) {
	// --mmproj-offload alone does not name an image reader, and a
	// commented-out -mm must be ignored.
	script := "#!/bin/bash\n" +
		"#llama-server -mm \"$MMPROJ\"\n" +
		"llama-server -m model.gguf --mmproj-offload\n"
	path := writeFile(t, "run.sh", script)
	info, err := Inspect(path, 0)
	if err != nil {
		t.Fatalf("Inspect: %v", err)
	}
	if info.Vision != nil {
		t.Errorf("Vision = %v, want nil", *info.Vision)
	}
}

func TestInspectVisionStrataPseudoCommand(t *testing.T) {
	// Strata keeps its engine flags in its own JSON config, so a
	// launcher declares image support with a no-op hint line.
	script := "# run_qwen3.8-flash-next_strata.ps1\n" +
		"function llama-swappy-metadata {}\n" +
		"llama-swappy-metadata -c 204800 -np 1 --reasoning on --vision\n" +
		"& $python $server --engine strata --config $config --port $Port\n"
	path := writeFile(t, "run.ps1", script)
	info, err := Inspect("powershell -File "+path, 12390)
	if err != nil {
		t.Fatalf("Inspect: %v", err)
	}
	if info.ContextSize != 204800 {
		t.Errorf("ContextSize = %d, want 204800", info.ContextSize)
	}
	if info.Vision == nil || !*info.Vision {
		t.Errorf("Vision = %v, want true (hint line)", info.Vision)
	}
}

func TestInspectVisionStrataDevice(t *testing.T) {
	// Strata accepts a device name after --vision ("cpu", "cuda:1").
	path := writeFile(t, "run.sh", "#!/bin/bash\npython serve/server.py --engine strata --vision cpu\n")
	info, err := Inspect(path, 0)
	if err != nil {
		t.Fatalf("Inspect: %v", err)
	}
	if info.Vision == nil || !*info.Vision {
		t.Errorf("Vision = %v, want true (--vision cpu)", info.Vision)
	}
}

func TestInspectVisionStrataOff(t *testing.T) {
	// Strata's "--vision no" turns the image reader off: the last
	// uncommented occurrence wins.
	script := "#!/bin/bash\n" +
		"python serve/server.py --engine strata --vision\n" +
		"python serve/server.py --engine strata --vision no\n"
	path := writeFile(t, "run.sh", script)
	info, err := Inspect(path, 0)
	if err != nil {
		t.Fatalf("Inspect: %v", err)
	}
	if info.Vision == nil || *info.Vision {
		t.Errorf("Vision = %v, want false (--vision no)", info.Vision)
	}
}

func TestInspectVisionDirectCommandLine(t *testing.T) {
	info, err := Inspect(`llama-server -m model.gguf --mmproj /models/mmproj.gguf -c 8192`, 12390)
	if err != nil {
		t.Fatalf("Inspect: %v", err)
	}
	if info.Vision == nil || !*info.Vision {
		t.Errorf("Vision = %v, want true (--mmproj on the cmd line)", info.Vision)
	}
}

func TestInspectDeclaredReasoningEffortLists(t *testing.T) {
	// The --llama-swappy-reasoning-effort-{levels,rejected} pseudo-flags
	// declare the level lists statically (Strata-style hint lines); the
	// line tokenizer splits unquoted commas into separate tokens, so the
	// parser must collect them from the following value tokens too.
	cases := []struct {
		name         string
		script       string
		wantLevels   []string
		wantRejected []string
	}{
		{
			name:       "comma-separated hint line",
			script:     ": --llama-swappy-reasoning-effort-levels low,high,xhigh\n",
			wantLevels: []string{"low", "high", "xhigh"},
		},
		{
			name:       "equals form",
			script:     ": --llama-swappy-reasoning-effort-levels=minimal,low\n",
			wantLevels: []string{"minimal", "low"},
		},
		{
			name:       "space-separated tokens",
			script:     ": --llama-swappy-reasoning-effort-levels low high\n",
			wantLevels: []string{"low", "high"},
		},
		{
			name:       "mixed comma and space separated",
			script:     ": --llama-swappy-reasoning-effort-levels low,high xhigh\n",
			wantLevels: []string{"low", "high", "xhigh"},
		},
		{
			name:         "rejected list",
			script:       ": --llama-swappy-reasoning-effort-rejected minimal,medium,max\n",
			wantRejected: []string{"minimal", "medium", "max"},
		},
		{
			name: "both lists on separate lines",
			script: ": --llama-swappy-reasoning-effort-levels low,high,xhigh\n" +
				": --llama-swappy-reasoning-effort-rejected minimal,medium,max\n",
			wantLevels:   []string{"low", "high", "xhigh"},
			wantRejected: []string{"minimal", "medium", "max"},
		},
		{
			name:       "unknown levels dropped, known kept in order",
			script:     ": --llama-swappy-reasoning-effort-levels low,bogus,high\n",
			wantLevels: []string{"low", "high"},
		},
		{
			name:       "duplicates removed, order kept",
			script:     ": --llama-swappy-reasoning-effort-levels high,low,high\n",
			wantLevels: []string{"high", "low"},
		},
		{
			name:       "case normalized",
			script:     ": --llama-swappy-reasoning-effort-levels LOW,XHigh\n",
			wantLevels: []string{"low", "xhigh"},
		},
		{
			name:       "consumption stops at the next flag",
			script:     ": --llama-swappy-reasoning-effort-levels low -c 4096\n",
			wantLevels: []string{"low"},
		},
		{
			name:       "flag without values yields no list",
			script:     ": --llama-swappy-reasoning-effort-levels\n",
			wantLevels: nil,
		},
		{
			name:       "only unknown values yield no list",
			script:     ": --llama-swappy-reasoning-effort-levels bogus\n",
			wantLevels: nil,
		},
		{
			name: "last uncommented occurrence wins",
			script: ": --llama-swappy-reasoning-effort-levels low\n" +
				"#: --llama-swappy-reasoning-effort-levels medium\n" +
				": --llama-swappy-reasoning-effort-levels high\n",
			wantLevels: []string{"high"},
		},
		{
			name:       "commented-out hint ignored",
			script:     "# : --llama-swappy-reasoning-effort-levels low\nexec llama-server -c 8192\n",
			wantLevels: nil,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			path := writeFile(t, "run.sh", tc.script)
			info, err := Inspect(path, 12390)
			if err != nil {
				t.Fatalf("Inspect: %v", err)
			}
			if !slices.Equal(info.DeclaredReasoningEffortLevels, tc.wantLevels) {
				t.Errorf("DeclaredReasoningEffortLevels = %v, want %v",
					info.DeclaredReasoningEffortLevels, tc.wantLevels)
			}
			if !slices.Equal(info.DeclaredReasoningEffortRejected, tc.wantRejected) {
				t.Errorf("DeclaredReasoningEffortRejected = %v, want %v",
					info.DeclaredReasoningEffortRejected, tc.wantRejected)
			}
		})
	}
}

func TestInspectModelFileBashVariable(t *testing.T) {
	// -m with a variable value: resolved through the script's assignments.
	script := "#!/bin/bash\n" +
		"MODEL_PATH=\"/mnt/data/models/unsloth--X-GGUF/model-Q8_0.gguf\"\n" +
		"exec llama-server -m \"$MODEL_PATH\" -c 4096\n"
	path := writeFile(t, "run.sh", script)
	info, err := Inspect("env PORT=${PORT} "+path, 12390)
	if err != nil {
		t.Fatalf("Inspect: %v", err)
	}
	if info.ModelFile != "model-Q8_0.gguf" {
		t.Errorf("ModelFile = %q, want model-Q8_0.gguf", info.ModelFile)
	}
}

func TestInspectModelFileNestedVariable(t *testing.T) {
	// A value that itself references another variable: recursion.
	script := "#!/bin/bash\n" +
		"MDIR=\"/mnt/data/models/unsloth--X-GGUF\"\n" +
		"MODEL_PATH=\"$MDIR/UD-Q3_K_XL/model-00001-of-00002.gguf\"\n" +
		"exec llama-server -m \"$MODEL_PATH\"\n"
	path := writeFile(t, "run.sh", script)
	info, err := Inspect(path, 0)
	if err != nil {
		t.Fatalf("Inspect: %v", err)
	}
	if info.ModelFile != "model-00001-of-00002.gguf" {
		t.Errorf("ModelFile = %q, want model-00001-of-00002.gguf", info.ModelFile)
	}
}

func TestInspectModelFilePowerShellVariable(t *testing.T) {
	// PowerShell: '-m', $modelPath — the assignment is $modelPath = '...'.
	ps1 := "#!\r\n" +
		"$modelPath = 'C:\\Models\\unsloth--X-GGUF\\model-UD-Q4_K_M.gguf'\r\n" +
		"$serverArgs = @(\r\n" +
		"    '-m', $modelPath\r\n" +
		"    '-c', '8192'\r\n" +
		")\r\n" +
		"& llama-server @serverArgs\r\n"
	path := writeFile(t, "run.ps1", ps1)
	info, err := Inspect("powershell -File "+path, 0)
	if err != nil {
		t.Fatalf("Inspect: %v", err)
	}
	if info.ModelFile != "model-UD-Q4_K_M.gguf" {
		t.Errorf("ModelFile = %q, want model-UD-Q4_K_M.gguf", info.ModelFile)
	}
}

func TestInspectModelFileFirstWins(t *testing.T) {
	// The FIRST -m / --model occurrence wins (unlike every other flag).
	// The second occurrence is a variable value that would resolve to a
	// different file - it must be ignored.
	script := "#!/bin/bash\n" +
		"D=\"/mnt/data/models/unsloth--X-GGUF\"\n" +
		"P=\"model-A\"\n" +
		": -m \"/mnt/data/models/unsloth--X-GGUF/literal.gguf\"\n" +
		"exec engine --model \"$D/sub/$P-b.gguf\"\n"
	path := writeFile(t, "run.sh", script)
	info, err := Inspect(path, 0)
	if err != nil {
		t.Fatalf("Inspect: %v", err)
	}
	if info.ModelFile != "literal.gguf" {
		t.Errorf("ModelFile = %q, want literal.gguf (first occurrence wins)", info.ModelFile)
	}
}

func TestInspectModelFileFirstWinsBothForms(t *testing.T) {
	// The outcome is the same whether the first occurrence is -m or --model.
	ps1 := "#!\r\n" +
		// commented-out -m must be ignored
		"# -m commented.gguf\r\n" +
		"--model 'D:\\Models\\first.gguf'\r\n" +
		"-m 'D:\\Models\\second.gguf'\r\n"
	path := writeFile(t, "run.ps1", ps1)
	info, err := Inspect("powershell -File "+path, 0)
	if err != nil {
		t.Fatalf("Inspect: %v", err)
	}
	if info.ModelFile != "first.gguf" {
		t.Errorf("ModelFile = %q, want first.gguf (first occurrence wins)", info.ModelFile)
	}
}

func TestInspectModelFileEqualsForm(t *testing.T) {
	script := "#!/bin/bash\nexec llama-server --model=/models/file-Q8_0.gguf -c 4096\n"
	path := writeFile(t, "run.sh", script)
	info, err := Inspect(path, 0)
	if err != nil {
		t.Fatalf("Inspect: %v", err)
	}
	if info.ModelFile != "file-Q8_0.gguf" {
		t.Errorf("ModelFile = %q, want file-Q8_0.gguf", info.ModelFile)
	}
}

func TestInspectModelFileUnresolvedVariable(t *testing.T) {
	// A variable that was never assigned (or can't be statically resolved)
	// leaves the value literal; the file name cannot be derived -> empty.
	script := "#!/bin/bash\n" +
		"exec llama-server -m \"$UNKNOWN_VAR/models/model.gguf\"\n"
	path := writeFile(t, "run.sh", script)
	info, err := Inspect(path, 0)
	if err != nil {
		t.Fatalf("Inspect: %v", err)
	}
	if info.ModelFile != "" {
		t.Errorf("ModelFile = %q, want empty (unresolvable)", info.ModelFile)
	}
}

func TestInspectModelFileNoWeightsFlag(t *testing.T) {
	script := "#!/bin/bash\nexec llama-server -c 4096\n"
	path := writeFile(t, "run.sh", script)
	info, err := Inspect(path, 0)
	if err != nil {
		t.Fatalf("Inspect: %v", err)
	}
	if info.ModelFile != "" {
		t.Errorf("ModelFile = %q, want empty (no -m)", info.ModelFile)
	}
}

func TestInspectModelFileLiteralHintLine(t *testing.T) {
	// Strata-style hint line: the literal weights file declared as a
	// no-op argument.
	script := "#!/bin/bash\n" +
		": -c 262144 -np 1\n" +
		": -m \"/mnt/data/models/unsloth--X-GGUF/UD-IQ4_XS/model-00001-of-00002.gguf\"\n" +
		"exec engine --model \"$D/other.gguf\"\n"
	path := writeFile(t, "run.sh", script)
	info, err := Inspect(path, 0)
	if err != nil {
		t.Fatalf("Inspect: %v", err)
	}
	if info.ModelFile != "model-00001-of-00002.gguf" {
		t.Errorf("ModelFile = %q, want model-00001-of-00002.gguf (hint line first)", info.ModelFile)
	}
}

func TestInspectModelFileWindowsPathBasename(t *testing.T) {
	// The basename must work for Windows paths written in either direction.
	script := "#!/bin/bash\n" +
		"exec llama-server -m \"C:\\\\Models\\\\unsloth--X-GGUF\\\\model-Q4_K_M.gguf\"\n"
	path := writeFile(t, "run.sh", script)
	info, err := Inspect(path, 0)
	if err != nil {
		t.Fatalf("Inspect: %v", err)
	}
	if info.ModelFile != "model-Q4_K_M.gguf" {
		t.Errorf("ModelFile = %q, want model-Q4_K_M.gguf", info.ModelFile)
	}
}
