// Package inspect derives static metadata about a model (context size,
// max output tokens, reasoning and image input support) from its run
// script or command line. The metadata is logged at startup and
// reported by the /llama-swappy/info endpoint so clients (e.g. the pi
// agent) can configure the model automatically.
package inspect

import (
	"bytes"
	"fmt"
	"log/slog"
	"os"
	"strconv"
	"strings"
)

// Info holds metadata derived from a model's run script or command
// line. The zero value means "unknown" for every field.
type Info struct {
	// ModelFile is the file name (without a path) of the model's
	// weights file, from the first -m / --model occurrence in the
	// script (resolved through simple parameter substitution — see
	// collectAssignments and substitute). Empty when the script
	// declares no weights file or the value cannot be resolved.
	ModelFile string
	// modelFileSeen records whether a -m / --model occurrence has
	// been consumed (the first one wins, like the task specifies;
	// other flags use last-wins). The unexported field keeps the
	// "first wins" state out of the serialized Info.
	modelFileSeen bool
	// ContextSize is the per-request context size: the llama-server
	// total context (-c / --ctx-size) divided by the number of
	// parallel slots (-np / --parallel), because llama-server splits
	// the context equally among slots and a single request only ever
	// sees its slot's share. Zero means the script does not set -c
	// (llama-server then defaults to 4096).
	ContextSize int
	// Slots is the number of parallel slots (-np / --parallel).
	// Zero means the flag is absent (llama-server's own default then
	// applies: one slot on older builds, auto on newer ones).
	Slots int
	// MaxTokens is an explicit --max-tokens value from the script.
	// Zero means the script does not set it.
	MaxTokens int
	// Reasoning is set when the script configures --reasoning; nil
	// means the flag is absent.
	Reasoning *bool
	// Vision is set when the script declares an image reader:
	// llama-server's -mm/--mmproj (an mmproj file) or a runner's
	// --vision (Strata: bare, a device name, or on/off). nil means no
	// image support was declared.
	Vision *bool
	// DefaultReasoningEffort is the reasoning effort level the script
	// sets as the server-side default, from --reasoning-effort LEVEL or
	// --chat-template-kwargs {"reasoning_effort": "..."} (the last
	// uncommented occurrence wins). Empty means the script declares no
	// default and the chat template's own default applies.
	DefaultReasoningEffort string
	// DeclaredReasoningEffortLevels and DeclaredReasoningEffortRejected
	// are the level lists the script declares via the llama-swappy
	// pseudo-flags --llama-swappy-reasoning-effort-levels and
	// --llama-swappy-reasoning-effort-rejected (comma-separated lists of
	// known levels, e.g. on a Strata ': ...' hint line, whose engine does
	// not answer /props). They carry the same meaning as the probed caps
	// and take precedence over them in /llama-swappy/info. nil means the
	// script declares no list.
	DeclaredReasoningEffortLevels   []string
	DeclaredReasoningEffortRejected []string
}

// normalizeLevels cleans a declared effort level list: lower-cased and
// trimmed, unknown levels dropped with a warning (a typo in a script
// must not become a level clients are offered), duplicates removed,
// declaration order kept (scripts list levels lowest to highest). It
// returns nil when no known level remains.
func normalizeLevels(vals []string) []string {
	var out []string
	seen := map[string]bool{}
	for _, v := range vals {
		l := normalizeEffort(v)
		if l == "" {
			if t := strings.TrimSpace(v); t != "" {
				slog.Default().Warn("ignored unknown reasoning effort level in run script",
					"level", t)
			}
			continue
		}
		if !seen[l] {
			seen[l] = true
			out = append(out, l)
		}
	}
	return out
}

// isVarName reports whether s is a simple script variable name: an
// optional leading '$' (PowerShell) followed by a letter, underscore
// or digit (not a digit first), e.g. "MODEL_PATH", "$modelPath".
func isVarName(s string) bool {
	if strings.HasPrefix(s, "$") {
		s = s[1:]
	}
	if len(s) == 0 {
		return false
	}
	for i, r := range s {
		if i == 0 {
			if !((r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || r == '_') {
				return false
			}
			continue
		}
		if !((r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '_') {
			return false
		}
	}
	return true
}

// normalizeVarName strips the leading '$' that PowerShell uses on
// variable names, so "$modelPath" and the bare bash name "modelPath"
// key the same map.
func normalizeVarName(s string) string {
	return strings.TrimPrefix(s, "$")
}

// collectAssignments scans a run script for simple single-line variable
// assignments and returns their literal values. Both spellings work:
// bash VAR="value" / VAR='value' / VAR=value / export VAR=value (the
// token is then "VAR=value") and PowerShell $VAR = 'value' / $VAR = "value"
// (the tokenizer yields "$VAR", "=", "value" as three tokens). Only
// literal values are recorded — $VAR references inside another value
// are kept as-is and resolved later by substitute (recursively), so
// MODEL_PATH="$MDIR/sub/file.gguf" with MDIR=... resolves correctly.
// Lines starting with '#' are ignored, as are the parts of a line after
// a '#'; later assignments win, matching how the flags work.
func collectAssignments(text string) map[string]string {
	vars := map[string]string{}
	for _, line := range strings.Split(text, "\n") {
		line = strings.TrimRight(line, "\r")
		line = strings.TrimLeft(line, " \t")
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		tokens := tokensBeforeComment(line)
		for i := 0; i < len(tokens); i++ {
			tok := tokens[i]
			// Bash form: "VAR=value" (quotes already stripped by the
			// tokenizer). The first '=' splits name and value; anything
			// that does not look like an assignment is skipped.
			if j := strings.IndexByte(tok, '='); j > 0 {
				name := normalizeVarName(tok[:j])
				if isVarName(name) {
					vars[name] = tok[j+1:]
					continue
				}
			}
			// PowerShell form: "$name" "=" "value" as three tokens.
			if tok == "=" && i > 0 && i+1 < len(tokens) && isVarName(tokens[i-1]) {
				vars[normalizeVarName(tokens[i-1])] = tokens[i+1]
			}
		}
	}
	return vars
}

// substitute expands $VAR and ${VAR} placeholders in value using the
// assignments recorded by collectAssignments. The substitution is
// recursive (a value may itself reference other variables, e.g.
// MODEL_PATH="$MDIR/..."), depth-limited so a cyclic assignment can
// never loop forever. Unknown variables and malformed placeholders
// (e.g. ${VAR:-default}) are left as-is.
func substitute(value string, vars map[string]string, depth int) string {
	if depth > 16 {
		return value
	}
	var b strings.Builder
	b.Grow(len(value))
	for i := 0; i < len(value); {
		if value[i] == '$' && i+1 < len(value) {
			if value[i+1] == '{' {
				if j := strings.IndexByte(value[i+2:], '}'); j >= 0 {
					name := value[i+2 : i+2+j]
					if isVarName(name) {
						if v, ok := vars[normalizeVarName(name)]; ok {
							b.WriteString(substitute(v, vars, depth+1))
							i = i + 2 + j + 1
							continue
						}
					}
				}
			} else if isVarNameStart(value[i+1]) {
				j := i + 1
				for j < len(value) && isVarChar(value[j]) {
					j++
				}
				name := value[i+1 : j]
				if v, ok := vars[normalizeVarName(name)]; ok {
					b.WriteString(substitute(v, vars, depth+1))
					i = j
					continue
				}
			}
		}
		b.WriteByte(value[i])
		i++
	}
	return b.String()
}

// isVarNameStart reports whether r may start a variable name.
func isVarNameStart(r byte) bool {
	return (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || r == '_'
}

// isVarChar reports whether r may appear in a variable name after the
// first character.
func isVarChar(r byte) bool {
	return (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '_'
}

// modelFileBasename returns the file name of a path written with either
// slash direction (e.g. "/home/yury/x/y.gguf" → "y.gguf",
// "C:\Models\x\y.gguf" → "y.gguf"). A path with no separator is
// returned unchanged.
func modelFileBasename(path string) string {
	if i := strings.LastIndexAny(path, `/\\`); i >= 0 {
		return path[i+1:]
	}
	return path
}

// collectLevelValues gathers the tokens of a declared effort level
// list. The line tokenizer splits unquoted commas into separate tokens,
// so "low,high,xhigh" arrives as three of them — and in the equals form
// (--flag=minimal,low) even the first fragment ends up glued to the
// flag while the rest follow as plain value tokens. The list is
// therefore the equals-form value (if any) plus every following token
// that is a value rather than a flag. It returns the list values and
// the index of the first token the caller must not consume again.
func collectLevelValues(tokens []string, start int, hasVal bool, val string) ([]string, int) {
	var vals []string
	if hasVal {
		vals = append(vals, strings.Split(val, ",")...)
	}
	for i := start; i < len(tokens); i++ {
		v, ok := flagValue(tokens[i])
		if !ok {
			return vals, i
		}
		vals = append(vals, strings.Split(v, ",")...)
	}
	return vals, len(tokens)
}

// effortLevels are the reasoning effort levels llama-server and its
// chat templates know ("none" disables thinking). "default" is the
// --reasoning-effort spelling for "keep the template default" and is
// deliberately not a level.
var effortLevels = map[string]bool{
	"none": true, "minimal": true, "low": true, "medium": true,
	"high": true, "xhigh": true, "max": true,
}

// normalizeEffort returns val in lower case when it is a known
// reasoning effort level, "" otherwise (so typos and "default" are
// ignored rather than reported as a bogus default).
func normalizeEffort(val string) string {
	v := strings.ToLower(strings.TrimSpace(val))
	if effortLevels[v] {
		return v
	}
	return ""
}

// effortFromTemplateKwargs extracts the reasoning_effort key from a
// --chat-template-kwargs value. Run scripts spell it as JSON, often
// with escaped quotes (bash: {\"reasoning_effort\":\"high\"}, the
// same literal text PowerShell single quotes pass through), but the
// tokenizer has already consumed the double quotes as shell quoting
// characters (and PowerShell strips its own single quotes), so the
// surviving token is a key:value blob like {\"reasoning_effort:high\}.
// Backslashes, leftover quotes and the JSON braces are normalized away
// and the pairs are parsed leniently; a missing key or an unknown level
// yields "".
func effortFromTemplateKwargs(val string) string {
	cleaned := strings.NewReplacer(`\`, "", `"`, "").Replace(val)
	cleaned = strings.TrimPrefix(cleaned, "{")
	cleaned = strings.TrimSuffix(cleaned, "}")
	for _, pair := range strings.Split(cleaned, ",") {
		key, value, ok := strings.Cut(pair, ":")
		if ok && strings.TrimSpace(key) == "reasoning_effort" {
			return normalizeEffort(value)
		}
	}
	return ""
}

// MaxTokens resolves the per-response output token limit for a model:
// an explicit (config) value wins, then the script's --max-tokens, then
// the per-request context size. The context is the ceiling: an empty
// limit would be ambiguous for OpenAI clients, while the real
// prompt/output split depends on the request's input and is left to the
// client (Pi clamps it against the estimated input). It returns 0 when
// no value can be derived (unknown context size and no explicit setting).
func MaxTokens(explicit int, info Info) int {
	if explicit > 0 {
		return explicit
	}
	if info.MaxTokens > 0 {
		return info.MaxTokens
	}
	if info.ContextSize > 0 {
		return info.ContextSize
	}
	return 0
}

// scriptExtensions are file extensions recognized as wrapper scripts.
var scriptExtensions = []string{".sh", ".bash", ".ps1", ".bat", ".cmd"}

// isScript reports whether a command token looks like a wrapper script
// path (Unix or Windows).
func isScript(arg string) bool {
	lower := strings.ToLower(arg)
	for _, ext := range scriptExtensions {
		if strings.HasSuffix(lower, ext) {
			return true
		}
	}
	return false
}

// ScriptTokens returns the wrapper-script tokens of a model's command
// line, in order, after ${PORT} substitution and without resolving them
// to files. It is the same scan Inspect uses to decide whether to read
// a run script, exposed so other callers (config backup) can locate the
// referenced launch scripts. It returns nil when the command has no
// script token or cannot be split.
func ScriptTokens(cmd string, port int) []string {
	line := strings.ReplaceAll(cmd, "${PORT}", strconv.Itoa(port))
	args, err := splitLine(line)
	if err != nil {
		return nil
	}
	var out []string
	for _, a := range args {
		if isScript(a) {
			out = append(out, a)
		}
	}
	return out
}

// Inspect derives model metadata from the model's configured command
// line. If a token in cmd is a wrapper script (.sh, .bash, .ps1, .bat
// or .cmd) the script file is read and parsed; otherwise the command
// line itself is parsed as llama-server arguments. ${PORT} is
// substituted with port before the script path is resolved.
//
// A missing or binary script file is an error; flags that are simply
// absent leave the corresponding Info field at its zero value.
func Inspect(cmd string, port int) (Info, error) {
	line := strings.ReplaceAll(cmd, "${PORT}", strconv.Itoa(port))
	args, err := splitLine(line)
	if err != nil {
		return Info{}, fmt.Errorf("split cmd: %w", err)
	}
	for _, a := range args {
		if isScript(a) {
			return parseFile(a)
		}
	}
	return parseArgs(args), nil
}

// parseFile reads a wrapper script and extracts metadata from its
// llama-server flags.
func parseFile(path string) (Info, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return Info{}, fmt.Errorf("read script %s: %w", path, err)
	}
	if bytes.IndexByte(data[:min(len(data), 8192)], 0) >= 0 {
		return Info{}, fmt.Errorf("script %s is not a text file", path)
	}
	return parseLines(string(data)), nil
}

// parseArgs extracts metadata from a raw command line (no wrapper
// script).
func parseArgs(args []string) Info {
	var info Info
	applyFlags(args, &info, collectAssignments(strings.Join(args, " ")))
	finalize(&info)
	return info
}

// parseLines extracts metadata from a script's text. Lines starting
// with '#' (after leading whitespace) are comments and ignored, as are
// trailing comments after the code of a line; both Unix and Windows
// line endings are handled. When a flag appears several times (e.g.
// commented-out older values above the active one) the last
// uncommented occurrence wins.
func parseLines(text string) Info {
	var info Info
	vars := collectAssignments(text)
	for _, line := range strings.Split(text, "\n") {
		line = strings.TrimRight(line, "\r")
		line = strings.TrimLeft(line, " \t")
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		applyFlags(tokensBeforeComment(line), &info, vars)
	}
	finalize(&info)
	return info
}

// finalize resolves the per-request context: llama-server divides the
// total -c value equally among the -np parallel slots, so a single
// request only sees ContextSize/slots tokens (with --kv-unified a slot
// may exceed its equal share, but llama-swappy scripts do not use
// that). Without -np (or with -np 1) the context is unchanged. It runs
// after the whole script is parsed, so the relative order of -c and
// -np does not matter.
func finalize(info *Info) {
	if info.Slots > 1 && info.ContextSize > 0 {
		info.ContextSize /= info.Slots
	}
}

// tokensBeforeComment splits a script line into tokens, stopping at an
// unquoted '#'. Double and single quotes are honored and stripped. Unquoted
// ',' and ';' are treated as separators so PowerShell array syntax
// (e.g. @('-c', '131072')) parses the same as bash.
func tokensBeforeComment(line string) []string {
	var tokens []string
	var cur strings.Builder
	var quote rune
	inArg := false
	for _, r := range line {
		switch {
		case quote != 0:
			if r == quote {
				quote = 0
			} else {
				cur.WriteRune(r)
			}
		case r == '"' || r == '\'':
			quote = r
			inArg = true
		case r == '#' && !inArg:
			return tokens
		case r == ' ' || r == '\t' || r == ',' || r == ';':
			if inArg {
				tokens = append(tokens, cur.String())
				cur.Reset()
				inArg = false
			}
		default:
			cur.WriteRune(r)
			inArg = true
		}
	}
	if inArg {
		tokens = append(tokens, cur.String())
	}
	return tokens
}

// splitLine splits a command line on whitespace, treating double-quoted
// segments as a single argument (quotes stripped).
func splitLine(s string) ([]string, error) {
	var args []string
	var cur strings.Builder
	inQuote := false
	inArg := false
	for _, r := range s {
		switch {
		case r == '"':
			inQuote = !inQuote
			inArg = true
		case (r == ' ' || r == '\t') && !inQuote:
			if inArg {
				args = append(args, cur.String())
				cur.Reset()
				inArg = false
			}
		default:
			cur.WriteRune(r)
			inArg = true
		}
	}
	if inQuote {
		return nil, fmt.Errorf("unbalanced quote in cmd")
	}
	if inArg {
		args = append(args, cur.String())
	}
	return args, nil
}

// applyFlags scans tokens for the llama-server flags of interest and
// records the last occurrence of each in info — except the weights
// file (-m / --model), which keeps the FIRST occurrence. vars holds the
// script's variable assignments for simple parameter substitution.
func applyFlags(tokens []string, info *Info, vars map[string]string) {
	for i := 0; i < len(tokens); i++ {
		name, val, hasVal := splitFlag(tokens[i])
		// The level-list pseudo-flags carry a variable-length list
		// (the tokenizer splits commas into separate tokens), so
		// they must be handled before the single-value lookahead
		// below consumes the first list token.
		if name == "--llama-swappy-reasoning-effort-levels" ||
			name == "--llama-swappy-reasoning-effort-rejected" {
			vals, next := collectLevelValues(tokens, i+1, hasVal, val)
			levels := normalizeLevels(vals)
			if name == "--llama-swappy-reasoning-effort-levels" {
				info.DeclaredReasoningEffortLevels = levels
			} else {
				info.DeclaredReasoningEffortRejected = levels
			}
			i = next - 1 // the loop's i++ lands on next
			continue
		}
		if !hasVal && i+1 < len(tokens) {
			if v, ok := flagValue(tokens[i+1]); ok {
				val, hasVal = v, true
				i++
			}
		}
		switch name {
		case "-m", "--model":
			// The weights file: the first occurrence wins (unlike every
			// other flag). The value may be a variable reference (bash
			// -m "$MODEL_PATH", PowerShell '-m', $modelPath) or a
			// concatenation ("$D/UD-Q4_K_XL/$P-....gguf"); simple
			// parameter substitution resolves it, and the endpoint
			// reports only the file name (without a path).
			if !info.modelFileSeen {
				info.modelFileSeen = true
				if hasVal {
					resolved := substitute(val, vars, 0)
					// Any unresolved placeholder (a variable the
					// script never assigns) leaves the value untrusted:
					// the file name cannot be derived, so report none.
					if !strings.Contains(resolved, "$") {
						if f := modelFileBasename(resolved); f != "" {
							info.ModelFile = f
						}
					}
				}
			}
			continue
		case "-c", "--ctx-size":
			if hasVal {
				if n, err := strconv.Atoi(val); err == nil && n > 0 {
					info.ContextSize = n
				}
			}
		case "-np", "--parallel":
			if hasVal {
				if n, err := strconv.Atoi(val); err == nil && n > 0 {
					info.Slots = n
				}
			}
		case "--max-tokens":
			if hasVal {
				if n, err := strconv.Atoi(val); err == nil && n > 0 {
					info.MaxTokens = n
				}
			}
		case "--reasoning-effort":
			// llama-server's own default-effort flag; "default" (and
			// unknown values) leave the template default in place.
			if hasVal {
				if l := normalizeEffort(val); l != "" {
					info.DefaultReasoningEffort = l
				}
			}
		case "--chat-template-kwargs":
			if hasVal {
				if l := effortFromTemplateKwargs(val); l != "" {
					info.DefaultReasoningEffort = l
				}
			}
		case "--reasoning":
			switch {
			case hasVal:
				if b, ok := parseBool(val); ok {
					info.Reasoning = &b
				}
			default:
				// Bare flag: llama-server treats --reasoning
				// without a value as on.
				b := true
				info.Reasoning = &b
			}
		case "-mm", "--mmproj":
			// An mmproj file makes llama-server read images. The
			// value is usually a variable ($mmprojPath), so the
			// flag alone counts; --mmproj-offload is a different
			// flag and does not name an image reader by itself.
			b := true
			info.Vision = &b
		case "--vision":
			// Strata's image reader: bare (on), an explicit on/off
			// value, or a device name such as "--vision cpu".
			switch {
			case hasVal:
				if b, ok := parseBool(val); ok {
					info.Vision = &b
				} else {
					b := true
					info.Vision = &b
				}
			default:
				b := true
				info.Vision = &b
			}
		}
	}
}

// splitFlag separates a --flag=value token into name and value.
func splitFlag(tok string) (name, val string, hasVal bool) {
	if i := strings.IndexByte(tok, '='); i > 0 {
		return tok[:i], tok[i+1:], true
	}
	return tok, "", false
}

// flagValue reports whether tok is a value for the preceding flag
// rather than the next flag.
func flagValue(tok string) (string, bool) {
	if strings.HasPrefix(tok, "-") {
		return "", false
	}
	return tok, true
}

// parseBool understands the on/off spellings llama-server accepts.
func parseBool(s string) (bool, bool) {
	switch strings.ToLower(s) {
	case "on", "true", "yes", "1":
		return true, true
	case "off", "false", "no", "0":
		return false, true
	default:
		return false, false
	}
}
