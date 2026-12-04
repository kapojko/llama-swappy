// Package caps probes the reasoning-effort capabilities of a loaded
// model's chat template and caches the result across application
// restarts.
//
// Recent llama.cpp builds probe their jinja chat template at load time
// and report the outcome via GET /props as chat_template_caps:
// reasoning_effort_levels lists the effort values the template renders
// distinctly ("none" disables thinking), reasoning_effort_rejected the
// ones it raises on (requests with them are answered 400). The probe
// here reads that report from the freshly loaded model's port. The
// engine is not necessarily llama.cpp (e.g. Strata), so the endpoint
// may be absent or carry no caps; that is a normal outcome, not an
// error.
//
// Results are kept in memory and persisted to a JSON file in the OS
// cache dir, so clients (e.g. the pi agent provider extension) can see
// them in /llama-swappy/info before a model has been loaded again. A
// cache entry is bound to a hash of the model's cmd: when the command
// changes (different engine, different script), the entry no longer
// matches and is ignored until the next successful probe overwrites it.
package caps

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

// ProbeTimeout bounds a single /props probe. The endpoint answers
// instantly on a loaded llama-server; the timeout only protects
// against a hung or foreign engine.
const ProbeTimeout = 3 * time.Second

// Caps is the reasoning-effort capability set of one model's chat
// template, as reported by llama-server's /props endpoint
// (chat_template_caps + build_info).
type Caps struct {
	// Levels are the reasoning_effort values the template renders
	// distinctly, from lowest to highest ("none" disables thinking).
	// Alias levels (a value that renders like another) are not listed.
	Levels []string `json:"levels,omitempty"`
	// Rejected are the values the template raises on; the server
	// answers requests naming them with 400.
	Rejected []string `json:"rejected,omitempty"`
	// EngineVersion is the engine's build info ("b<build>-<hash>" for
	// llama-server); empty when the engine does not report it.
	EngineVersion string `json:"engineVersion,omitempty"`
}

// propsResponse is the subset of llama-server's GET /props payload
// that matters here.
type propsResponse struct {
	ChatTemplateCaps struct {
		ReasoningEffortLevels   []string `json:"reasoning_effort_levels"`
		ReasoningEffortRejected []string `json:"reasoning_effort_rejected"`
	} `json:"chat_template_caps"`
	BuildInfo string `json:"build_info"`
}

// Probe fetches <baseURL>/props and extracts the chat template's
// reasoning-effort caps. ok is false when the endpoint is unreachable,
// not JSON, or carries no effort data — an older llama.cpp build, a
// non-llama engine, or a model whose template ignores reasoning effort
// entirely. The context's deadline is honoured; ProbeTimeout caps it
// when none is set.
func Probe(ctx context.Context, baseURL string) (Caps, bool) {
	if _, ok := ctx.Deadline(); !ok {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, ProbeTimeout)
		defer cancel()
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, strings.TrimRight(baseURL, "/")+"/props", nil)
	if err != nil {
		return Caps{}, false
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return Caps{}, false
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return Caps{}, false
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return Caps{}, false
	}
	var props propsResponse
	if err := json.Unmarshal(body, &props); err != nil {
		return Caps{}, false
	}
	c := Caps{
		Levels:        props.ChatTemplateCaps.ReasoningEffortLevels,
		Rejected:      props.ChatTemplateCaps.ReasoningEffortRejected,
		EngineVersion: props.BuildInfo,
	}
	// A template that renders no level at all failed the probe for
	// another reason (upstream drops its rejections too), so empty
	// caps carry no information.
	if len(c.Levels) == 0 && len(c.Rejected) == 0 {
		return Caps{}, false
	}
	return c, true
}

// CmdHash identifies the command line a cache entry was probed for.
// Entries whose hash does not match the model's current cmd are
// ignored (the engine or script changed).
func CmdHash(cmd string) string {
	sum := sha256.Sum256([]byte(cmd))
	return hex.EncodeToString(sum[:])[:16]
}

// cacheEntry is one persisted model record.
type cacheEntry struct {
	CmdHash  string    `json:"cmdHash"`
	Caps     Caps      `json:"caps"`
	ProbedAt time.Time `json:"probedAt"`
}

// cacheFile is the on-disk format.
type cacheFile struct {
	Models map[string]cacheEntry `json:"models"`
}

// Store holds the per-model caps, backed by a JSON file so they
// survive application restarts. An empty file path disables
// persistence (memory only); every operation is safe for concurrent
// use.
type Store struct {
	mu      sync.Mutex
	log     *slog.Logger
	path    string
	entries map[string]cacheEntry
}

// New creates a Store and loads the cache file at path when it exists
// (a missing or corrupt file starts empty: the cache is an optimisation
// and never fatal). An empty path keeps the cache in memory only.
func New(log *slog.Logger, path string) *Store {
	if log == nil {
		log = slog.Default()
	}
	s := &Store{log: log, path: path, entries: map[string]cacheEntry{}}
	if path == "" {
		return s
	}
	data, err := os.ReadFile(path)
	if err != nil {
		if !os.IsNotExist(err) {
			log.Warn("caps cache: read failed, starting empty", "path", path, "err", err)
		}
		return s
	}
	var cf cacheFile
	if err := json.Unmarshal(data, &cf); err != nil {
		log.Warn("caps cache: corrupt file, starting empty", "path", path, "err", err)
		return s
	}
	if cf.Models != nil {
		s.entries = cf.Models
	}
	return s
}

// DefaultPath is the cache file location in the OS cache dir
// (<UserCacheDir>/llama-swappy/caps.json).
func DefaultPath() (string, error) {
	dir, err := os.UserCacheDir()
	if err != nil {
		return "", fmt.Errorf("no user cache dir: %w", err)
	}
	return filepath.Join(dir, "llama-swappy", "caps.json"), nil
}

// Get returns the caps recorded for key when the entry matches
// cmdHash. ok is false for an unknown key or a stale entry.
func (s *Store) Get(key, cmdHash string) (Caps, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	e, ok := s.entries[key]
	if !ok || e.CmdHash != cmdHash {
		return Caps{}, false
	}
	return e.Caps, true
}

// Set records the caps for key under cmdHash and persists the whole
// cache (atomically: temp file + rename). A persistence failure does
// not roll back the in-memory entry; it is logged and returned.
func (s *Store) Set(key, cmdHash string, c Caps) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.entries[key] = cacheEntry{CmdHash: cmdHash, Caps: c, ProbedAt: time.Now()}
	if s.path == "" {
		return nil
	}
	if err := s.persistLocked(); err != nil {
		s.log.Warn("caps cache: persist failed", "path", s.path, "err", err)
		return err
	}
	return nil
}

// persistLocked writes the cache file atomically. The caller must hold
// s.mu.
func (s *Store) persistLocked() error {
	if err := os.MkdirAll(filepath.Dir(s.path), 0o700); err != nil {
		return fmt.Errorf("create cache dir: %w", err)
	}
	data, err := json.MarshalIndent(cacheFile{Models: s.entries}, "", "  ")
	if err != nil {
		return fmt.Errorf("marshal cache: %w", err)
	}
	tmp := s.path + ".tmp"
	if err := os.WriteFile(tmp, data, 0o600); err != nil {
		return fmt.Errorf("write cache: %w", err)
	}
	if err := os.Rename(tmp, s.path); err != nil {
		return fmt.Errorf("rename cache: %w", err)
	}
	return nil
}