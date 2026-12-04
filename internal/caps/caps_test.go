package caps

import (
	"context"
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func discardLog() *slog.Logger {
	return slog.New(slog.NewTextHandler(io.Discard, nil))
}

// propsServer answers GET /props with the given JSON body.
func propsServer(t *testing.T, body string, status int) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/props" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_, _ = io.WriteString(w, body)
	}))
	t.Cleanup(srv.Close)
	return srv
}

const fullProps = `{
  "model_path": "m.gguf",
  "chat_template_caps": {
    "reasoning_effort_levels": ["none", "low", "high", "xhigh"],
    "reasoning_effort_rejected": ["minimal", "medium", "max"]
  },
  "build_info": "b12980-a4e5552db"
}`

func TestProbeParsesCaps(t *testing.T) {
	srv := propsServer(t, fullProps, http.StatusOK)
	c, ok := Probe(context.Background(), srv.URL)
	if !ok {
		t.Fatal("Probe: ok = false, want true")
	}
	if got, want := c.Levels, []string{"none", "low", "high", "xhigh"}; len(got) != len(want) || got[0] != want[0] || got[3] != want[3] {
		t.Errorf("Levels = %v, want %v", got, want)
	}
	if got, want := c.Rejected, []string{"minimal", "medium", "max"}; len(got) != len(want) || got[0] != want[0] {
		t.Errorf("Rejected = %v, want %v", got, want)
	}
	if c.EngineVersion != "b12980-a4e5552db" {
		t.Errorf("EngineVersion = %q, want the build info", c.EngineVersion)
	}
	// A trailing slash in the base URL must not break the probe.
	if _, ok := Probe(context.Background(), srv.URL+"/"); !ok {
		t.Error("Probe with trailing slash: ok = false, want true")
	}
}

func TestProbeNoCaps(t *testing.T) {
	cases := map[string]string{
		"no caps field":    `{"model_path": "m.gguf"}`,
		"empty caps":       `{"chat_template_caps": {}}`,
		"empty lists":      `{"chat_template_caps": {"reasoning_effort_levels": [], "reasoning_effort_rejected": []}}`,
		"not json":         `<html>strata</html>`,
		"json array":       `[1, 2, 3]`,
		"truncated object": `{"chat_template_caps": `,
		// Engines that report chat_template_caps in another shape than the
		// effort-level lists carry no usable caps: the PrismML fork
		// (b12268, Ternary-Bonsai-2.5-27B) answers with a flat map of
		// supports_* booleans (supports_reasoning_effort: true) and no
		// level enumeration — observed live on 2026-12-04.
		"boolean caps map": `{"chat_template_caps": {"supports_reasoning_effort": true, "supports_tools": true}, "build_info": "b12268-1afe22b9f"}`,
	}
	for name, body := range cases {
		t.Run(name, func(t *testing.T) {
			srv := propsServer(t, body, http.StatusOK)
			if _, ok := Probe(context.Background(), srv.URL); ok {
				t.Error("Probe: ok = true, want false")
			}
		})
	}
	t.Run("http error", func(t *testing.T) {
		srv := propsServer(t, fullProps, http.StatusNotFound)
		if _, ok := Probe(context.Background(), srv.URL); ok {
			t.Error("Probe: ok = true, want false on 404")
		}
	})
	t.Run("unreachable", func(t *testing.T) {
		srv := propsServer(t, fullProps, http.StatusOK)
		url := srv.URL // closed below; connection refused
		srv.Close()
		if _, ok := Probe(context.Background(), url); ok {
			t.Error("Probe: ok = true, want false when unreachable")
		}
	})
	t.Run("deadline", func(t *testing.T) {
		slow := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			time.Sleep(500 * time.Millisecond)
			_, _ = io.WriteString(w, fullProps)
		}))
		defer slow.Close()
		ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
		defer cancel()
		if _, ok := Probe(ctx, slow.URL); ok {
			t.Error("Probe: ok = true, want false when the deadline expires")
		}
	})
}

// Probe only reports when at least one of the two lists is non-empty;
// a caps object with only levels (no rejections) is valid.
func TestProbeLevelsOnly(t *testing.T) {
	srv := propsServer(t, `{"chat_template_caps": {"reasoning_effort_levels": ["low"]}}`, http.StatusOK)
	c, ok := Probe(context.Background(), srv.URL)
	if !ok {
		t.Fatal("Probe: ok = false, want true")
	}
	if len(c.Levels) != 1 || c.Levels[0] != "low" || len(c.Rejected) != 0 {
		t.Errorf("caps = %+v, want levels [low] only", c)
	}
}

func TestCmdHash(t *testing.T) {
	if CmdHash("cmd a") != CmdHash("cmd a") {
		t.Error("CmdHash is not deterministic")
	}
	if CmdHash("cmd a") == CmdHash("cmd b") {
		t.Error("CmdHash collides for different commands")
	}
	if len(CmdHash("x")) != 16 {
		t.Errorf("len(CmdHash) = %d, want 16", len(CmdHash("x")))
	}
}

func TestStorePersistence(t *testing.T) {
	path := filepath.Join(t.TempDir(), "caps.json")
	log := discardLog()

	store := New(log, path)
	if _, ok := store.Get("m1", CmdHash("cmd1")); ok {
		t.Error("Get on empty store: ok = true, want false")
	}
	c := Caps{Levels: []string{"low"}, Rejected: []string{"max"}, EngineVersion: "b1"}
	if err := store.Set("m1", CmdHash("cmd1"), c); err != nil {
		t.Fatalf("Set: %v", err)
	}
	if _, err := os.Stat(path); err != nil {
		t.Errorf("cache file not written: %v", err)
	}

	// A new store over the same file (application restart) serves it.
	reloaded := New(log, path)
	if got, ok := reloaded.Get("m1", CmdHash("cmd1")); !ok || len(got.Levels) != 1 || got.EngineVersion != "b1" {
		t.Errorf("reloaded Get = %+v, ok = %v, want the persisted caps", got, ok)
	}
	// A changed cmd invalidates the entry.
	if _, ok := reloaded.Get("m1", CmdHash("cmd2")); ok {
		t.Error("Get with changed cmd: ok = true, want false")
	}
	// The on-disk shape is a plain readable JSON object.
	var cf cacheFile
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read cache file: %v", err)
	}
	if err := json.Unmarshal(data, &cf); err != nil {
		t.Fatalf("parse cache file: %v", err)
	}
	if e, ok := cf.Models["m1"]; !ok || e.CmdHash != CmdHash("cmd1") {
		t.Errorf("cache file entry = %+v, want m1 under its cmd hash", cf.Models)
	}
}

func TestStoreCorruptFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "caps.json")
	if err := os.WriteFile(path, []byte("{not json"), 0o600); err != nil {
		t.Fatal(err)
	}
	store := New(discardLog(), path)
	if _, ok := store.Get("m1", "h"); ok {
		t.Error("Get on corrupt-cache store: ok = true, want false")
	}
	// Writing still works after a corrupt start.
	if err := store.Set("m1", "h", Caps{Levels: []string{"high"}}); err != nil {
		t.Fatalf("Set after corrupt start: %v", err)
	}
	if _, ok := New(discardLog(), path).Get("m1", "h"); !ok {
		t.Error("entry written over a corrupt cache did not persist")
	}
}

func TestStoreMemoryOnly(t *testing.T) {
	store := New(discardLog(), "")
	if err := store.Set("m1", "h", Caps{Levels: []string{"high"}}); err != nil {
		t.Fatalf("Set: %v", err)
	}
	if _, ok := store.Get("m1", "h"); !ok {
		t.Error("Get: ok = false, want true")
	}
	// A fresh store has nothing: persistence is off.
	if _, ok := New(discardLog(), "").Get("m1", "h"); ok {
		t.Error("memory-only store leaked state to a new store")
	}
}

func TestDefaultPath(t *testing.T) {
	p, err := DefaultPath()
	if err != nil {
		t.Skipf("no user cache dir on this host: %v", err)
	}
	if filepath.Base(p) != "caps.json" || filepath.Base(filepath.Dir(p)) != "llama-swappy" {
		t.Errorf("DefaultPath = %q, want <cache>/llama-swappy/caps.json", p)
	}
}