package proxy

import (
	"bytes"
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"net/url"
	"path/filepath"
	"strconv"
	"sync"
	"testing"
	"time"

	"llama-swappy/internal/caps"
	"llama-swappy/internal/config"
	"llama-swappy/internal/inspect"
	"llama-swappy/internal/model"
	"llama-swappy/internal/poweroff"
	"llama-swappy/internal/version"
)

// fakeHandle mimics a running process: it only "exits" when Kill is
// called, and Wait returns the cached exit error idempotently.
type fakeHandle struct {
	mu       sync.Mutex
	killed   bool
	done     chan error
	finished chan struct{}
	closeOne sync.Once
	res      error
	reaped   bool
}

// Kill signals a clean exit first (without the lock, since Wait may be
// blocked on the channel while holding it), then records the kill.
func (h *fakeHandle) Kill() error {
	select {
	case h.done <- nil:
	default:
	}
	h.closeOne.Do(func() { close(h.finished) })
	h.mu.Lock()
	h.killed = true
	h.mu.Unlock()
	return nil
}

// Done reports the exit, mirroring procHandle.Done.
func (h *fakeHandle) Done() <-chan struct{} { return h.finished }

func (h *fakeHandle) Wait() error {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.reaped {
		return h.res
	}
	h.res = <-h.done
	h.reaped = true
	return h.res
}

type fakeStarter struct {
	mu      sync.Mutex
	handles []*fakeHandle
}

func (s *fakeStarter) Start(_ string, _ io.Writer) (model.Handle, error) {
	h := &fakeHandle{done: make(chan error, 1), finished: make(chan struct{})}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.handles = append(s.handles, h)
	return h, nil
}

// count returns the number of started handles under the lock.
func (s *fakeStarter) count() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.handles)
}

// backend mimics a llama-server: /health returns 200, other paths echo
// the request body.
func backend(t *testing.T) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			w.WriteHeader(http.StatusOK)
			return
		}
		body, _ := io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(body)
	}))
}

func newTestServer(t *testing.T, backend *httptest.Server, ttl time.Duration, infos map[string]inspect.Info) (*Server, *model.Manager, *fakeStarter) {
	return newTestServerFull(t, backend, ttl, infos, nil)
}

// newTestServerFull is newTestServer with an explicit poweroff counter
// (nil = feature disabled).
func newTestServerFull(t *testing.T, backend *httptest.Server, ttl time.Duration, infos map[string]inspect.Info, po *poweroff.Poweroff) (*Server, *model.Manager, *fakeStarter) {
	return newTestServerMutated(t, backend, ttl, infos, po, nil)
}

// newTestServerMutated is newTestServerFull with an optional mutation of
// the standard test config (m1 and m2, both enabled) applied before
// the manager and server are wired; nil means the standard config.
func newTestServerMutated(t *testing.T, backend *httptest.Server, ttl time.Duration, infos map[string]inspect.Info, po *poweroff.Poweroff, mutate func(*config.Config)) (*Server, *model.Manager, *fakeStarter) {
	t.Helper()
	return newTestServerCaps(t, backend, ttl, infos, po, mutate, nil)
}

// newTestServerCaps is newTestServerMutated with an explicit caps
// store (nil = no caps reported by /llama-swappy/info).
func newTestServerCaps(t *testing.T, backend *httptest.Server, ttl time.Duration, infos map[string]inspect.Info, po *poweroff.Poweroff, mutate func(*config.Config), capsStore *caps.Store) (*Server, *model.Manager, *fakeStarter) {
	t.Helper()
	u, err := url.Parse(backend.URL)
	if err != nil {
		t.Fatalf("parse backend url: %v", err)
	}
	port, err := strconv.Atoi(u.Port())
	if err != nil {
		t.Fatalf("parse port: %v", err)
	}
	cfg := &config.Config{
		GlobalTTL: 900,
		StartPort: port,
		Models: map[string]config.Model{
			"m1": {Name: "Model One", Cmd: "cmd1", Proxy: "http://127.0.0.1:${PORT}"},
			"m2": {Name: "Model Two", Cmd: "cmd2", Proxy: "http://127.0.0.1:${PORT}"},
		},
	}
	if mutate != nil {
		mutate(cfg)
	}
	fs := &fakeStarter{}
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	mgr := model.New(cfg, model.Options{
		Logger:       log,
		Out:          io.Discard,
		Starter:      fs,
		TTL:          ttl,
		ReadyTimeout: 5 * time.Second,
		PollInterval: 20 * time.Millisecond,
	})
	t.Cleanup(mgr.Close)
	return New(cfg, mgr, log, infos, nil, po, capsStore), mgr, fs
}

func getJSON(t *testing.T, url string) (int, map[string]any) {
	t.Helper()
	resp, err := http.Get(url)
	if err != nil {
		t.Fatalf("GET %s: %v", url, err)
	}
	defer resp.Body.Close()
	var body map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&body); err != nil {
		t.Fatalf("GET %s: decode: %v", url, err)
	}
	return resp.StatusCode, body
}

func post(t *testing.T, srv *httptest.Server, payload string) *http.Response {
	t.Helper()
	resp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", bytes.NewReader([]byte(payload)))
	if err != nil {
		t.Fatalf("POST: %v", err)
	}
	return resp
}

func TestProxyRoundsTrip(t *testing.T) {
	be := backend(t)
	defer be.Close()
	srv, mgr, fs := newTestServer(t, be, time.Minute, nil)
	ts := httptest.NewServer(srv)
	defer ts.Close()

	req := `{"model":"m1","messages":[{"role":"user","content":"hi"}]}`
	resp := post(t, ts, req)
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		t.Fatalf("status = %d, body: %s", resp.StatusCode, body)
	}
	body, _ := io.ReadAll(resp.Body)
	if string(body) != req {
		t.Errorf("proxied body = %q, want the request body echoed", body)
	}
	if mgr.Current() != "m1" {
		t.Errorf("Current = %q, want m1", mgr.Current())
	}
	if fs.count() != 1 {
		t.Errorf("handles = %d, want 1", fs.count())
	}
}

func TestProxyUnknownModel(t *testing.T) {
	be := backend(t)
	defer be.Close()
	srv, _, _ := newTestServer(t, be, time.Minute, nil)
	ts := httptest.NewServer(srv)
	defer ts.Close()

	resp := post(t, ts, `{"model":"nope"}`)
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusNotFound {
		body, _ := io.ReadAll(resp.Body)
		t.Fatalf("status = %d, body: %s", resp.StatusCode, body)
	}
	var e apiError
	if err := json.NewDecoder(resp.Body).Decode(&e); err != nil {
		t.Fatalf("decode error body: %v", err)
	}
	if e.Error.Message == "" {
		t.Error("expected error message in body")
	}
}

func TestProxyMissingModel(t *testing.T) {
	be := backend(t)
	defer be.Close()
	srv, _, _ := newTestServer(t, be, time.Minute, nil)
	ts := httptest.NewServer(srv)
	defer ts.Close()

	for _, payload := range []string{`{}`, `not json`} {
		resp := post(t, ts, payload)
		body, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != http.StatusBadRequest {
			t.Errorf("payload %q: status = %d, want 400 (body: %s)", payload, resp.StatusCode, body)
		}
	}
}

func TestProxySwap(t *testing.T) {
	be := backend(t)
	defer be.Close()
	srv, mgr, fs := newTestServer(t, be, time.Minute, nil)
	ts := httptest.NewServer(srv)
	defer ts.Close()

	resp1 := post(t, ts, `{"model":"m1"}`)
	if resp1.StatusCode != http.StatusOK {
		t.Fatalf("m1: status = %d", resp1.StatusCode)
	}
	resp1.Body.Close()
	resp := post(t, ts, `{"model":"m2"}`)
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("m2: status = %d", resp.StatusCode)
	}
	if mgr.Current() != "m2" {
		t.Errorf("Current = %q, want m2", mgr.Current())
	}
	if fs.count() != 2 {
		t.Errorf("handles = %d, want 2 (one per model)", fs.count())
	}
}

// TestProxyServedRefreshesIdleTTL verifies that a successful proxied
// request refreshes the model's idle timer: more than TTL may have
// passed since the model started, but since the response completed less
// than TTL ago the model must stay loaded, and it is unloaded TTL after
// the response.
func TestProxyServedRefreshesIdleTTL(t *testing.T) {
	// Backend whose response takes a while, so the request start and
	// completion are far enough apart for the refresh to matter.
	be := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			w.WriteHeader(http.StatusOK)
			return
		}
		time.Sleep(100 * time.Millisecond)
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	defer be.Close()
	srv, mgr, _ := newTestServer(t, be, 150*time.Millisecond, nil)
	ts := httptest.NewServer(srv)
	defer ts.Close()

	resp := post(t, ts, `{"model":"m1"}`)
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		t.Fatalf("status = %d, body: %s", resp.StatusCode, body)
	}
	resp.Body.Close()

	// More than TTL has passed since the model started (~170ms), but
	// less than TTL since the response completed (~70ms): the model
	// must still be loaded.
	time.Sleep(70 * time.Millisecond)
	if mgr.Current() != "m1" {
		t.Fatal("model unloaded although its last response completed within the TTL")
	}

	// Then it must be unloaded TTL after the response.
	deadline := time.Now().Add(3 * time.Second)
	for mgr.Current() != "" && time.Now().Before(deadline) {
		time.Sleep(20 * time.Millisecond)
	}
	if mgr.Current() != "" {
		t.Fatal("model still loaded long after the refreshed idle TTL")
	}
}

// TestLlamaPrefixTokenize verifies that /llama/tokenize is forwarded to
// the target model's llama-server as /tokenize, with the body (including
// the model field) passed through unchanged.
func TestLlamaPrefixTokenize(t *testing.T) {
	var upstreamPath string
	be := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			w.WriteHeader(http.StatusOK)
			return
		}
		upstreamPath = r.URL.Path
		body, _ := io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(body)
	}))
	defer be.Close()
	srv, mgr, _ := newTestServer(t, be, time.Minute, nil)
	ts := httptest.NewServer(srv)
	defer ts.Close()

	req := `{"model":"m1","content":"Hello, world!"}`
	resp, err := http.Post(ts.URL+LlamaPathPrefix+"/tokenize", "application/json", bytes.NewReader([]byte(req)))
	if err != nil {
		t.Fatalf("POST tokenize: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		t.Fatalf("status = %d, body: %s", resp.StatusCode, body)
	}
	body, _ := io.ReadAll(resp.Body)
	if string(body) != req {
		t.Errorf("proxied body = %q, want the request body echoed", body)
	}
	if upstreamPath != "/tokenize" {
		t.Errorf("upstream path = %q, want /tokenize", upstreamPath)
	}
	if mgr.Current() != "m1" {
		t.Errorf("Current = %q, want m1", mgr.Current())
	}
}

// TestLlamaPrefixWhitelist verifies that paths under /llama/ which are
// not on the whitelist are rejected with 404 before any model is started.
func TestLlamaPrefixWhitelist(t *testing.T) {
	be := backend(t)
	defer be.Close()
	srv, _, fs := newTestServer(t, be, time.Minute, nil)
	ts := httptest.NewServer(srv)
	defer ts.Close()

	for _, path := range []string{
		LlamaPathPrefix + "/completion",     // native llama-server route, not whitelisted
		LlamaPathPrefix + "/props",          // native llama-server route, not whitelisted
		LlamaPathPrefix + "/health",         // readiness is handled by the manager itself
		LlamaPathPrefix,                     // bare prefix
		LlamaPathPrefix + "/tokenize/extra", // near-miss
	} {
		resp, err := http.Post(ts.URL+path, "application/json", bytes.NewReader([]byte(`{"model":"m1"}`)))
		if err != nil {
			t.Fatalf("POST %s: %v", path, err)
		}
		body, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != http.StatusNotFound {
			t.Errorf("POST %s: status = %d, want 404 (body: %s)", path, resp.StatusCode, body)
		}
	}
	if fs.count() != 0 {
		t.Errorf("handles = %d, want 0 (no model may start for rejected paths)", fs.count())
	}
}

// TestLlamaPrefixRequiresModel verifies that the whitelisted native
// endpoints still need the model field for routing.
func TestLlamaPrefixRequiresModel(t *testing.T) {
	be := backend(t)
	defer be.Close()
	srv, _, _ := newTestServer(t, be, time.Minute, nil)
	ts := httptest.NewServer(srv)
	defer ts.Close()

	resp, err := http.Post(ts.URL+LlamaPathPrefix+"/tokenize", "application/json", bytes.NewReader([]byte(`{"content":"hi"}`)))
	if err != nil {
		t.Fatalf("POST tokenize: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		body, _ := io.ReadAll(resp.Body)
		t.Errorf("status = %d, want 400 (body: %s)", resp.StatusCode, body)
	}
}

func TestInfoEndpointNoModelLoaded(t *testing.T) {
	be := backend(t)
	defer be.Close()
	infos := map[string]inspect.Info{
		// ContextSize is already per-request (total / slots) and Slots
		// is as parsed from the run script by internal/inspect.
		"m1": {ContextSize: 36864, Slots: 4, Reasoning: boolPtr(true), Vision: boolPtr(true), ModelFile: "model-Q8_0.gguf"},
		// m2 has no entry: its script failed to parse at startup.
	}
	srv, _, _ := newTestServer(t, be, time.Minute, infos)
	ts := httptest.NewServer(srv)
	defer ts.Close()

	code, body := getJSON(t, ts.URL+InfoPath)
	if code != http.StatusOK {
		t.Fatalf("status = %d", code)
	}
	if body["version"] != version.Version {
		t.Errorf("version = %v, want %q", body["version"], version.Version)
	}
	if body["current"] != nil {
		t.Errorf("current = %v, want null", body["current"])
	}
	// The poweroff section is always present; disabled by default.
	if pof, _ := body["poweroff"].(map[string]any); pof == nil || pof["enabled"] != false || pof["status"] != "disabled" {
		t.Errorf("poweroff = %v, want {enabled:false status:disabled}", body["poweroff"])
	}
	models, ok := body["models"].([]any)
	if !ok || len(models) != 2 {
		t.Fatalf("models = %v, want 2 entries", body["models"])
	}
	// Sorted by key: m1 first.
	m1 := models[0].(map[string]any)
	if m1["key"] != "m1" || m1["name"] != "Model One" {
		t.Errorf("m1 = %v", m1)
	}
	if m1["enabled"] != true {
		t.Errorf("m1.enabled = %v, want true (key omitted)", m1["enabled"])
	}
	if m1["contextSize"] != float64(36864) {
		t.Errorf("m1.contextSize = %v, want 36864", m1["contextSize"])
	}
	if m1["slots"] != float64(4) {
		t.Errorf("m1.slots = %v, want 4", m1["slots"])
	}
	if m1["maxTokens"] != float64(36864) { // per-request context
		t.Errorf("m1.maxTokens = %v, want 36864", m1["maxTokens"])
	}
	if m1["reasoning"] != true {
		t.Errorf("m1.reasoning = %v, want true", m1["reasoning"])
	}
	if m1["modelFile"] != "model-Q8_0.gguf" {
		t.Errorf("m1.modelFile = %v, want model-Q8_0.gguf", m1["modelFile"])
	}
	if got, ok := m1["input"].([]any); !ok || len(got) != 2 || got[0] != "text" || got[1] != "image" {
		t.Errorf("m1.input = %v, want [text image] (image reader declared)", m1["input"])
	}
	m2 := models[1].(map[string]any)
	for _, field := range []string{"contextSize", "slots", "maxTokens", "reasoning"} {
		if _, present := m2[field]; present {
			t.Errorf("m2.%s = %v, want omitted (parse failed)", field, m2[field])
		}
	}
	// A model without a declared image reader accepts text only; the
	// field is always present.
	if got, ok := m2["input"].([]any); !ok || len(got) != 1 || got[0] != "text" {
		t.Errorf("m2.input = %v, want [text]", m2["input"])
	}
	// m2 has no weights file: modelFile is omitted.
	if _, present := m2["modelFile"]; present {
		t.Errorf("m2.modelFile = %v, want omitted (parse failed)", m2["modelFile"])
	}
}

func TestInfoEndpointCurrentModel(t *testing.T) {
	be := backend(t)
	defer be.Close()
	srv, mgr, _ := newTestServer(t, be, time.Minute, nil)
	ts := httptest.NewServer(srv)
	defer ts.Close()

	if _, err := mgr.EnsureModel("m2"); err != nil {
		t.Fatalf("EnsureModel: %v", err)
	}
	code, body := getJSON(t, ts.URL+InfoPath)
	if code != http.StatusOK {
		t.Fatalf("status = %d", code)
	}
	cur, ok := body["current"].(map[string]any)
	if !ok {
		t.Fatalf("current = %v, want object", body["current"])
	}
	if cur["key"] != "m2" || cur["name"] != "Model Two" {
		t.Errorf("current = %v", cur)
	}
	secs, _ := cur["secondsToUnload"].(float64)
	if secs < 0 || secs > 60 {
		t.Errorf("secondsToUnload = %v, want in [0, 60]", secs)
	}

	// After unload the current model is null again.
	mgr.StopAll()
	_, body = getJSON(t, ts.URL+InfoPath)
	if body["current"] != nil {
		t.Errorf("current = %v, want null after StopAll", body["current"])
	}
}

func TestInfoEndpointPoweroff(t *testing.T) {
	be := backend(t)
	defer be.Close()
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	po, err := poweroff.New(&config.PoweroffConfig{Enabled: true, IdleSeconds: 3600, Command: "true"}, log)
	if err != nil {
		t.Fatalf("poweroff.New: %v", err)
	}
	defer po.Close()
	srv, mgr, _ := newTestServerFull(t, be, time.Minute, nil, po)
	ts := httptest.NewServer(srv)
	defer ts.Close()

	// Before any load: enabled and waiting.
	_, body := getJSON(t, ts.URL+InfoPath)
	pof, _ := body["poweroff"].(map[string]any)
	if pof == nil || pof["enabled"] != true || pof["status"] != poweroff.StateWaiting {
		t.Fatalf("poweroff = %v, want enabled/%s", pof, poweroff.StateWaiting)
	}
	if pof["idleSeconds"] != float64(3600) {
		t.Errorf("idleSeconds = %v, want 3600", pof["idleSeconds"])
	}

	// Load + unload: counting with a deadline.
	if _, err := mgr.EnsureModel("m1"); err != nil {
		t.Fatalf("EnsureModel: %v", err)
	}
	po.OnLoaded()
	mgr.StopAll()
	po.OnUnloaded()
	_, body = getJSON(t, ts.URL+InfoPath)
	pof, _ = body["poweroff"].(map[string]any)
	if pof == nil || pof["status"] != poweroff.StateCounting {
		t.Fatalf("poweroff = %v, want %s", pof, poweroff.StateCounting)
	}
	if secs, _ := pof["secondsLeft"].(float64); secs <= 0 || secs > 3600 {
		t.Errorf("secondsLeft = %v, want in (0, 3600]", pof["secondsLeft"])
	}
}

// TestResetEndpoint verifies POST /llama-swappy/reset: with the
// feature disabled it answers {"enabled":false} (like /monitor), with
// it enabled it returns the counter to the just-started state (waiting,
// unarmed) and reports the state before and after.
func TestResetEndpoint(t *testing.T) {
	be := backend(t)
	defer be.Close()

	// Disabled: 200 with {"enabled":false}.
	srvOff, _, _ := newTestServer(t, be, time.Minute, nil)
	tsOff := httptest.NewServer(srvOff)
	defer tsOff.Close()
	code, body := postJSON(t, tsOff.URL+ResetPath)
	if code != http.StatusOK {
		t.Fatalf("status = %d, want 200", code)
	}
	if body["enabled"] != false || body["previous"] != nil || body["status"] != nil {
		t.Errorf("body = %v, want {enabled:false} only", body)
	}

	// Enabled: load + unload -> counting; reset -> waiting and
	// disarmed (a later unload alone must not count again).
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	po, err := poweroff.New(&config.PoweroffConfig{Enabled: true, IdleSeconds: 3600, Command: "true"}, log)
	if err != nil {
		t.Fatalf("poweroff.New: %v", err)
	}
	defer po.Close()
	srv, mgr, _ := newTestServerFull(t, be, time.Minute, nil, po)
	ts := httptest.NewServer(srv)
	defer ts.Close()

	if _, err := mgr.EnsureModel("m1"); err != nil {
		t.Fatalf("EnsureModel: %v", err)
	}
	po.OnLoaded()
	mgr.StopAll()
	po.OnUnloaded()

	code, body = postJSON(t, ts.URL+ResetPath)
	if code != http.StatusOK {
		t.Fatalf("status = %d, want 200", code)
	}
	if body["enabled"] != true || body["previous"] != poweroff.StateCounting || body["status"] != poweroff.StateWaiting {
		t.Fatalf("body = %v, want {enabled:true previous:counting status:waiting}", body)
	}

	// /info agrees: waiting again.
	_, body = getJSON(t, ts.URL+InfoPath)
	pof, _ := body["poweroff"].(map[string]any)
	if pof == nil || pof["status"] != poweroff.StateWaiting {
		t.Fatalf("poweroff = %v, want %s after reset", pof, poweroff.StateWaiting)
	}

	// Disarmed: an unload without a load does not restart counting.
	po.OnUnloaded()
	if st := po.Status(); st.State != poweroff.StateWaiting {
		t.Errorf("state after post-reset unload = %q, want %q", st.State, poweroff.StateWaiting)
	}

	// Non-POST requests are rejected.
	if code, _ := getJSON(t, ts.URL+ResetPath); code != http.StatusMethodNotAllowed {
		t.Errorf("GET reset: status = %d, want 405", code)
	}
}

// postJSON POSTs an empty JSON body and decodes the JSON response.
func postJSON(t *testing.T, url string) (int, map[string]any) {
	t.Helper()
	resp, err := http.Post(url, "application/json", bytes.NewReader([]byte("{}")))
	if err != nil {
		t.Fatalf("POST %s: %v", url, err)
	}
	defer resp.Body.Close()
	var body map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&body); err != nil {
		t.Fatalf("POST %s: decode: %v", url, err)
	}
	return resp.StatusCode, body
}

func TestUnloadEndpoint(t *testing.T) {
	be := backend(t)
	defer be.Close()
	srv, mgr, fs := newTestServer(t, be, time.Minute, nil)
	ts := httptest.NewServer(srv)
	defer ts.Close()

	// POST with no model loaded: 200 with unloaded=null.
	resp, err := http.Post(ts.URL+UnloadPath, "application/json", bytes.NewReader([]byte("{}")))
	if err != nil {
		t.Fatalf("POST unload: %v", err)
	}
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		t.Fatalf("status = %d, body: %s", resp.StatusCode, body)
	}
	var body map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&body); err != nil {
		t.Fatalf("decode: %v", err)
	}
	resp.Body.Close()
	if body["unloaded"] != nil {
		t.Errorf("unloaded = %v, want null", body["unloaded"])
	}

	// Load a model, then POST again: the model is unloaded.
	if _, err := mgr.EnsureModel("m1"); err != nil {
		t.Fatalf("EnsureModel: %v", err)
	}
	resp, err = http.Post(ts.URL+UnloadPath, "application/json", bytes.NewReader([]byte("{}")))
	if err != nil {
		t.Fatalf("POST unload: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d", resp.StatusCode)
	}
	body = nil
	if err := json.NewDecoder(resp.Body).Decode(&body); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if body["unloaded"] != "m1" {
		t.Errorf("unloaded = %v, want m1", body["unloaded"])
	}
	if mgr.Current() != "" {
		t.Errorf("Current = %q, want empty after unload", mgr.Current())
	}
	if fs.count() != 1 {
		t.Errorf("handles = %d, want 1 (no auto-restart after unload)", fs.count())
	}

	// Non-POST requests are rejected.
	code, _ := getJSON(t, ts.URL+UnloadPath)
	if code != http.StatusMethodNotAllowed {
		t.Errorf("GET unload: status = %d, want 405", code)
	}
}

func TestModelsEndpoint(t *testing.T) {
	be := backend(t)
	defer be.Close()
	srv, _, _ := newTestServer(t, be, time.Minute, nil)
	ts := httptest.NewServer(srv)
	defer ts.Close()

	code, body := getJSON(t, ts.URL+ModelsPath)
	if code != http.StatusOK {
		t.Fatalf("status = %d", code)
	}
	if body["object"] != "list" {
		t.Errorf("object = %v, want list", body["object"])
	}
	data, ok := body["data"].([]any)
	if !ok || len(data) != 2 {
		t.Fatalf("data = %v, want 2 entries", body["data"])
	}
	ids := []string{data[0].(map[string]any)["id"].(string), data[1].(map[string]any)["id"].(string)}
	if ids[0] != "m1" || ids[1] != "m2" {
		t.Errorf("ids = %v, want [m1 m2]", ids)
	}

	// Non-GET requests are rejected.
	for _, path := range []string{InfoPath, ModelsPath} {
		resp, err := http.Post(ts.URL+path, "application/json", bytes.NewReader([]byte(`{}`)))
		if err != nil {
			t.Fatalf("POST %s: %v", path, err)
		}
		resp.Body.Close()
		if resp.StatusCode != http.StatusMethodNotAllowed {
			t.Errorf("POST %s: status = %d, want 405", path, resp.StatusCode)
		}
	}
}

func boolPtr(b bool) *bool { return &b }

// TestInfoEndpointReasoningEffort verifies that /llama-swappy/info
// reports the script-derived default reasoning effort and the probed
// chat template caps (when the caps store holds an entry matching the
// model's cmd), and omits the fields otherwise.
func TestInfoEndpointReasoningEffort(t *testing.T) {
	be := backend(t)
	defer be.Close()
	capsPath := filepath.Join(t.TempDir(), "caps.json")
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	store := caps.New(log, capsPath)
	// m1: caps matching its cmd ("cmd1"); m2: a stale entry whose cmd
	// hash does not match (its cmd changed since the probe).
	if err := store.Set("m1", caps.CmdHash("cmd1"), caps.Caps{
		Levels:        []string{"none", "low", "high", "xhigh"},
		Rejected:      []string{"minimal", "medium", "max"},
		EngineVersion: "b12980-a4e5552db",
	}); err != nil {
		t.Fatalf("caps.Set: %v", err)
	}
	if err := store.Set("m2", "stale-hash", caps.Caps{Levels: []string{"high"}}); err != nil {
		t.Fatalf("caps.Set: %v", err)
	}
	infos := map[string]inspect.Info{
		"m1": {Reasoning: boolPtr(true), DefaultReasoningEffort: "high"},
	}
	srv, _, _ := newTestServerCaps(t, be, time.Minute, infos, nil, nil, store)
	ts := httptest.NewServer(srv)
	defer ts.Close()

	_, body := getJSON(t, ts.URL+InfoPath)
	models, ok := body["models"].([]any)
	if !ok || len(models) != 2 {
		t.Fatalf("models = %v, want 2 entries", body["models"])
	}
	m1, m2 := models[0].(map[string]any), models[1].(map[string]any)
	if m1["defaultReasoningEffort"] != "high" {
		t.Errorf("m1.defaultReasoningEffort = %v, want high (script-derived)", m1["defaultReasoningEffort"])
	}
	if got, ok := m1["reasoningEffortLevels"].([]any); !ok || len(got) != 4 || got[3] != "xhigh" {
		t.Errorf("m1.reasoningEffortLevels = %v, want the probed levels", m1["reasoningEffortLevels"])
	}
	if got, ok := m1["reasoningEffortRejected"].([]any); !ok || len(got) != 3 || got[0] != "minimal" {
		t.Errorf("m1.reasoningEffortRejected = %v, want the probed rejections", m1["reasoningEffortRejected"])
	}
	// m2: no script default, stale caps entry -> all three fields omitted.
	for _, field := range []string{"defaultReasoningEffort", "reasoningEffortLevels", "reasoningEffortRejected"} {
		if _, present := m2[field]; present {
			t.Errorf("m2.%s = %v, want omitted (no default, stale caps)", field, m2[field])
		}
	}

	// The cache persists: a fresh store over the same file serves the
	// entry again (this is what survives an application restart).
	store2 := caps.New(log, capsPath)
	if c, ok := store2.Get("m1", caps.CmdHash("cmd1")); !ok || len(c.Levels) != 4 || c.Rejected[0] != "minimal" {
		t.Errorf("reloaded store: caps = %+v, ok = %v, want the persisted entry", c, ok)
	}
	if _, ok := store2.Get("m1", caps.CmdHash("changed-cmd")); ok {
		t.Error("reloaded store: entry served for a changed cmd, want invalid")
	}
}

// TestInfoEndpointDeclaredEffortLevels verifies that the level lists
// a run script declares via the --llama-swappy-reasoning-effort-*
// pseudo-flags are reported by /llama-swappy/info and take precedence
// over the probed caps, and are reported on their own when no caps
// were ever probed (e.g. a Strata engine without /props).
func TestInfoEndpointDeclaredEffortLevels(t *testing.T) {
	be := backend(t)
	defer be.Close()
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	store := caps.New(log, filepath.Join(t.TempDir(), "caps.json"))
	// m1 has a matching probed entry AND script-declared lists: the
	// declared lists must win. m2 has only declared lists (no store).
	if err := store.Set("m1", caps.CmdHash("cmd1"), caps.Caps{
		Levels:   []string{"none", "low", "high"},
		Rejected: []string{"max"},
	}); err != nil {
		t.Fatalf("caps.Set: %v", err)
	}
	infos := map[string]inspect.Info{
		"m1": {Reasoning: boolPtr(true), DefaultReasoningEffort: "high",
			DeclaredReasoningEffortLevels:   []string{"low", "high", "xhigh"},
			DeclaredReasoningEffortRejected: []string{"minimal", "medium", "max"}},
		"m2": {DeclaredReasoningEffortLevels: []string{"none", "low"}},
	}
	srv, _, _ := newTestServerCaps(t, be, time.Minute, infos, nil, nil, store)
	ts := httptest.NewServer(srv)
	defer ts.Close()

	_, body := getJSON(t, ts.URL+InfoPath)
	models, ok := body["models"].([]any)
	if !ok || len(models) != 2 {
		t.Fatalf("models = %v, want 2 entries", body["models"])
	}
	m1, m2 := models[0].(map[string]any), models[1].(map[string]any)
	got, _ := m1["reasoningEffortLevels"].([]any)
	if len(got) != 3 || got[0] != "low" || got[2] != "xhigh" {
		t.Errorf("m1.reasoningEffortLevels = %v, want the script-declared list (precedence over the probe)",
			m1["reasoningEffortLevels"])
	}
	got, _ = m1["reasoningEffortRejected"].([]any)
	if len(got) != 3 || got[0] != "minimal" || got[2] != "max" {
		t.Errorf("m1.reasoningEffortRejected = %v, want the script-declared rejections",
			m1["reasoningEffortRejected"])
	}
	got, _ = m2["reasoningEffortLevels"].([]any)
	if len(got) != 2 || got[0] != "none" || got[1] != "low" {
		t.Errorf("m2.reasoningEffortLevels = %v, want the script-declared list without a probe",
			m2["reasoningEffortLevels"])
	}
	if _, present := m2["reasoningEffortRejected"]; present {
		t.Errorf("m2.reasoningEffortRejected = %v, want omitted (not declared)",
			m2["reasoningEffortRejected"])
	}
}

// disableModel flips one model of the test config to enabled: false.
func disableModel(c *config.Config, key string) {
	m := c.Models[key]
	m.Enabled = boolPtr(false)
	c.Models[key] = m
}

// TestProxyDisabledModel verifies that a request for a model configured
// with enabled: false is rejected with 403 before anything starts, and
// that enabled models are unaffected.
func TestProxyDisabledModel(t *testing.T) {
	be := backend(t)
	defer be.Close()
	srv, _, fs := newTestServerMutated(t, be, time.Minute, nil, nil, func(c *config.Config) {
		disableModel(c, "m2")
	})
	ts := httptest.NewServer(srv)
	defer ts.Close()

	resp := post(t, ts, `{"model":"m2"}`)
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusForbidden {
		body, _ := io.ReadAll(resp.Body)
		t.Fatalf("status = %d, body: %s", resp.StatusCode, body)
	}
	if fs.count() != 0 {
		t.Errorf("handles = %d, want 0 (a disabled model must never start)", fs.count())
	}

	resp2 := post(t, ts, `{"model":"m1"}`)
	if resp2.StatusCode != http.StatusOK {
		t.Fatalf("m1: status = %d, want 200", resp2.StatusCode)
	}
	resp2.Body.Close()
}

// TestModelsEndpointHidesDisabled verifies that GET /v1/models does not
// list a model configured with enabled: false.
func TestModelsEndpointHidesDisabled(t *testing.T) {
	be := backend(t)
	defer be.Close()
	srv, _, _ := newTestServerMutated(t, be, time.Minute, nil, nil, func(c *config.Config) {
		disableModel(c, "m2")
	})
	ts := httptest.NewServer(srv)
	defer ts.Close()

	code, body := getJSON(t, ts.URL+ModelsPath)
	if code != http.StatusOK {
		t.Fatalf("status = %d", code)
	}
	data, ok := body["data"].([]any)
	if !ok || len(data) != 1 {
		t.Fatalf("data = %v, want 1 entry (m2 disabled)", body["data"])
	}
	if id := data[0].(map[string]any)["id"].(string); id != "m1" {
		t.Errorf("data[0].id = %q, want m1", id)
	}
}

// TestInfoEndpointReportsEnabled verifies that /llama-swappy/info keeps
// disabled models in the models array but marks them enabled: false.
func TestInfoEndpointReportsEnabled(t *testing.T) {
	be := backend(t)
	defer be.Close()
	srv, _, _ := newTestServerMutated(t, be, time.Minute, nil, nil, func(c *config.Config) {
		disableModel(c, "m2")
	})
	ts := httptest.NewServer(srv)
	defer ts.Close()

	_, body := getJSON(t, ts.URL+InfoPath)
	models, ok := body["models"].([]any)
	if !ok || len(models) != 2 {
		t.Fatalf("models = %v, want 2 entries", body["models"])
	}
	// Sorted by key: m1 first.
	m1 := models[0].(map[string]any)
	m2 := models[1].(map[string]any)
	if m1["enabled"] != true {
		t.Errorf("m1.enabled = %v, want true (key omitted)", m1["enabled"])
	}
	if m2["enabled"] != false {
		t.Errorf("m2.enabled = %v, want false", m2["enabled"])
	}
}

func TestMonitorEndpointDisabled(t *testing.T) {
	be := backend(t)
	defer be.Close()
	srv, _, _ := newTestServer(t, be, time.Minute, nil)
	ts := httptest.NewServer(srv)
	defer ts.Close()

	// The endpoint is always registered; with monitoring disabled it
	// answers 200 with an explicit enabled=false so consumers can tell
	// "monitoring off" from a missing endpoint.
	code, body := getJSON(t, ts.URL+"/llama-swappy/monitor")
	if code != http.StatusOK {
		t.Fatalf("status = %d, want 200", code)
	}
	if body["enabled"] != false {
		t.Errorf("enabled = %v, want false", body["enabled"])
	}
	if reason, _ := body["reason"].(string); reason == "" {
		t.Error("reason is empty")
	}

	resp, err := http.Post(ts.URL+"/llama-swappy/monitor", "application/json", bytes.NewReader([]byte(`{}`)))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusMethodNotAllowed {
		t.Errorf("POST monitor: status = %d, want 405", resp.StatusCode)
	}
}
