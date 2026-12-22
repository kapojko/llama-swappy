package proxy

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httputil"
	"net/url"
	"sort"
	"strings"

	"llama-swappy/internal/caps"
	"llama-swappy/internal/config"
	"llama-swappy/internal/inspect"
	"llama-swappy/internal/model"
	"llama-swappy/internal/monitor"
	"llama-swappy/internal/poweroff"
	"llama-swappy/internal/state"
	"llama-swappy/internal/version"
)

// InfoPath is the self-description endpoint: it reports the running
// version, the currently loaded model with its time-to-unload, and the
// metadata of every configured model.
const InfoPath = "/llama-swappy/info"

// ModelsPath is the standard OpenAI model list endpoint; it reports the
// enabled models as id/name pairs (disabled ones are hidden).
const ModelsPath = "/v1/models"

// UnloadPath is the control endpoint that unloads the currently loaded
// model on demand (POST only), without stopping the proxy itself.
const UnloadPath = "/llama-swappy/unload"

// ReloadPath manually triggers the same configuration reload used by the
// file watcher. It is available even when automatic reload is disabled.
const ReloadPath = "/llama-swappy/reload"

// ResetPath is the control endpoint that returns the idle poweroff
// counter to the state it has just after an application start
// (POST only): countdown cancelled, counter disarmed, note and error
// cleared (a failed poweroff command recovers). The counter arms again
// on the next model load. With the poweroff feature disabled it
// answers 200 with {"enabled":false}, like /monitor does.
const ResetPath = "/llama-swappy/reset"

// MonitorPath is the hardware monitoring endpoint (GET only). It is
// always registered, even when monitoring is disabled in the config:
// it then answers 200 with {"enabled":false,"reason":...} so a
// downstream consumer can tell "monitoring off" from "old app without
// the endpoint".
const MonitorPath = "/llama-swappy/monitor"

// LlamaPathPrefix is the namespace under which selected native
// llama-server endpoints are exposed: /llama/<path> is forwarded to the
// target model's llama-server as /<path>. The exposed endpoints are
// listed in llamaNativeEndpoints; everything else under the prefix gets
// a 404. Keeping the list here (instead of in a fronting reverse proxy
// such as nginx) means the fronting proxy only ever needs one stable
// routing rule for the prefix.
const LlamaPathPrefix = "/llama"

// llamaNativeEndpoints lists the native llama-server endpoints (paths
// relative to LlamaPathPrefix) that are forwarded to the target model.
// Only non-inference helpers are allowed: they use the model's tokenizer
// or templates without touching prefill/decode.
var llamaNativeEndpoints = map[string]bool{
	"/tokenize":       true,
	"/detokenize":     true,
	"/apply-template": true,
}

// Server listens for OpenAI-compatible requests, routes them to the
// matching model (starting or swapping it as needed) and reverse
// proxies the request to that model's llama-server.
type Server struct {
	store *state.Store
	mgr   *model.Manager
	log   *slog.Logger
	mon   *monitor.Monitor
	po    *poweroff.Poweroff
	// caps holds the per-model chat template reasoning-effort caps
	// (probed after a load, cached across restarts); nil disables the
	// caps fields in /llama-swappy/info.
	caps *caps.Store
	// reloadFunc invokes the application's serialized config reload path.
	reloadFunc func() error
}

// New creates the proxy Server. infos holds the metadata parsed at
// startup from each model's run script; keys whose scripts could not be
// parsed are absent and are reported without those fields. mon is the
// optional hardware monitor; nil means monitoring is disabled in the
// config and the monitor endpoint reports that. po is the optional idle
// poweroff counter; nil means the feature is disabled and /info
// reports that. caps is the optional reasoning-effort caps store; nil
// means no caps are reported.
func New(cfg *config.Config, mgr *model.Manager, log *slog.Logger, infos map[string]inspect.Info, mon *monitor.Monitor, po *poweroff.Poweroff, capsStore *caps.Store) *Server {
	if log == nil {
		log = slog.Default()
	}
	if infos == nil {
		infos = map[string]inspect.Info{}
	}
	store := mgr.State()
	if store == nil {
		store = state.New(cfg, infos)
	} else {
		store.SetInfos(infos)
	}
	return &Server{store: store, mgr: mgr, log: log, mon: mon, po: po, caps: capsStore}
}

type apiError struct {
	Error struct {
		Type    string `json:"type"`
		Message string `json:"message"`
	} `json:"error"`
}

func (s *Server) writeError(w http.ResponseWriter, code int, msg string) {
	e := apiError{}
	e.Error.Message = msg
	if code < 500 {
		e.Error.Type = "invalid_request_error"
	} else {
		e.Error.Type = "server_error"
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(e)
}

func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	// Self-description endpoints are served by the proxy itself and
	// never proxied to a model.
	switch r.URL.Path {
	case InfoPath, ModelsPath:
		if r.Method != http.MethodGet {
			s.writeError(w, http.StatusMethodNotAllowed, "use GET")
			return
		}
		if r.URL.Path == InfoPath {
			s.serveInfo(w)
		} else {
			s.serveModels(w)
		}
		return
	case UnloadPath:
		if r.Method != http.MethodPost {
			s.writeError(w, http.StatusMethodNotAllowed, "use POST")
			return
		}
		s.serveUnload(w)
		return
	case ReloadPath:
		if r.Method != http.MethodPost {
			s.writeError(w, http.StatusMethodNotAllowed, "use POST")
			return
		}
		s.serveReload(w)
		return
	case ResetPath:
		if r.Method != http.MethodPost {
			s.writeError(w, http.StatusMethodNotAllowed, "use POST")
			return
		}
		s.serveReset(w)
		return
	case MonitorPath:
		if r.Method != http.MethodGet {
			s.writeError(w, http.StatusMethodNotAllowed, "use GET")
			return
		}
		s.serveMonitor(w)
		return
	}
	// Requests under LlamaPathPrefix are forwarded to the target model's
	// llama-server with the prefix stripped, if the endpoint is on the
	// whitelist. The "model" field in the body still selects the model,
	// same as for the OpenAI routes.
	if rest, ok := strings.CutPrefix(r.URL.Path, LlamaPathPrefix); ok {
		if !llamaNativeEndpoints[rest] {
			s.writeError(w, http.StatusNotFound, "unknown path "+r.URL.Path+"; allowed under "+LlamaPathPrefix+": tokenize, detokenize, apply-template")
			return
		}
		r.URL.Path = rest
		r.URL.RawPath = ""
	}
	body, err := io.ReadAll(r.Body)
	if err != nil {
		s.writeError(w, http.StatusBadRequest, "failed to read request body: "+err.Error())
		return
	}
	var req struct {
		Model string `json:"model"`
	}
	if err := json.Unmarshal(body, &req); err != nil || req.Model == "" {
		s.writeError(w, http.StatusBadRequest, "invalid request: missing model field")
		return
	}
	target, err := s.mgr.EnsureModel(req.Model)
	if err != nil {
		switch {
		case errors.Is(err, model.ErrModelNotFound):
			s.writeError(w, http.StatusNotFound, fmt.Sprintf("unknown model %q", req.Model))
		case errors.Is(err, model.ErrModelDisabled):
			s.writeError(w, http.StatusForbidden, fmt.Sprintf("model %q is disabled", req.Model))
		default:
			s.writeError(w, http.StatusServiceUnavailable, "model not available: "+err.Error())
		}
		return
	}
	ru, err := url.Parse(target)
	if err != nil {
		s.writeError(w, http.StatusInternalServerError, "bad proxy URL: "+err.Error())
		return
	}
	sw := &startedWriter{ResponseWriter: w}
	rp := httputil.NewSingleHostReverseProxy(ru)
	rp.ErrorHandler = func(w http.ResponseWriter, _ *http.Request, err error) {
		s.log.Warn("upstream error", "model", req.Model, "err", err)
		// If the response was already partially streamed the status code
		// cannot be rewritten; the client just sees a truncated response.
		if sw.started {
			return
		}
		s.writeError(sw, http.StatusBadGateway, "upstream error: "+err.Error())
	}
	r.Body = io.NopCloser(bytes.NewReader(body))
	s.log.Info("proxying request", "model", req.Model, "path", r.URL.Path)
	rp.ServeHTTP(sw, r)
	if sw.started && sw.code < 300 {
		s.mgr.MarkServed(req.Model)
	}
}

// modelInfo is one configured model in the info response. Fields that
// could not be derived (script missing, not text, flag absent) are
// omitted. Enabled always mirrors the config: true for an omitted or
// `enabled: true` key, false for `enabled: false`.
type modelInfo struct {
	Key         string `json:"key"`
	Name        string `json:"name"`
	Enabled     bool   `json:"enabled"`
	ContextSize int    `json:"contextSize,omitempty"`
	Slots       int    `json:"slots,omitempty"`
	MaxTokens   int    `json:"maxTokens,omitempty"`
	Reasoning   *bool  `json:"reasoning,omitempty"`
	// ModelFile is the file name (without a path) of the model's
	// weights file, from the script's first -m / --model occurrence.
	// Omitted when the script declares none or the value cannot be
	// resolved.
	ModelFile string   `json:"modelFile,omitempty"`
	Input     []string `json:"input"`
	// DefaultReasoningEffort is the effort level the run script sets
	// as the server-side default (--reasoning-effort or
	// --chat-template-kwargs); omitted when the script declares none.
	DefaultReasoningEffort string `json:"defaultReasoningEffort,omitempty"`
	// ReasoningEffortLevels / ReasoningEffortRejected are the chat
	// template's reasoning-effort capabilities: the lists the run
	// script declares via the --llama-swappy-reasoning-effort-levels /
	// -rejected pseudo-flags win when present (the owner's explicit
	// statement, e.g. on Strata hint lines); otherwise the caps probed
	// from the loaded engine's /props endpoint are reported (cached
	// across restarts); omitted when both are unknown.
	ReasoningEffortLevels   []string `json:"reasoningEffortLevels,omitempty"`
	ReasoningEffortRejected []string `json:"reasoningEffortRejected,omitempty"`
}

// currentModel is the loaded model in the info response.
type currentModel struct {
	Key             string `json:"key"`
	Name            string `json:"name"`
	SecondsToUnload int    `json:"secondsToUnload"`
}

// poweroffInfo is the idle poweroff section of the info response. It
// is always present so a client can tell "poweroff disabled" from an
// older server without the field; status is "disabled" when the
// feature is off. secondsLeft is set while counting; note explains the
// last blocked poweroff; error is set when the poweroff command
// failed (status "failed").
type poweroffInfo struct {
	Enabled     bool   `json:"enabled"`
	IdleSeconds int    `json:"idleSeconds,omitempty"`
	Status      string `json:"status"`
	SecondsLeft int    `json:"secondsLeft,omitempty"`
	Note        string `json:"note,omitempty"`
	Error       string `json:"error,omitempty"`
}

// infoResponse is the payload of GET InfoPath.
type infoResponse struct {
	Version  string        `json:"version"`
	Current  *currentModel `json:"current"`
	Models   []modelInfo   `json:"models"`
	Poweroff poweroffInfo  `json:"poweroff"`
}

// modelInput reports the modalities a model accepts: text, plus image
// when its run script declares an image reader (-mm/--mmproj for
// llama-server, --vision for Strata).
func modelInput(info inspect.Info) []string {
	if info.Vision != nil && *info.Vision {
		return []string{"text", "image"}
	}
	return []string{"text"}
}

// serveInfo answers GET InfoPath with the app version, the loaded model
// (with its remaining idle time) and all configured models.
func (s *Server) serveInfo(w http.ResponseWriter) {
	snap := s.store.Get()
	active, activeOK := s.mgr.ActiveInfo()
	keySet := make(map[string]bool, len(snap.Config.Models)+1)
	for key := range snap.Config.Models {
		keySet[key] = true
	}
	if activeOK {
		// Keep the active key visible with its old snapshot even when the
		// new config removed or disabled it.
		keySet[active.Key] = true
	}
	keys := make([]string, 0, len(keySet))
	for key := range keySet {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	resp := infoResponse{
		Version: version.Version,
		Models:  make([]modelInfo, 0, len(keys)),
	}
	for _, key := range keys {
		def := snap.Config.Models[key]
		info := snap.Infos[key]
		if activeOK && active.Key == key {
			def = active.Definition
			info = active.Metadata
		}
		mi := modelInfo{Key: key, Name: def.Name, Enabled: def.IsEnabled(), Input: modelInput(info)}
		mi.ContextSize = info.ContextSize
		mi.Slots = info.Slots
		mi.Reasoning = info.Reasoning
		mi.MaxTokens = inspect.MaxTokens(def.MaxTokens, info)
		mi.ModelFile = info.ModelFile
		mi.DefaultReasoningEffort = info.DefaultReasoningEffort
		if s.caps != nil {
			if c, ok := s.caps.Get(key, caps.CmdHash(def.Cmd)); ok {
				mi.ReasoningEffortLevels = c.Levels
				mi.ReasoningEffortRejected = c.Rejected
			}
		}
		// Script-declared level lists take precedence over the
		// probed caps: they are the owner's explicit statement
		// (engines like Strata do not answer /props at all).
		if l := info.DeclaredReasoningEffortLevels; len(l) > 0 {
			mi.ReasoningEffortLevels = l
		}
		if r := info.DeclaredReasoningEffortRejected; len(r) > 0 {
			mi.ReasoningEffortRejected = r
		}
		resp.Models = append(resp.Models, mi)
	}
	if activeOK {
		resp.Current = &currentModel{
			Key:             active.Key,
			Name:            active.Definition.Name,
			SecondsToUnload: int(active.Remaining.Seconds()),
		}
	}
	if st := s.po.Status(); st.Enabled {
		resp.Poweroff = poweroffInfo{
			Enabled:     true,
			IdleSeconds: st.IdleSeconds,
			Status:      st.State,
			SecondsLeft: st.SecondsLeft,
			Note:        st.Note,
			Error:       st.Error,
		}
	} else {
		resp.Poweroff = poweroffInfo{Enabled: false, Status: "disabled"}
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(resp)
}

// SetReloadFunc installs the manual reload callback. The callback must
// serialize concurrent watcher and HTTP reload requests.
func (s *Server) SetReloadFunc(fn func() error) {
	s.reloadFunc = fn
}

type reloadResponse struct {
	Reloaded bool   `json:"reloaded"`
	Error    string `json:"error,omitempty"`
}

func (s *Server) serveReload(w http.ResponseWriter) {
	w.Header().Set("Content-Type", "application/json")
	if s.reloadFunc == nil {
		w.WriteHeader(http.StatusServiceUnavailable)
		_ = json.NewEncoder(w).Encode(reloadResponse{Reloaded: false, Error: "config reload is not available"})
		return
	}
	if err := s.reloadFunc(); err != nil {
		s.log.Warn("config reload rejected", "err", err)
		w.WriteHeader(http.StatusBadRequest)
		_ = json.NewEncoder(w).Encode(reloadResponse{Reloaded: false, Error: err.Error()})
		return
	}
	_ = json.NewEncoder(w).Encode(reloadResponse{Reloaded: true})
}

// unloadResponse is the payload of POST UnloadPath: the key of the
// model that was unloaded, or null when nothing was loaded.
type unloadResponse struct {
	Unloaded *string `json:"unloaded"`
}

// serveUnload answers POST UnloadPath by unloading the currently loaded
// model (the same code path the idle unload uses) and reporting which
// model, if any, was stopped.
func (s *Server) serveUnload(w http.ResponseWriter) {
	key := s.mgr.Current()
	if key == "" {
		s.log.Info("unload requested: no model loaded")
	} else {
		s.log.Info("unload requested", "model", key)
		s.mgr.StopAll()
	}
	resp := unloadResponse{}
	if key != "" {
		resp.Unloaded = &key
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(resp)
}

// resetResponse is the payload of POST ResetPath. When the poweroff
// feature is disabled only enabled:false is present (the same shape
// /monitor uses, so a consumer can tell "disabled" from "old server
// without the endpoint"). Otherwise previous is the state before the
// reset and status the state after it ("waiting" after a real reset,
// or the untouched "initiated" when the machine is already going
// down).
type resetResponse struct {
	Enabled  bool   `json:"enabled"`
	Previous string `json:"previous,omitempty"`
	Status   string `json:"status,omitempty"`
}

// serveReset answers POST ResetPath by resetting the idle poweroff
// counter to the state it has just after an application start: waiting
// and unarmed, the countdown restarted from scratch after the next
// model load+unload. A failed poweroff command recovers too.
func (s *Server) serveReset(w http.ResponseWriter) {
	w.Header().Set("Content-Type", "application/json")
	if s.po == nil {
		_ = json.NewEncoder(w).Encode(resetResponse{})
		return
	}
	prev := s.po.Reset()
	status := s.po.Status().State
	if prev != status {
		s.log.Info("poweroff reset requested", "previous", prev, "status", status)
		s.mon.PoweroffReset(prev)
	} else {
		s.log.Info("poweroff reset requested: no-op", "status", status)
	}
	_ = json.NewEncoder(w).Encode(resetResponse{Enabled: true, Previous: prev, Status: status})
}

// serveMonitor answers GET MonitorPath with the hardware monitoring
// status: current values, last-minute averages, daily and weekly
// maxima. When monitoring is disabled the response says so explicitly
// (still 200) so consumers can distinguish the states.
func (s *Server) serveMonitor(w http.ResponseWriter) {
	w.Header().Set("Content-Type", "application/json")
	if s.mon == nil {
		_ = json.NewEncoder(w).Encode(monitor.Status{
			Enabled: false,
			Reason:  "monitoring is disabled in config",
		})
		return
	}
	_ = json.NewEncoder(w).Encode(s.mon.Status())
}

// openAIModel is one entry of the GET ModelsPath list.
type openAIModel struct {
	ID      string `json:"id"`
	Object  string `json:"object"`
	OwnedBy string `json:"owned_by"`
}

// serveModels answers GET ModelsPath in the standard OpenAI list format
// so generic clients can discover the usable models. Disabled models
// (`enabled: false`) are hidden: listing a model the proxy would
// refuse to load only invites 403s.
func (s *Server) serveModels(w http.ResponseWriter) {
	snap := s.store.Get()
	active, activeOK := s.mgr.ActiveInfo()
	definitions := make(map[string]config.Model, len(snap.Config.Models)+1)
	for key, def := range snap.Config.Models {
		definitions[key] = def
	}
	if activeOK {
		definitions[active.Key] = active.Definition
	}
	keys := make([]string, 0, len(definitions))
	for key, def := range definitions {
		if def.IsEnabled() {
			keys = append(keys, key)
		}
	}
	sort.Strings(keys)
	data := make([]openAIModel, 0, len(keys))
	for _, key := range keys {
		data = append(data, openAIModel{ID: key, Object: "model", OwnedBy: "llama-swappy"})
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(struct {
		Object string        `json:"object"`
		Data   []openAIModel `json:"data"`
	}{Object: "list", Data: data})
}

// startedWriter tracks whether any part of the response has been sent
// (and with which status code), so an error handler can tell whether it
// is still allowed to set the status code and the manager can tell
// whether a request was served.
type startedWriter struct {
	http.ResponseWriter
	started bool
	code    int
}

func (w *startedWriter) WriteHeader(code int) {
	w.started = true
	w.code = code
	w.ResponseWriter.WriteHeader(code)
}

func (w *startedWriter) Write(b []byte) (int, error) {
	w.started = true
	if w.code == 0 {
		w.code = http.StatusOK
	}
	return w.ResponseWriter.Write(b)
}

func (w *startedWriter) Flush() {
	if f, ok := w.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}
