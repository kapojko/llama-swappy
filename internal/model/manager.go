package model

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"

	"llama-swappy/internal/config"
	"llama-swappy/internal/inspect"
	"llama-swappy/internal/state"
)

// Starter spawns the process that runs a model.
type Starter interface {
	Start(cmd string, out io.Writer) (Handle, error)
}

// Handle is a running model process.
type Handle interface {
	Kill() error
	Wait() error
	// Done returns a channel that is closed once the process has
	// exited, so a readiness wait can fail fast on an early exit.
	Done() <-chan struct{}
}

// defaultReadyTimeout is the readiness timeout used when a model does
// not configure its own loadTimeout.
const defaultReadyTimeout = 5 * time.Minute

// defaultRestartDelay is how long the manager waits after an unexpected
// model exit before auto-restarting the model.
const defaultRestartDelay = 10 * time.Second

// maxAutoRestarts caps the number of consecutive auto-restarts after
// crashes or failed starts that never served a request; beyond it, only
// an explicit request restarts the model. Together with the backoff
// below the default of 5 spans several minutes, enough to outlast
// GPU drivers that release the previous model's memory slowly.
const maxAutoRestarts = 5

// maxBackoff caps the exponential growth of the auto-restart delay.
const maxBackoff = 2 * time.Minute

var (
	// ErrModelNotFound identifies a request for a key absent from the
	// current model map.
	ErrModelNotFound = errors.New("model not found in config")
	// ErrModelDisabled identifies a request for a disabled model.
	ErrModelDisabled = errors.New("model is disabled in config")
)

// Event describes a model lifecycle transition. Definition, Metadata and
// ProxyURL are the exact load-time snapshot associated with the event.
type Event struct {
	Action     string
	Key        string
	Definition config.Model
	Metadata   inspect.Info
	ProxyURL   string
}

// Options configures the Manager. Zero values fall back to sensible
// defaults (TTL from config, per-model loadTimeout or a 5m readiness
// timeout, 500ms polling, 10s restart delay).
type Options struct {
	Logger  *slog.Logger
	Out     io.Writer
	Starter Starter
	TTL     time.Duration
	// ReadyTimeout is the fallback for models without a loadTimeout.
	// Zero uses the default of 5 minutes.
	ReadyTimeout time.Duration
	PollInterval time.Duration
	RestartDelay time.Duration
	// OnEvent, when set, is notified of model lifecycle transitions
	// with one of the Event* actions. It is called synchronously from
	// the manager's goroutines while its mutex is held, so a callback
	// must not call back into the Manager (the monitor uses it to log
	// model loads/unloads next to its hardware samples).
	OnEvent func(Event)
}

// Model lifecycle actions passed to Options.OnEvent.
const (
	// EventLoaded is emitted once a model has become ready to serve.
	EventLoaded = "loaded"
	// EventUnloaded is emitted when the active model is gone: idle
	// unload, swap-out, manual unload, crash or shutdown.
	EventUnloaded = "unloaded"
)

// active tracks the currently loaded model. At most one model is
// loaded at a time; a request for another model "swaps" it in.
type active struct {
	key       string
	handle    Handle
	proxyURL  string
	startedAt time.Time
	served    bool
	def       config.Model
	info      inspect.Info
}

// Manager owns the lifecycle of the single active model: starting,
// readiness probing, idle unloading, crash detection, auto-restart and
// stopping.
type Manager struct {
	store        *state.Store
	log          *slog.Logger
	out          io.Writer
	starter      Starter
	ttl          time.Duration
	readyTimeout time.Duration
	poll         time.Duration
	restartDelay time.Duration
	onEvent      func(Event)

	mu         sync.Mutex
	cur        *active
	lastActive time.Time
	// crashLoops counts consecutive starts (spawn errors, crashes,
	// readiness failures) per model key that never served a request.
	crashLoops   map[string]int
	restartTimer *time.Timer

	ctx    context.Context
	cancel context.CancelFunc
}

// New creates a Manager and starts the idle-monitor goroutine.
func New(cfg *config.Config, opts Options) *Manager {
	if cfg == nil {
		panic("model: config is required")
	}
	log := opts.Logger
	if log == nil {
		log = slog.Default()
	}
	out := opts.Out
	if out == nil {
		out = io.Discard
	}
	starter := opts.Starter
	if starter == nil {
		starter = ProcessStarter{}
	}
	ttl := opts.TTL
	if ttl <= 0 {
		ttl = time.Duration(cfg.GlobalTTL) * time.Second
	}
	ready := opts.ReadyTimeout
	if ready <= 0 {
		ready = defaultReadyTimeout
	}
	poll := opts.PollInterval
	if poll <= 0 {
		poll = 500 * time.Millisecond
	}
	restart := opts.RestartDelay
	if restart <= 0 {
		restart = defaultRestartDelay
	}
	ctx, cancel := context.WithCancel(context.Background())
	m := &Manager{
		store:        state.New(cfg, nil),
		log:          log,
		out:          out,
		starter:      starter,
		ttl:          ttl,
		readyTimeout: ready,
		poll:         poll,
		restartDelay: restart,
		onEvent:      opts.OnEvent,
		crashLoops:   map[string]int{},
		ctx:          ctx,
		cancel:       cancel,
	}
	go m.monitor()
	return m
}

// EnsureModel makes sure the model key is loaded and returns its proxy
// URL. If a different model is currently loaded it is unloaded first
// ("swap"). Concurrent callers are serialized; later callers wait for
// the first one to finish and then reuse the loaded model.
func (m *Manager) EnsureModel(key string) (string, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.cur != nil && m.cur.key == key {
		// The active snapshot remains valid even if reload removed or
		// disabled this key in the newest config.
		m.lastActive = time.Now()
		return m.cur.proxyURL, nil
	}
	// Reject an unknown/disabled requested model before stopping the
	// current one. Use the same snapshot for validation and the start so a
	// concurrent reload cannot mix the two decisions.
	snap := m.store.Get()
	def, ok := snap.Config.Models[key]
	if !ok {
		return "", fmt.Errorf("%w: %q", ErrModelNotFound, key)
	}
	if !def.IsEnabled() {
		return "", fmt.Errorf("%w: %q", ErrModelDisabled, key)
	}
	if m.cur != nil {
		m.log.Info("swapping out model", "model", m.cur.key, "in", key)
		m.stopLocked()
	}
	// An explicit request starts a fresh crash-streak for this model: a
	// burned-out streak must not block a deliberate retry. Streaks of
	// other models are tracked separately.
	delete(m.crashLoops, key)
	return m.startLockedWithSnapshot(key, snap)
}

// startLocked spawns the model for key, waits for readiness and
// registers it as the active model. The caller must hold m.mu.
func (m *Manager) startLocked(key string) (string, error) {
	// Capture one snapshot for the whole start. A reload during readiness
	// must not change the command or proxy URL of this process.
	return m.startLockedWithSnapshot(key, m.store.Get())
}

// readyTimeoutFor returns the readiness timeout for def. A model's
// loadTimeout takes precedence over the manager's fallback timeout.
func (m *Manager) readyTimeoutFor(def config.Model) (time.Duration, error) {
	if def.LoadTimeout == "" {
		return m.readyTimeout, nil
	}
	return def.LoadTimeoutDuration()
}

// startLockedWithSnapshot starts key using one immutable config/metadata
// snapshot. The caller must hold m.mu.
func (m *Manager) startLockedWithSnapshot(key string, snap state.Snapshot) (string, error) {
	cfg := snap.Config
	def, ok := cfg.Models[key]
	if !ok {
		return "", fmt.Errorf("%w: %q", ErrModelNotFound, key)
	}
	if !def.IsEnabled() {
		return "", fmt.Errorf("%w: %q", ErrModelDisabled, key)
	}
	readyTimeout, err := m.readyTimeoutFor(def)
	if err != nil {
		return "", fmt.Errorf("model %q: %w", key, err)
	}
	port := strconv.Itoa(cfg.StartPort)
	proxyURL := def.ProxyURL(cfg.StartPort)
	cmd := strings.ReplaceAll(def.Cmd, config.PortPlaceholder, port)
	m.log.Info("starting model", "model", key, "cmd", cmd)
	h, err := m.starter.Start(cmd, m.out)
	if err != nil {
		m.log.Error("start failed", "model", key, "err", err)
		m.failStartLocked(key, err)
		return "", fmt.Errorf("start model %q: %w", key, err)
	}
	if err := m.waitReadyWithTimeout(proxyURL, h, readyTimeout); err != nil {
		_ = h.Kill()
		_ = h.Wait()
		m.log.Error("model not ready, unloaded", "model", key, "err", err)
		m.failStartLocked(key, err)
		return "", fmt.Errorf("model %q not ready: %w", key, err)
	}
	// Any successful start cancels a pending crash restart, so a client
	// request during the restart window wins and the timer no-ops.
	m.cancelRestartTimerLocked()
	a := &active{key: key, handle: h, proxyURL: proxyURL, startedAt: time.Now(), def: def, info: snap.Infos[key]}
	m.cur = a
	m.lastActive = time.Now()
	m.log.Info("model ready", "model", key, "proxy", proxyURL)
	m.emitEvent(EventLoaded, a)
	go m.watch(a)
	return proxyURL, nil
}

// emitEvent notifies the optional lifecycle listener with the active
// model's load-time snapshot.
func (m *Manager) emitEvent(action string, a *active) {
	if m.onEvent != nil {
		m.onEvent(Event{Action: action, Key: a.key, Definition: a.def, Metadata: a.info, ProxyURL: a.proxyURL})
	}
}

// Current returns the key of the loaded model, or "" if none.
func (m *Manager) Current() string {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.cur == nil {
		return ""
	}
	return m.cur.key
}

// ActiveState is the load-time snapshot of the currently loaded model.
type ActiveState struct {
	Key        string
	Definition config.Model
	Metadata   inspect.Info
	Remaining  time.Duration
}

// ActiveInfo returns the active model's snapshot and remaining idle time.
func (m *Manager) ActiveInfo() (ActiveState, bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.cur == nil {
		return ActiveState{}, false
	}
	rem := m.ttl - time.Since(m.lastActive)
	if rem < 0 {
		rem = 0
	}
	return ActiveState{
		Key:        m.cur.key,
		Definition: m.cur.def,
		Metadata:   m.cur.info,
		Remaining:  rem,
	}, true
}

// IdleInfo reports the key of the loaded model and how much idle time
// it has left before the monitor unloads it, or ok=false if no model
// is loaded. The remaining time mirrors the monitor's clock: TTL minus
// the time since the last completed response.
func (m *Manager) IdleInfo() (key string, remaining time.Duration, ok bool) {
	active, ok := m.ActiveInfo()
	if !ok {
		return "", 0, false
	}
	return active.Key, active.Remaining, true
}

// State returns the shared configuration/metadata store. Reload code uses
// it to publish a new model snapshot without mutating maps in place.
func (m *Manager) State() *state.Store {
	return m.store
}

// MarkServed reports that the model key produced a successful (2xx)
// response. It resets the consecutive-crash counter on the model's next
// exit and refreshes lastActive, so the idle TTL is counted from the
// last completed response (or the request start, whichever is later)
// instead of the request start alone. It is a no-op if key is no longer
// the active model (e.g. it was swapped out while the response was
// still streaming). Note: a single request that runs longer than the
// TTL can still be unloaded mid-stream, since the timer is only
// refreshed when a response completes.
func (m *Manager) MarkServed(key string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.cur != nil && m.cur.key == key {
		m.cur.served = true
		m.lastActive = time.Now()
	}
}

// StopAll unloads the current model, if any.
func (m *Manager) StopAll() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.stopLocked()
}

// Close stops the idle monitor, cancels any pending auto-restart and
// unloads any loaded model.
func (m *Manager) Close() {
	m.cancel()
	m.mu.Lock()
	m.cancelRestartTimerLocked()
	m.mu.Unlock()
	m.StopAll()
}

// monitor unloads the active model once it has been idle longer than TTL.
func (m *Manager) monitor() {
	t := time.NewTicker(m.poll)
	defer t.Stop()
	for {
		select {
		case <-m.ctx.Done():
			return
		case <-t.C:
			// Check and stop atomically under the lock so a request that
			// just refreshed lastActive cannot be unloaded mid-request.
			m.mu.Lock()
			if m.cur != nil && time.Since(m.lastActive) >= m.ttl {
				m.log.Info("unloading model: idle TTL exceeded", "model", m.cur.key, "idle", time.Since(m.lastActive))
				m.stopLocked()
			}
			m.mu.Unlock()
		}
	}
}

func (m *Manager) stopLocked() {
	if m.cur == nil {
		return
	}
	a := m.cur
	key := a.key
	m.log.Info("stopping model", "model", key)
	// Clear before killing so the exit watcher ignores the exit we cause
	// (crash at the same instant as an idle unload or swap).
	m.cur = nil
	if err := a.handle.Kill(); err != nil {
		m.log.Warn("kill model failed", "model", key, "err", err)
	}
	// A termination exit (signal or non-zero code) is the expected
	// outcome of the stop, so only non-exit errors are reported.
	if err := stopErr(a.handle.Wait()); err != nil {
		m.log.Warn("wait model failed", "model", key, "err", err)
	}
	m.emitEvent(EventUnloaded, a)
}

// watch observes the model process. On an unexpected exit it clears the
// active model and schedules an auto-restart, unless the crash-loop cap
// has been reached.
func (m *Manager) watch(a *active) {
	err := a.handle.Wait()
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.cur != a {
		// Self-initiated exit (idle unload, swap, shutdown) or an exit
		// already handled; ignore.
		return
	}
	m.log.Error("model exited unexpectedly", "model", a.key, "uptime", time.Since(a.startedAt), "err", err)
	m.cur = nil
	m.emitEvent(EventUnloaded, a)
	if a.served {
		delete(m.crashLoops, a.key)
	}
	m.failStartLocked(a.key, err)
}

// failStartLocked records a failed start of key — a spawn error, a crash,
// or a readiness failure — and schedules an auto-retry with backoff,
// unless the consecutive-failure cap is reached. A failed load is often
// transient (e.g. a GPU driver that releases the previous model's memory
// asynchronously), so retrying heals the swap without client action.
// The caller must hold m.mu.
func (m *Manager) failStartLocked(key string, cause error) {
	m.crashLoops[key]++
	if m.crashLoops[key] > maxAutoRestarts {
		m.log.Warn("auto-restart suppressed: consecutive failures without a served request",
			"model", key, "failures", m.crashLoops[key], "err", cause)
		return
	}
	m.scheduleRestartLocked(key)
}

// scheduleRestartLocked arms the backoff auto-restart for key: the delay
// doubles with each consecutive failure (restartDelay, 2x, 4x, ...),
// capped at maxBackoff, so a model whose start keeps failing (e.g. while
// a GPU driver slowly releases memory) is retried over minutes instead
// of being hammered. The caller must hold m.mu.
func (m *Manager) scheduleRestartLocked(key string) {
	if m.restartTimer != nil {
		m.restartTimer.Stop()
	}
	delay := m.restartDelay
	for i := 1; i < m.crashLoops[key] && delay < maxBackoff; i++ {
		delay *= 2
	}
	if delay > maxBackoff {
		delay = maxBackoff
	}
	m.restartTimer = time.AfterFunc(delay, func() {
		m.mu.Lock()
		defer m.mu.Unlock()
		if m.ctx.Err() != nil || m.cur != nil {
			return
		}
		m.log.Info("restarting model after failure", "model", key, "delay", delay)
		if _, err := m.startLocked(key); err != nil {
			m.log.Error("auto-restart failed", "model", key, "err", err)
		}
	})
}

// cancelRestartTimerLocked stops any pending auto-restart. The caller
// must hold m.mu.
func (m *Manager) cancelRestartTimerLocked() {
	if m.restartTimer != nil {
		m.restartTimer.Stop()
		m.restartTimer = nil
	}
}

// waitReady polls proxyURL + "/health" using the manager's fallback
// readiness timeout.
func (m *Manager) waitReady(proxyURL string, h Handle) error {
	return m.waitReadyWithTimeout(proxyURL, h, m.readyTimeout)
}

// waitReadyWithTimeout polls proxyURL + "/health" until it answers 2xx/3xx,
// the process exits (fail fast: a crashed load must not burn the whole
// readiness timeout), or the supplied readiness timeout expires.
func (m *Manager) waitReadyWithTimeout(proxyURL string, h Handle, timeout time.Duration) error {
	url := strings.TrimRight(proxyURL, "/") + "/health"
	deadline := time.Now().Add(timeout)
	for {
		remaining := time.Until(deadline)
		if remaining <= 0 {
			break
		}
		// Bound each HTTP request by both the usual 2s probe timeout and
		// the remaining readiness deadline, so short loadTimeout values
		// are honored even when a health endpoint hangs.
		requestTimeout := 2 * time.Second
		if remaining < requestTimeout {
			requestTimeout = remaining
		}
		client := &http.Client{Timeout: requestTimeout}
		resp, err := client.Get(url)
		if err == nil {
			_ = resp.Body.Close()
			if resp.StatusCode >= 200 && resp.StatusCode < 300 {
				return nil
			}
		}
		remaining = time.Until(deadline)
		if remaining <= 0 {
			break
		}
		sleep := m.poll
		if sleep > remaining {
			sleep = remaining
		}
		select {
		case <-m.ctx.Done():
			return fmt.Errorf("manager closed")
		case <-h.Done():
			if werr := h.Wait(); werr != nil {
				return fmt.Errorf("model process exited before becoming ready: %w", werr)
			}
			return fmt.Errorf("model process exited before becoming ready")
		case <-time.After(sleep):
		}
	}
	return fmt.Errorf("timed out waiting for %s to become ready", url)
}
