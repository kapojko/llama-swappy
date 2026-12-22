package cmd

import (
	"log/slog"
	"reflect"
	"sync"

	"llama-swappy/internal/config"
	"llama-swappy/internal/inspect"
	"llama-swappy/internal/state"
)

// inspectModels parses all model run scripts. A script that cannot be
// read is not a config validation error: the model remains usable and is
// reported without derived metadata, just as at startup.
func inspectModels(log *slog.Logger, cfg *config.Config) map[string]inspect.Info {
	infos := make(map[string]inspect.Info, len(cfg.Models))
	for key, m := range cfg.Models {
		if !m.IsEnabled() {
			log.Info("model disabled in config", "model", key)
		}
		info, err := inspect.Inspect(m.Cmd, cfg.StartPort)
		if err != nil {
			log.Warn("model metadata: parse failed", "model", key, "err", err)
			continue
		}
		infos[key] = info
		attrs := []any{"model", key, "name", m.Name}
		if info.ContextSize > 0 {
			attrs = append(attrs, "contextSize", info.ContextSize)
		}
		if info.Slots > 0 {
			attrs = append(attrs, "slots", info.Slots)
		}
		if mt := inspect.MaxTokens(m.MaxTokens, info); mt > 0 {
			attrs = append(attrs, "maxTokens", mt)
		}
		if info.Reasoning != nil {
			attrs = append(attrs, "reasoning", *info.Reasoning)
		}
		if info.Vision != nil {
			attrs = append(attrs, "vision", *info.Vision)
		}
		if info.DefaultReasoningEffort != "" {
			attrs = append(attrs, "defaultReasoningEffort", info.DefaultReasoningEffort)
		}
		if info.ModelFile != "" {
			attrs = append(attrs, "modelFile", info.ModelFile)
		}
		if len(info.DeclaredReasoningEffortLevels) > 0 {
			attrs = append(attrs, "reasoningEffortLevels", info.DeclaredReasoningEffortLevels)
		}
		if len(info.DeclaredReasoningEffortRejected) > 0 {
			attrs = append(attrs, "reasoningEffortRejected", info.DeclaredReasoningEffortRejected)
		}
		log.Info("model metadata", attrs...)
	}
	return infos
}

// modelReloader serializes watcher and manual reload requests. Only the
// models map is taken from the newly loaded file; all other fields in next
// are copied from the current runtime configuration.
type modelReloader struct {
	log    *slog.Logger
	path   string
	store  *state.Store
	backup func(*config.Config)
	mu     sync.Mutex
}

func newModelReloader(log *slog.Logger, path string, store *state.Store, backupFn func(*config.Config)) *modelReloader {
	return &modelReloader{log: log, path: path, store: store, backup: backupFn}
}

// Reload loads and validates the file, inspects the new model metadata,
// and atomically publishes the model-only configuration update. Backup is
// best-effort and uses the backup settings captured at startup.
func (r *modelReloader) Reload() error {
	r.mu.Lock()
	defer r.mu.Unlock()

	loaded, err := config.Load(r.path)
	if err != nil {
		return err
	}
	current := r.store.Get().Config
	next := *current
	next.Models = loaded.Models
	modelsChanged := !reflect.DeepEqual(current.Models, loaded.Models)
	logRestartOnlyChanges(r.log, current, loaded)

	// next retains the startup startPort, backup, monitor, poweroff, TTL,
	// and reload settings. In particular, a new startPort in the file must
	// not change the commands or URLs of models started by this process.
	infos := inspectModels(r.log, &next)
	r.store.ReplaceModels(&next, infos)
	r.log.Info("config reloaded", "file", r.path, "models", len(next.Models), "modelsChanged", modelsChanged)

	if modelsChanged && next.Backup != nil && next.Backup.Enabled && r.backup != nil {
		r.backup(&next)
	}
	return nil
}

// logRestartOnlyChanges makes it explicit which valid edits were not
// applied to the running process.
func logRestartOnlyChanges(log *slog.Logger, current, loaded *config.Config) {
	if current.GlobalTTL != loaded.GlobalTTL {
		log.Warn("config reload: globalTTL change requires restart", "current", current.GlobalTTL, "new", loaded.GlobalTTL)
	}
	if current.StartPort != loaded.StartPort {
		log.Warn("config reload: startPort change requires restart", "current", current.StartPort, "new", loaded.StartPort)
	}
	if !reflect.DeepEqual(current.Monitor, loaded.Monitor) {
		log.Warn("config reload: monitor change requires restart")
	}
	if !reflect.DeepEqual(current.Poweroff, loaded.Poweroff) {
		log.Warn("config reload: poweroff change requires restart")
	}
	if !reflect.DeepEqual(current.Backup, loaded.Backup) {
		log.Warn("config reload: backup change requires restart")
	}
	if current.Reload.IsEnabled() != loaded.Reload.IsEnabled() {
		log.Warn("config reload: reload.enabled change requires restart", "current", current.Reload.IsEnabled(), "new", loaded.Reload.IsEnabled())
	}
}
