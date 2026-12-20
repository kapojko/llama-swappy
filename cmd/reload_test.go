package cmd

import (
	"fmt"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"testing"

	"llama-swappy/internal/config"
	"llama-swappy/internal/state"
)

func reloadTestLogger() *slog.Logger {
	return slog.New(slog.NewTextHandler(io.Discard, nil))
}

func writeReloadTestConfig(t *testing.T, path, content string) {
	t.Helper()
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatalf("write config: %v", err)
	}
}

func reloadTestYAML(ttl int, port int, backupDir, machine string, reloadEnabled *bool, modelName, cmd string) string {
	reload := ""
	if reloadEnabled != nil {
		reload = fmt.Sprintf("reload:\n  enabled: %t\n", *reloadEnabled)
	}
	return fmt.Sprintf(`globalTTL: %d
startPort: %d
%sbackup:
  enabled: true
  dir: %q
  machineName: %s
models:
  m1:
    name: %s
    cmd: %s
    proxy: http://127.0.0.1:${PORT}
`, ttl, port, reload, backupDir, machine, modelName, cmd)
}

func TestModelReloaderPreservesRestartOnlySettings(t *testing.T) {
	dir := t.TempDir()
	cfgPath := filepath.Join(dir, "config.yaml")
	backupDir := filepath.Join(dir, "startup-backup")
	newBackupDir := filepath.Join(dir, "new-backup")
	writeReloadTestConfig(t, cfgPath, reloadTestYAML(900, 12390, backupDir, "startup", nil, "Old", "oldcmd ${PORT}"))
	cfg, err := config.Load(cfgPath)
	if err != nil {
		t.Fatalf("initial Load: %v", err)
	}
	log := reloadTestLogger()
	store := state.New(cfg, inspectModels(log, cfg))
	backupCalls := 0
	var backedUp *config.Config
	reloader := newModelReloader(log, cfgPath, store, func(next *config.Config) {
		backupCalls++
		backedUp = next
	})

	disabled := false
	writeReloadTestConfig(t, cfgPath, reloadTestYAML(1, 12391, newBackupDir, "new", &disabled, "New", "newcmd ${PORT}"))
	if err := reloader.Reload(); err != nil {
		t.Fatalf("Reload: %v", err)
	}
	got := store.Get().Config
	if got.GlobalTTL != 900 || got.StartPort != 12390 {
		t.Fatalf("restart-only fields changed: TTL=%d port=%d", got.GlobalTTL, got.StartPort)
	}
	if got.Backup == nil || got.Backup.Dir != backupDir || got.Backup.MachineName != "startup" {
		t.Fatalf("backup settings changed: %+v", got.Backup)
	}
	if !got.Reload.IsEnabled() {
		t.Fatal("reload.enabled change was applied live")
	}
	if got.Models["m1"].Name != "New" || got.Models["m1"].Cmd != "newcmd ${PORT}" {
		t.Fatalf("models were not replaced: %+v", got.Models)
	}
	if backupCalls != 1 || backedUp == nil || backedUp.Backup.Dir != backupDir || backedUp.StartPort != 12390 {
		t.Fatalf("backup calls = %d, config = %+v", backupCalls, backedUp)
	}

	// A restart-only-only edit is accepted for its model metadata refresh,
	// but does not trigger another backup.
	writeReloadTestConfig(t, cfgPath, reloadTestYAML(2, 12392, newBackupDir, "new", &disabled, "New", "newcmd ${PORT}"))
	if err := reloader.Reload(); err != nil {
		t.Fatalf("restart-only Reload: %v", err)
	}
	if backupCalls != 1 {
		t.Fatalf("backup called for restart-only edit; calls = %d", backupCalls)
	}
	if got = store.Get().Config; got.GlobalTTL != 900 || got.StartPort != 12390 {
		t.Fatalf("restart-only fields changed on second reload: %+v", got)
	}

	// Both syntax and semantic validation failures leave the last good
	// snapshot and backup state untouched.
	for _, content := range []string{"{{{", reloadTestYAML(900, 12390, backupDir, "startup", nil, "Broken", "")} {
		writeReloadTestConfig(t, cfgPath, content)
		if err := reloader.Reload(); err == nil {
			t.Fatalf("Reload accepted invalid content %q", content)
		}
		if got = store.Get().Config; got.Models["m1"].Name != "New" || backupCalls != 1 {
			t.Fatalf("invalid reload changed state: models=%+v backupCalls=%d", got.Models, backupCalls)
		}
	}
}

func TestModelReloaderDoesNotEnableBackupLive(t *testing.T) {
	dir := t.TempDir()
	cfgPath := filepath.Join(dir, "config.yaml")
	initial := `globalTTL: 900
startPort: 12390
models:
  m1:
    name: Old
    cmd: oldcmd ${PORT}
    proxy: http://127.0.0.1:${PORT}
`
	writeReloadTestConfig(t, cfgPath, initial)
	cfg, err := config.Load(cfgPath)
	if err != nil {
		t.Fatal(err)
	}
	log := reloadTestLogger()
	store := state.New(cfg, inspectModels(log, cfg))
	backupCalls := 0
	reloader := newModelReloader(log, cfgPath, store, func(*config.Config) { backupCalls++ })
	updated := fmt.Sprintf(`globalTTL: 900
startPort: 12390
backup:
  enabled: true
  dir: %q
models:
  m1:
    name: New
    cmd: newcmd ${PORT}
    proxy: http://127.0.0.1:${PORT}
`, filepath.Join(dir, "backup"))
	writeReloadTestConfig(t, cfgPath, updated)
	if err := reloader.Reload(); err != nil {
		t.Fatalf("Reload: %v", err)
	}
	if backupCalls != 0 {
		t.Fatalf("backup enabled live; calls = %d", backupCalls)
	}
	if store.Get().Config.Backup != nil {
		t.Fatal("backup section was applied live")
	}
}
