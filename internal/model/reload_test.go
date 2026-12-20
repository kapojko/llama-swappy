package model

import (
	"errors"
	"strings"
	"testing"
	"time"

	"llama-swappy/internal/config"
	"llama-swappy/internal/inspect"
)

func publishManagerModels(m *Manager, models map[string]config.Model, infos map[string]inspect.Info) {
	current := m.State().Get().Config
	next := *current
	next.Models = models
	m.State().ReplaceModels(&next, infos)
}

func TestReloadKeepsActiveSnapshotUntilUnload(t *testing.T) {
	ts := readyBackend()
	defer ts.Close()
	m, fs := newTestManager(t, ts, time.Minute, 5*time.Second, time.Second)
	oldInfo := inspect.Info{ContextSize: 1234, Slots: 2}
	m.State().SetInfos(map[string]inspect.Info{"m1": oldInfo})

	if _, err := m.EnsureModel("m1"); err != nil {
		t.Fatalf("initial EnsureModel: %v", err)
	}
	newDef := config.Model{
		Name:  "New name",
		Cmd:   "newcmd ${PORT}",
		Proxy: "http://127.0.0.1:${PORT}/new",
	}
	publishManagerModels(m, map[string]config.Model{"m1": newDef}, map[string]inspect.Info{
		"m1": {ContextSize: 9999, Slots: 8},
	})

	active, ok := m.ActiveInfo()
	if !ok {
		t.Fatal("active model disappeared after reload")
	}
	if active.Definition.Name != "Model One" || active.Metadata.ContextSize != 1234 {
		t.Fatalf("active snapshot changed on reload: %+v", active)
	}
	got, err := m.EnsureModel("m1")
	if err != nil {
		t.Fatalf("EnsureModel for active old model: %v", err)
	}
	if got != ts.URL {
		t.Fatalf("active proxy URL = %q, want old URL %q", got, ts.URL)
	}
	if fs.count() != 1 {
		t.Fatalf("reload restarted active model; handles = %d", fs.count())
	}

	m.StopAll()
	got, err = m.EnsureModel("m1")
	if err != nil {
		t.Fatalf("EnsureModel after unload: %v", err)
	}
	if want := ts.URL + "/new"; got != want {
		t.Fatalf("new proxy URL = %q, want %q", got, want)
	}
	if fs.count() != 2 {
		t.Fatalf("handles after unload/restart = %d, want 2", fs.count())
	}
	if len(fs.cmds) != 2 || !strings.HasPrefix(fs.cmds[1], "newcmd ") {
		t.Fatalf("commands = %v, want the new command", fs.cmds)
	}
}

func TestReloadDeletedOrDisabledActiveModel(t *testing.T) {
	for _, mode := range []string{"deleted", "disabled"} {
		t.Run(mode, func(t *testing.T) {
			ts := readyBackend()
			defer ts.Close()
			m, fs := newTestManager(t, ts, time.Minute, 5*time.Second, time.Second)
			if _, err := m.EnsureModel("m1"); err != nil {
				t.Fatalf("initial EnsureModel: %v", err)
			}

			models := map[string]config.Model{
				"m2": {Name: "Model Two", Cmd: "cmd2", Proxy: "http://127.0.0.1:${PORT}"},
			}
			wantErr := ErrModelNotFound
			if mode == "disabled" {
				disabled := false
				models["m1"] = config.Model{Name: "Disabled", Cmd: "newcmd", Proxy: "http://127.0.0.1:${PORT}", Enabled: &disabled}
				wantErr = ErrModelDisabled
			}
			publishManagerModels(m, models, nil)

			got, err := m.EnsureModel("m1")
			if err != nil || got != ts.URL {
				t.Fatalf("active old model request = %q, %v; want old URL", got, err)
			}
			if fs.count() != 1 {
				t.Fatalf("active model was restarted; handles = %d", fs.count())
			}
			m.StopAll()
			if _, err := m.EnsureModel("m1"); !errors.Is(err, wantErr) {
				t.Fatalf("request after unload error = %v, want %v", err, wantErr)
			}
			if fs.count() != 1 {
				t.Fatalf("deleted/disabled model started after unload; handles = %d", fs.count())
			}
		})
	}
}

func TestCrashRestartUsesLatestModelConfig(t *testing.T) {
	ts := readyBackend()
	defer ts.Close()
	m, fs := newTestManager(t, ts, time.Minute, 5*time.Second, 50*time.Millisecond)
	if _, err := m.EnsureModel("m1"); err != nil {
		t.Fatalf("initial EnsureModel: %v", err)
	}
	publishManagerModels(m, map[string]config.Model{
		"m1": {Name: "New", Cmd: "newcmd ${PORT}", Proxy: "http://127.0.0.1:${PORT}"},
	}, nil)
	fs.last().crash()
	waitForCurrent(t, m, "")
	waitForCurrent(t, m, "m1")
	if fs.count() != 2 {
		t.Fatalf("handles after crash restart = %d, want 2", fs.count())
	}
	if len(fs.cmds) < 2 || fs.cmds[1] == fs.cmds[0] {
		t.Fatalf("auto-restart did not use new command: %v", fs.cmds)
	}
}

func TestInvalidRequestDoesNotUnloadCurrent(t *testing.T) {
	for _, mode := range []string{"unknown", "disabled"} {
		t.Run(mode, func(t *testing.T) {
			ts := readyBackend()
			defer ts.Close()
			m, fs := newTestManager(t, ts, time.Minute, 5*time.Second, time.Second)
			if _, err := m.EnsureModel("m1"); err != nil {
				t.Fatalf("initial EnsureModel: %v", err)
			}
			first := fs.last()
			key := "unknown"
			wantErr := ErrModelNotFound
			if mode == "disabled" {
				key = "m2"
				wantErr = ErrModelDisabled
				disabled := false
				publishManagerModels(m, map[string]config.Model{
					"m1": {Name: "Model One", Cmd: "cmd1", Proxy: "http://127.0.0.1:${PORT}"},
					"m2": {Name: "Model Two", Cmd: "cmd2", Proxy: "http://127.0.0.1:${PORT}", Enabled: &disabled},
				}, nil)
			}
			if _, err := m.EnsureModel(key); !errors.Is(err, wantErr) {
				t.Fatalf("EnsureModel(%s) error = %v, want %v", key, err, wantErr)
			}
			if m.Current() != "m1" || first.wasKilled() || fs.count() != 1 {
				t.Fatalf("invalid request unloaded current model: current=%q killed=%v handles=%d", m.Current(), first.wasKilled(), fs.count())
			}
		})
	}
}
