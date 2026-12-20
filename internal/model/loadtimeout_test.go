package model

import (
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"llama-swappy/internal/config"
)

func TestReadyTimeoutForModel(t *testing.T) {
	m := &Manager{readyTimeout: 5 * time.Minute}
	tests := []struct {
		name        string
		loadTimeout string
		want        time.Duration
		wantErr     bool
	}{
		{name: "manager fallback", loadTimeout: "", want: 5 * time.Minute},
		{name: "model override", loadTimeout: "10m", want: 10 * time.Minute},
		{name: "subsecond override", loadTimeout: "250ms", want: 250 * time.Millisecond},
		{name: "invalid duration", loadTimeout: "soon", wantErr: true},
		{name: "zero duration", loadTimeout: "0s", wantErr: true},
		{name: "negative duration", loadTimeout: "-1s", wantErr: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := m.readyTimeoutFor(config.Model{LoadTimeout: tt.loadTimeout})
			if tt.wantErr {
				if err == nil {
					t.Fatal("readyTimeoutFor() error = nil, want an error")
				}
				return
			}
			if err != nil {
				t.Fatalf("readyTimeoutFor() error = %v", err)
			}
			if got != tt.want {
				t.Errorf("readyTimeoutFor() = %s, want %s", got, tt.want)
			}
		})
	}
}

func TestPerModelLoadTimeoutControlsReadinessWait(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
	}))
	defer ts.Close()

	// The manager fallback is deliberately much longer than the model's
	// override. A failing health endpoint must therefore time out quickly.
	m, fs := newTestManager(t, ts, time.Minute, 5*time.Second, time.Hour)
	publishManagerModels(m, map[string]config.Model{
		"m1": {
			Name:        "Model One",
			Cmd:         "cmd1",
			Proxy:       "http://127.0.0.1:${PORT}",
			LoadTimeout: "100ms",
		},
	}, nil)

	start := time.Now()
	_, err := m.EnsureModel("m1")
	if err == nil {
		t.Fatal("EnsureModel() error = nil, want readiness timeout")
	}
	if elapsed := time.Since(start); elapsed > 2*time.Second {
		t.Fatalf("EnsureModel() took %s; the 100ms model loadTimeout was not applied", elapsed)
	}
	if fs.count() != 1 {
		t.Fatalf("started handles = %d, want 1", fs.count())
	}
}

func TestReloadLoadTimeoutUsesLatestDefinition(t *testing.T) {
	ts := readyBackend()
	defer ts.Close()
	m, _ := newTestManager(t, ts, time.Minute, 5*time.Second, time.Hour)

	publishManagerModels(m, map[string]config.Model{
		"m1": {Name: "Old", Cmd: "oldcmd", Proxy: "http://127.0.0.1:${PORT}", LoadTimeout: "1s"},
	}, nil)
	publishManagerModels(m, map[string]config.Model{
		"m1": {Name: "New", Cmd: "newcmd", Proxy: "http://127.0.0.1:${PORT}", LoadTimeout: "250ms"},
	}, nil)

	def := m.State().Get().Config.Models["m1"]
	got, err := m.readyTimeoutFor(def)
	if err != nil {
		t.Fatalf("readyTimeoutFor() error = %v", err)
	}
	if got != 250*time.Millisecond {
		t.Errorf("timeout after reload = %s, want 250ms", got)
	}
}
