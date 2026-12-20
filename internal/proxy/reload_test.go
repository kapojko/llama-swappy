package proxy

import (
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"llama-swappy/internal/config"
	"llama-swappy/internal/inspect"
	"llama-swappy/internal/model"
)

func TestReloadEndpoint(t *testing.T) {
	be := backend(t)
	defer be.Close()
	srv, _, _ := newTestServer(t, be, time.Minute, nil)
	ts := httptest.NewServer(srv)
	defer ts.Close()

	calls := 0
	srv.SetReloadFunc(func() error {
		calls++
		return nil
	})
	code, body := postJSON(t, ts.URL+ReloadPath)
	if code != http.StatusOK || body["reloaded"] != true || calls != 1 {
		t.Fatalf("manual reload = code %d body %v calls %d", code, body, calls)
	}

	srv.SetReloadFunc(func() error { return errors.New("broken yaml") })
	code, body = postJSON(t, ts.URL+ReloadPath)
	if code != http.StatusBadRequest || body["reloaded"] != false || body["error"] == "" {
		t.Fatalf("failed manual reload = code %d body %v", code, body)
	}

	resp, err := http.Get(ts.URL + ReloadPath)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusMethodNotAllowed {
		t.Fatalf("GET reload status = %d, want 405", resp.StatusCode)
	}
}

func publishProxyModelsForTest(mgr *model.Manager, models map[string]config.Model, infos map[string]inspect.Info) {
	current := mgr.State().Get().Config
	next := *current
	next.Models = models
	mgr.State().ReplaceModels(&next, infos)
}

func TestReloadActiveSnapshotRoutingAndMetadata(t *testing.T) {
	for _, mode := range []string{"disabled", "deleted"} {
		t.Run(mode, func(t *testing.T) {
			be := backend(t)
			defer be.Close()
			oldInfos := map[string]inspect.Info{"m1": {ContextSize: 111, Slots: 1}}
			srv, mgr, fs := newTestServer(t, be, time.Minute, oldInfos)
			ts := httptest.NewServer(srv)
			defer ts.Close()

			resp := post(t, ts, `{"model":"m1"}`)
			resp.Body.Close()
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("initial request status = %d", resp.StatusCode)
			}

			models := map[string]config.Model{
				"m2": {Name: "Model Two", Cmd: "cmd2", Proxy: "http://127.0.0.1:${PORT}"},
			}
			wantAfterUnload := http.StatusNotFound
			if mode == "disabled" {
				disabled := false
				models["m1"] = config.Model{Name: "New name", Cmd: "newcmd", Proxy: "http://127.0.0.1:${PORT}", Enabled: &disabled}
				wantAfterUnload = http.StatusForbidden
			}
			publishProxyModelsForTest(mgr, models, map[string]inspect.Info{
				"m1": {ContextSize: 999, Slots: 8},
				"m2": {ContextSize: 222},
			})

			// The active process and its old routing/metadata remain valid.
			resp = post(t, ts, `{"model":"m1"}`)
			resp.Body.Close()
			if resp.StatusCode != http.StatusOK || fs.count() != 1 {
				t.Fatalf("active old model request status = %d handles = %d", resp.StatusCode, fs.count())
			}
			_, body := getJSON(t, ts.URL+InfoPath)
			current := body["current"].(map[string]any)
			if current["name"] != "Model One" {
				t.Fatalf("current name after reload = %v, want old name", current["name"])
			}
			modelsJSON := body["models"].([]any)
			var activeInfo map[string]any
			for _, item := range modelsJSON {
				entry := item.(map[string]any)
				if entry["key"] == "m1" {
					activeInfo = entry
				}
			}
			if activeInfo == nil || activeInfo["name"] != "Model One" || activeInfo["enabled"] != true || activeInfo["contextSize"] != float64(111) {
				t.Fatalf("active model info = %+v, want old snapshot", activeInfo)
			}

			mgr.StopAll()
			resp = post(t, ts, `{"model":"m1"}`)
			resp.Body.Close()
			if resp.StatusCode != wantAfterUnload {
				t.Fatalf("request after unload status = %d, want %d", resp.StatusCode, wantAfterUnload)
			}
			_, body = getJSON(t, ts.URL+InfoPath)
			if body["current"] != nil {
				t.Fatalf("current after unload = %v, want null", body["current"])
			}
			for _, item := range body["models"].([]any) {
				entry := item.(map[string]any)
				if entry["key"] == "m1" {
					if mode == "deleted" {
						t.Fatalf("deleted model still present after unload: %+v", entry)
					}
					if entry["name"] != "New name" || entry["enabled"] != false || entry["contextSize"] != float64(999) {
						t.Fatalf("new model info after unload = %+v", entry)
					}
				}
			}
		})
	}
}
