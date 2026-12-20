package cmd

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"llama-swappy/internal/proxy"
	"llama-swappy/internal/testutil"
)

type reloadInfo struct {
	Current *struct {
		Key  string `json:"key"`
		Name string `json:"name"`
	} `json:"current"`
	Models []struct {
		Key     string `json:"key"`
		Name    string `json:"name"`
		Enabled bool   `json:"enabled"`
	} `json:"models"`
}

func reloadBool(v bool) *bool { return &v }

func reloadIntegrationConfig(ttl int, port string, bin string, reloadEnabled *bool, backupDir, machine, first, second string) string {
	var b strings.Builder
	fmt.Fprintf(&b, "globalTTL: %d\nstartPort: %s\n", ttl, port)
	if reloadEnabled != nil {
		fmt.Fprintf(&b, "reload:\n  enabled: %t\n", *reloadEnabled)
	}
	if backupDir != "" {
		fmt.Fprintf(&b, "backup:\n  enabled: true\n  dir: %q\n  machineName: %s\n", backupDir, machine)
	}
	b.WriteString("models:\n")
	for key, name := range map[string]string{"m1": first, "m2": second} {
		fmt.Fprintf(&b, "  %s:\n    name: %s\n    cmd: |-\n      %s -port ${PORT}\n    proxy: http://127.0.0.1:${PORT}\n", key, name, bin)
	}
	return b.String()
}

func startReloadApp(t *testing.T, cfgPath, listen string) (string, context.CancelFunc, <-chan error) {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- run(ctx, cfgPath, listen) }()
	base := "http://" + listen
	deadline := time.Now().Add(20 * time.Second)
	for time.Now().Before(deadline) {
		resp, err := http.Get(base + proxy.InfoPath)
		if err == nil {
			resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				return base, cancel, done
			}
		}
		select {
		case err := <-done:
			cancel()
			t.Fatalf("application exited during startup: %v", err)
		default:
		}
		time.Sleep(100 * time.Millisecond)
	}
	cancel()
	t.Fatal("application did not start")
	return "", cancel, done
}

func stopReloadApp(t *testing.T, cancel context.CancelFunc, done <-chan error) {
	t.Helper()
	cancel()
	select {
	case err := <-done:
		if err != nil {
			t.Errorf("run: %v", err)
		}
	case <-time.After(20 * time.Second):
		t.Error("application did not shut down")
	}
}

func getReloadInfo(t *testing.T, base string) reloadInfo {
	t.Helper()
	resp, err := http.Get(base + proxy.InfoPath)
	if err != nil {
		t.Fatalf("GET info: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		t.Fatalf("GET info status = %d: %s", resp.StatusCode, body)
	}
	var info reloadInfo
	if err := json.NewDecoder(resp.Body).Decode(&info); err != nil {
		t.Fatalf("decode info: %v", err)
	}
	return info
}

func modelName(info reloadInfo, key string) string {
	for _, model := range info.Models {
		if model.Key == key {
			return model.Name
		}
	}
	return ""
}

func waitModelName(t *testing.T, base, key, want string) reloadInfo {
	t.Helper()
	deadline := time.Now().Add(15 * time.Second)
	for time.Now().Before(deadline) {
		info := getReloadInfo(t, base)
		if modelName(info, key) == want {
			return info
		}
		time.Sleep(100 * time.Millisecond)
	}
	t.Fatalf("model %s did not reach name %q; last info: %+v", key, want, getReloadInfo(t, base))
	return reloadInfo{}
}

func postReloadRequest(t *testing.T, base, path, model string) (int, []byte) {
	t.Helper()
	var body io.Reader
	if model != "" {
		body = bytes.NewBufferString(fmt.Sprintf(`{"model":%q}`, model))
	}
	resp, err := http.Post(base+path, "application/json", body)
	if err != nil {
		t.Fatalf("POST %s: %v", path, err)
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read POST %s response: %v", path, err)
	}
	return resp.StatusCode, data
}

func TestConfigReloadAutomatic(t *testing.T) {
	bin := testutil.BuildFakeServer(t)
	modelPort := testutil.FreePort(t)
	otherPort := testutil.FreePort(t)
	listenPort := testutil.FreePort(t)
	dir := t.TempDir()
	cfgPath := filepath.Join(dir, "config.yaml")
	backupDir := filepath.Join(dir, "startup-backup")
	newBackupDir := filepath.Join(dir, "new-backup")
	t.Setenv("LLAMA_SWAPPY_CAPS_FILE", filepath.Join(dir, "caps.json"))
	writeReloadTestConfig(t, cfgPath, reloadIntegrationConfig(900, modelPort, bin, nil, backupDir, "reload-test", "Old", "Old Two"))
	base, cancel, done := startReloadApp(t, cfgPath, "127.0.0.1:"+listenPort)
	defer stopReloadApp(t, cancel, done)

	status, body := postReloadRequest(t, base, "/v1/chat/completions", "m1")
	if status != http.StatusOK {
		t.Fatalf("initial model request = %d: %s", status, body)
	}

	// Broken YAML is ignored by the automatic watcher.
	writeReloadTestConfig(t, cfgPath, "{{{")
	time.Sleep(600 * time.Millisecond)
	if got := modelName(getReloadInfo(t, base), "m2"); got != "Old Two" {
		t.Fatalf("broken YAML changed model config: m2 name = %q", got)
	}

	// The new file deliberately changes restart-only fields and backup
	// settings. The inactive m2 entry makes the accepted reload observable
	// while m1 remains active with its old snapshot.
	writeReloadTestConfig(t, cfgPath, reloadIntegrationConfig(1, otherPort, bin, nil, newBackupDir, "new-backup", "New", "New Two"))
	info := waitModelName(t, base, "m2", "New Two")
	if info.Current == nil || info.Current.Name != "Old" {
		t.Fatalf("active model did not retain old snapshot: %+v", info.Current)
	}
	time.Sleep(1200 * time.Millisecond)
	if info = getReloadInfo(t, base); info.Current == nil || info.Current.Name != "Old" {
		t.Fatalf("new globalTTL was applied live: %+v", info.Current)
	}

	backupPath := filepath.Join(backupDir, "reload-test", "config.yaml")
	backupData, err := os.ReadFile(backupPath)
	if err != nil {
		t.Fatalf("read reloaded backup: %v", err)
	}
	if !bytes.Contains(backupData, []byte("name: New")) || !bytes.Contains(backupData, []byte("name: New Two")) {
		t.Fatalf("backup does not contain reloaded models:\n%s", backupData)
	}
	if _, err := os.Stat(newBackupDir); !os.IsNotExist(err) {
		t.Fatalf("new backup directory was used live: %v", err)
	}

	status, body = postReloadRequest(t, base, proxy.UnloadPath, "")
	if status != http.StatusOK {
		t.Fatalf("unload = %d: %s", status, body)
	}
	status, body = postReloadRequest(t, base, "/v1/chat/completions", "m1")
	if status != http.StatusOK {
		t.Fatalf("request with reloaded config = %d: %s", status, body)
	}
	if info = getReloadInfo(t, base); info.Current == nil || info.Current.Name != "New" {
		t.Fatalf("new model did not start after unload: %+v", info.Current)
	}
}

func TestConfigReloadManualWhenAutomaticDisabled(t *testing.T) {
	bin := testutil.BuildFakeServer(t)
	modelPort := testutil.FreePort(t)
	listenPort := testutil.FreePort(t)
	dir := t.TempDir()
	cfgPath := filepath.Join(dir, "config.yaml")
	t.Setenv("LLAMA_SWAPPY_CAPS_FILE", filepath.Join(dir, "caps.json"))
	writeReloadTestConfig(t, cfgPath, reloadIntegrationConfig(900, modelPort, bin, reloadBool(false), "", "", "Old", "Old Two"))
	base, cancel, done := startReloadApp(t, cfgPath, "127.0.0.1:"+listenPort)
	defer stopReloadApp(t, cancel, done)

	writeReloadTestConfig(t, cfgPath, reloadIntegrationConfig(900, modelPort, bin, reloadBool(false), "", "", "New", "New Two"))
	time.Sleep(600 * time.Millisecond)
	if got := modelName(getReloadInfo(t, base), "m1"); got != "Old" {
		t.Fatalf("automatic reload ran while disabled: m1 name = %q", got)
	}
	status, body := postReloadRequest(t, base, proxy.ReloadPath, "")
	if status != http.StatusOK || !bytes.Contains(body, []byte(`"reloaded":true`)) {
		t.Fatalf("manual reload = %d: %s", status, body)
	}
	if got := modelName(getReloadInfo(t, base), "m1"); got != "New" {
		t.Fatalf("manual reload did not apply config: m1 name = %q", got)
	}

	writeReloadTestConfig(t, cfgPath, "{{{")
	status, body = postReloadRequest(t, base, proxy.ReloadPath, "")
	if status != http.StatusBadRequest || !bytes.Contains(body, []byte(`"reloaded":false`)) {
		t.Fatalf("invalid manual reload = %d: %s", status, body)
	}
	if got := modelName(getReloadInfo(t, base), "m1"); got != "New" {
		t.Fatalf("invalid manual reload changed config: m1 name = %q", got)
	}
}

// TestConfigReloadWSL runs the real reload integration tests in the default
// WSL distro when the suite is executed on Windows, matching the existing
// integration-test pattern in internal/proxy.
func TestConfigReloadWSL(t *testing.T) {
	if runtime.GOOS != "windows" {
		t.Skip("Windows only: delegates reload integration tests to WSL")
	}
	if _, err := exec.LookPath("wsl"); err != nil {
		t.Skip("wsl not available on this machine")
	}
	absRoot, err := filepath.Abs("..")
	if err != nil {
		t.Fatalf("repo root: %v", err)
	}
	out, err := exec.Command("wsl", "-e", "wslpath", "-u", absRoot).Output()
	if err != nil {
		t.Skipf("wslpath failed: %v", err)
	}
	wslRoot := strings.TrimSpace(string(out))
	verOut, err := exec.Command("wsl", "-e", "bash", "-c", `if command -v go >/dev/null 2>&1; then go version; elif [ -x "$HOME/sdk/go/bin/go" ]; then "$HOME/sdk/go/bin/go" version; elif [ -x /usr/local/go/bin/go ]; then /usr/local/go/bin/go version; else echo NO_GO; fi`).Output()
	if err != nil {
		t.Fatalf("wsl go version: %v", err)
	}
	if strings.Contains(string(verOut), "NO_GO") {
		t.Skip("no modern Go toolchain in WSL ($HOME/sdk/go)")
	}
	cmdStr := fmt.Sprintf(`export PATH=/usr/local/go/bin:$HOME/sdk/go/bin:$PATH; cd %s && go test -count=1 -timeout 15m -run '^TestConfigReload(Automatic|Manual)' ./cmd`, wslRoot)
	res, err := exec.Command("wsl", "-e", "bash", "-c", cmdStr).CombinedOutput()
	if err != nil {
		t.Fatalf("go test inside WSL failed: %v\n%s", err, res)
	}
}
