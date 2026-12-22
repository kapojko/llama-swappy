package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"gopkg.in/yaml.v3"
)

const validYAML = `
globalTTL: 900
startPort: 12390
models:
  m1:
    name: "Model One"
    cmd: env PORT=${PORT} /home/yury/run_m1.sh
    proxy: http://127.0.0.1:${PORT}
  m2:
    name: "Model Two"
    cmd: env PORT=${PORT} /home/yury/run_m2.sh
    proxy: http://127.0.0.1:${PORT}
`

func writeConfig(t *testing.T, content string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "config.yaml")
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatalf("write config: %v", err)
	}
	return path
}

func TestLoadValid(t *testing.T) {
	c, err := Load(writeConfig(t, validYAML))
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if c.GlobalTTL != 900 {
		t.Errorf("GlobalTTL = %d, want 900", c.GlobalTTL)
	}
	if c.StartPort != 12390 {
		t.Errorf("StartPort = %d, want 12390", c.StartPort)
	}
	if len(c.Models) != 2 {
		t.Fatalf("len(Models) = %d, want 2", len(c.Models))
	}
	m := c.Models["m1"]
	if m.Name != "Model One" {
		t.Errorf("m1.Name = %q, want %q", m.Name, "Model One")
	}
	got := m.ProxyURL(12390)
	want := "http://127.0.0.1:12390"
	if got != want {
		t.Errorf("ProxyURL = %q, want %q", got, want)
	}
}

func TestLoadMissingFile(t *testing.T) {
	if _, err := Load(filepath.Join(t.TempDir(), "nope.yaml")); err == nil {
		t.Fatal("expected error for missing file")
	}
}

func TestLoadInvalidYAML(t *testing.T) {
	if _, err := Load(writeConfig(t, "{{{")); err == nil {
		t.Fatal("expected error for invalid yaml")
	}
}

func TestValidate(t *testing.T) {
	cases := []struct {
		name    string
		mutate  func(*Config)
		wantErr string
	}{
		{"zero ttl", func(c *Config) { c.GlobalTTL = 0 }, "globalTTL"},
		{"negative ttl", func(c *Config) { c.GlobalTTL = -1 }, "globalTTL"},
		{"port too low", func(c *Config) { c.StartPort = 0 }, "startPort"},
		{"port too high", func(c *Config) { c.StartPort = 70000 }, "startPort"},
		{"no models", func(c *Config) { c.Models = nil }, "at least one model"},
		{"empty name", func(c *Config) { m := c.Models["m1"]; m.Name = ""; c.Models["m1"] = m }, "name is required"},
		{"empty cmd", func(c *Config) { m := c.Models["m1"]; m.Cmd = "   "; c.Models["m1"] = m }, "cmd is required"},
		{"proxy without placeholder", func(c *Config) { m := c.Models["m1"]; m.Proxy = "http://127.0.0.1:12390"; c.Models["m1"] = m }, "proxy must contain"},
		{"negative maxTokens", func(c *Config) { m := c.Models["m1"]; m.MaxTokens = -1; c.Models["m1"] = m }, "maxTokens"},
		{"invalid loadTimeout", func(c *Config) { m := c.Models["m1"]; m.LoadTimeout = "soon"; c.Models["m1"] = m }, "loadTimeout"},
		{"zero loadTimeout", func(c *Config) { m := c.Models["m1"]; m.LoadTimeout = "0s"; c.Models["m1"] = m }, "loadTimeout"},
		{"negative loadTimeout", func(c *Config) { m := c.Models["m1"]; m.LoadTimeout = "-1s"; c.Models["m1"] = m }, "loadTimeout"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			c, err := Load(writeConfig(t, validYAML))
			if err != nil {
				t.Fatalf("Load: %v", err)
			}
			tc.mutate(c)
			err = c.Validate()
			if err == nil {
				t.Fatal("expected validation error, got nil")
			}
			if !strings.Contains(err.Error(), tc.wantErr) {
				t.Errorf("error = %q, want it to contain %q", err.Error(), tc.wantErr)
			}
		})
	}
}

func TestLoadExampleFile(t *testing.T) {
	// The shipped example configs (one directory per machine) must
	// parse and carry a sane model set. They are decoded as YAML only:
	// Load would reject the machine-specific absolute paths (Linux
	// log dirs on a Windows machine, and vice versa), which is expected
	// for configs designed for the host machine they came from.
	exampleRoot := filepath.Join("..", "..", "example")
	machines, err := os.ReadDir(exampleRoot)
	if err != nil {
		t.Fatalf("read example dir: %v", err)
	}
	if len(machines) == 0 {
		t.Fatal("example/ holds no machine directories")
	}
	totalModels := 0
	for _, md := range machines {
		if !md.IsDir() {
			continue
		}
		machine := md.Name()
		data, err := os.ReadFile(filepath.Join(exampleRoot, machine, "llama-swap-config.yaml"))
		if err != nil {
			t.Errorf("machine %s: read config: %v", machine, err)
			continue
		}
		var cfg struct {
			GlobalTTL int `yaml:"globalTTL"`
			StartPort int `yaml:"startPort"`
			Models    map[string]struct {
				Name  string `yaml:"name"`
				Cmd   string `yaml:"cmd"`
				Proxy string `yaml:"proxy"`
			} `yaml:"models"`
		}
		if err := yaml.Unmarshal(data, &cfg); err != nil {
			t.Errorf("machine %s: parse config: %v", machine, err)
			continue
		}
		if cfg.GlobalTTL <= 0 {
			t.Errorf("machine %s: globalTTL = %d, want > 0", machine, cfg.GlobalTTL)
		}
		if cfg.StartPort <= 0 {
			t.Errorf("machine %s: startPort = %d, want > 0", machine, cfg.StartPort)
		}
		if len(cfg.Models) == 0 {
			t.Errorf("machine %s: config has no models", machine)
		}
		totalModels += len(cfg.Models)
		for key, m := range cfg.Models {
			if m.Name == "" {
				t.Errorf("machine %s model %s: name is empty", machine, key)
			}
			if m.Cmd == "" {
				t.Errorf("machine %s model %s: cmd is empty", machine, key)
			}
			if m.Proxy == "" {
				t.Errorf("machine %s model %s: proxy is empty", machine, key)
			}
		}
	}
	if totalModels < 16 {
		t.Errorf("example/ holds %d models total, want at least 16 (three machine configs)", totalModels)
	}
}

func TestValidateMonitor(t *testing.T) {
	validCfg := func() *Config {
		return &Config{
			GlobalTTL: 900,
			StartPort: 12390,
			Models: map[string]Model{
				"m1": {Name: "M", Cmd: "c", Proxy: "http://127.0.0.1:${PORT}"},
			},
		}
	}
	base := func() *MonitorConfig {
		return &MonitorConfig{Enabled: true, LogDir: filepath.Join(t.TempDir(), "logs")}
	}
	cases := []struct {
		name    string
		mutate  func(*MonitorConfig)
		wantErr string
	}{
		{"bad interval", func(m *MonitorConfig) { m.Interval = "five" }, "interval"},
		{"zero interval", func(m *MonitorConfig) { m.Interval = "0s" }, "interval"},
		{"relative logDir", func(m *MonitorConfig) { m.LogDir = "logs" }, "logDir"},
		{"negative retention", func(m *MonitorConfig) { m.RetentionDays = -1 }, "retentionDays"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			c := validCfg()
			c.Monitor = base()
			tc.mutate(c.Monitor)
			err := c.Validate()
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Errorf("Validate() = %v, want error containing %q", err, tc.wantErr)
			}
		})
	}
	// A disabled or absent section is always valid, whatever it says.
	for _, m := range []*MonitorConfig{nil, {Enabled: false, Interval: "garbage"}} {
		c := validCfg()
		c.Monitor = m
		if err := c.Validate(); err != nil {
			t.Errorf("Validate() with monitor %v = %v, want nil", m, err)
		}
	}
}

func TestLoadMonitorSection(t *testing.T) {
	logDir := filepath.Join(t.TempDir(), "monitor-logs")
	yaml := validYAML + `
monitor:
  enabled: true
  logDir: ` + logDir + `
  interval: 5s
  retentionDays: 14
`
	c, err := Load(writeConfig(t, yaml))
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if c.Monitor == nil || !c.Monitor.Enabled || c.Monitor.LogDir != logDir ||
		c.Monitor.Interval != "5s" || c.Monitor.RetentionDays != 14 {
		t.Fatalf("Monitor = %+v", c.Monitor)
	}
}

func TestValidatePoweroff(t *testing.T) {
	validCfg := func() *Config {
		return &Config{
			GlobalTTL: 900,
			StartPort: 12390,
			Models: map[string]Model{
				"m1": {Name: "M", Cmd: "c", Proxy: "http://127.0.0.1:${PORT}"},
			},
		}
	}
	// A disabled or absent section is always valid, whatever it says.
	for _, p := range []*PoweroffConfig{nil, {Enabled: false, IdleSeconds: 0}, {Enabled: false, IdleSeconds: -5}} {
		c := validCfg()
		c.Poweroff = p
		if err := c.Validate(); err != nil {
			t.Errorf("Validate() with poweroff %+v = %v, want nil", p, err)
		}
	}
	cases := []struct {
		name string
		pc   *PoweroffConfig
	}{
		{"zero idleSeconds", &PoweroffConfig{Enabled: true}},
		{"negative idleSeconds", &PoweroffConfig{Enabled: true, IdleSeconds: -1}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			c := validCfg()
			c.Poweroff = tc.pc
			err := c.Validate()
			if err == nil || !strings.Contains(err.Error(), "poweroff: idleSeconds") {
				t.Errorf("Validate() = %v, want error about poweroff idleSeconds", err)
			}
		})
	}
	// Enabled with idleSeconds set is valid on any platform (the
	// command default / platform check lives in poweroff.New).
	c := validCfg()
	c.Poweroff = &PoweroffConfig{Enabled: true, IdleSeconds: 3600}
	if err := c.Validate(); err != nil {
		t.Errorf("Validate() with enabled poweroff = %v, want nil", err)
	}
}

func TestLoadPoweroffSection(t *testing.T) {
	yaml := validYAML + `
poweroff:
  enabled: true
  idleSeconds: 3600
  command: "/usr/bin/systemctl poweroff"
`
	c, err := Load(writeConfig(t, yaml))
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if c.Poweroff == nil || !c.Poweroff.Enabled || c.Poweroff.IdleSeconds != 3600 ||
		c.Poweroff.Command != "/usr/bin/systemctl poweroff" {
		t.Fatalf("Poweroff = %+v", c.Poweroff)
	}
}

func TestValidateBackup(t *testing.T) {
	validCfg := func() *Config {
		return &Config{
			GlobalTTL: 900,
			StartPort: 12390,
			Models: map[string]Model{
				"m1": {Name: "M", Cmd: "c", Proxy: "http://127.0.0.1:${PORT}"},
			},
		}
	}
	// A disabled or absent section is always valid, whatever it says.
	for _, b := range []*BackupConfig{nil, {Enabled: false, Dir: ""}, {Enabled: false, Dir: "relative"}} {
		c := validCfg()
		c.Backup = b
		if err := c.Validate(); err != nil {
			t.Errorf("Validate() with backup %+v = %v, want nil", b, err)
		}
	}
	absDir := filepath.Join(t.TempDir(), "backups")
	cases := []struct {
		name    string
		b       *BackupConfig
		wantErr string
	}{
		{"missing dir", &BackupConfig{Enabled: true}, "dir is required"},
		{"relative dir", &BackupConfig{Enabled: true, Dir: "backups"}, "absolute path"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			c := validCfg()
			c.Backup = tc.b
			err := c.Validate()
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Errorf("Validate() = %v, want error containing %q", err, tc.wantErr)
			}
		})
	}
	// Enabled with an absolute dir is valid, with or without a machine name.
	for _, b := range []*BackupConfig{{Enabled: true, Dir: absDir}, {Enabled: true, Dir: absDir, MachineName: "workpc"}} {
		c := validCfg()
		c.Backup = b
		if err := c.Validate(); err != nil {
			t.Errorf("Validate() with backup %+v = %v, want nil", b, err)
		}
	}
}

func TestLoadBackupSection(t *testing.T) {
	absDir := filepath.Join(t.TempDir(), "backups")
	yaml := validYAML + `
backup:
  enabled: true
  dir: ` + absDir + `
  machineName: workpc
`
	c, err := Load(writeConfig(t, yaml))
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if c.Backup == nil || !c.Backup.Enabled || c.Backup.Dir != absDir || c.Backup.MachineName != "workpc" {
		t.Fatalf("Backup = %+v", c.Backup)
	}
}

func TestLoadModelEnabledFlag(t *testing.T) {
	yaml := strings.Replace(validYAML, "    proxy: http://127.0.0.1:${PORT}\n  m2:",
		"    proxy: http://127.0.0.1:${PORT}\n    enabled: false\n  m2:", 1)
	c, err := Load(writeConfig(t, yaml))
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if c.Models["m1"].IsEnabled() {
		t.Error("m1.IsEnabled() = true, want false (enabled: false)")
	}
	if !c.Models["m2"].IsEnabled() {
		t.Error("m2.IsEnabled() = false, want true (key omitted)")
	}
}

func TestModelIsEnabled(t *testing.T) {
	f, tr := false, true
	cases := []struct {
		e    *bool
		want bool
	}{
		{nil, true}, // key omitted -> enabled
		{&tr, true}, // explicit enabled: true
		{&f, false}, // explicit enabled: false
	}
	for _, tc := range cases {
		m := Model{Enabled: tc.e}
		if got := m.IsEnabled(); got != tc.want {
			t.Errorf("IsEnabled(Enabled=%v) = %v, want %v", tc.e, got, tc.want)
		}
	}
}

func TestLoadMaxTokensOverride(t *testing.T) {
	yaml := strings.Replace(validYAML, "    proxy: http://127.0.0.1:${PORT}\n  m2:",
		"    proxy: http://127.0.0.1:${PORT}\n    maxTokens: 4096\n  m2:", 1)
	c, err := Load(writeConfig(t, yaml))
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if c.Models["m1"].MaxTokens != 4096 {
		t.Errorf("m1.MaxTokens = %d, want 4096", c.Models["m1"].MaxTokens)
	}
	if c.Models["m2"].MaxTokens != 0 {
		t.Errorf("m2.MaxTokens = %d, want 0 (unset)", c.Models["m2"].MaxTokens)
	}
}

func TestLoadLoadTimeoutOverride(t *testing.T) {
	yaml := strings.Replace(validYAML, "    proxy: http://127.0.0.1:${PORT}\n  m2:",
		"    proxy: http://127.0.0.1:${PORT}\n    loadTimeout: 10m\n  m2:", 1)
	c, err := Load(writeConfig(t, yaml))
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if got := c.Models["m1"].LoadTimeout; got != "10m" {
		t.Errorf("m1.LoadTimeout = %q, want 10m", got)
	}
	d, err := c.Models["m1"].LoadTimeoutDuration()
	if err != nil {
		t.Fatalf("LoadTimeoutDuration: %v", err)
	}
	if d != 10*time.Minute {
		t.Errorf("m1 load timeout = %s, want 10m", d)
	}
	if got := c.Models["m2"].LoadTimeout; got != "" {
		t.Errorf("m2.LoadTimeout = %q, want empty (unset)", got)
	}
}
