package config

import "testing"

func TestReloadEnabledDefaults(t *testing.T) {
	tests := []struct {
		name string
		yaml string
		want bool
	}{
		{name: "absent", yaml: validYAML, want: true},
		{name: "empty section", yaml: validYAML + "reload: {}\n", want: true},
		{name: "explicit true", yaml: validYAML + "reload:\n  enabled: true\n", want: true},
		{name: "explicit false", yaml: validYAML + "reload:\n  enabled: false\n", want: false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg, err := Load(writeConfig(t, tt.yaml))
			if err != nil {
				t.Fatalf("Load: %v", err)
			}
			if got := cfg.Reload.IsEnabled(); got != tt.want {
				t.Fatalf("Reload.IsEnabled() = %v, want %v", got, tt.want)
			}
		})
	}
}
