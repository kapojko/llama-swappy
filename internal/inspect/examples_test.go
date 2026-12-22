package inspect

import (
	"path/filepath"
	"testing"
)

// TestExampleScriptsParse parses every model of every machine config
// shipped in example/ and checks the derived metadata against the same
// expectations table used for the testdata fixtures. The example tree
// mirrors the config backup repository (../llama-config), so all three
// machine configs must parse successfully on both Windows and Linux.
func TestExampleMachineConfigsParse(t *testing.T) {
	checkMachineConfigs(t, filepath.Join("..", "..", "example"), machineExpectations)
}
