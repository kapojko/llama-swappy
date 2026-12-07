//go:build linux

package monitor

import (
	"os"
	"path/filepath"
	"testing"
)

// writeTestFile writes content to path, creating parent directories.
func writeTestFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

// TestLinuxDisksSataAndNvme builds a fake /proc/diskstats + hwmon tree
// and checks the SATA path (drivetemp temperature, rotational flag),
// the NVMe path (hwmon nvme temperature), the partition/loop
// exclusions and the throughput deltas.
func TestLinuxDisksSataAndNvme(t *testing.T) {
	root := t.TempDir()
	diskstats := filepath.Join(root, "diskstats")
	hwmon := filepath.Join(root, "hwmon")
	block := filepath.Join(root, "block")

	// diskstats columns: major minor name reads merged secRead msRead
	// writes merged secWrite msWrite ...  (secRead=field[5], secWrite=field[9]).
	writeTestFile(t, diskstats,
		"  8       0 sda 100 0 1000 50 200 0 300 40 0 0 0 0\n"+
			"  8      16 sdb 200 0 2000 60 400 0 500 70 0 0 0 0\n"+
			"  8       1 sda1 10 0 100 5 20 0 30 6 0 0 0 0\n"+ // partition: excluded
			"259       0 nvme0n1 300 0 3000 70 600 0 700 80 0 0 0 0\n"+
			"  7       0 loop0 0 0 0 0 0 0 0 0 0 0 0 0 0\n") // loop: excluded

	// drivetemp hwmon sensors, linked to their block devices.
	writeTestFile(t, filepath.Join(hwmon, "hwmon0", "name"), "drivetemp")
	writeTestFile(t, filepath.Join(hwmon, "hwmon0", "temp1_input"), "27000")
	if err := os.MkdirAll(filepath.Join(hwmon, "hwmon0", "device", "block", "sda"), 0o755); err != nil {
		t.Fatal(err)
	}
	writeTestFile(t, filepath.Join(hwmon, "hwmon1", "name"), "drivetemp")
	writeTestFile(t, filepath.Join(hwmon, "hwmon1", "temp1_input"), "40000")
	if err := os.MkdirAll(filepath.Join(hwmon, "hwmon1", "device", "block", "sdb"), 0o755); err != nil {
		t.Fatal(err)
	}

	// nvme hwmon sensor: device is a symlink whose base names the controller.
	writeTestFile(t, filepath.Join(hwmon, "hwmon2", "name"), "nvme")
	writeTestFile(t, filepath.Join(hwmon, "hwmon2", "temp1_input"), "41850")
	nvmeDev := filepath.Join(root, "nvme0")
	if err := os.MkdirAll(nvmeDev, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(nvmeDev, filepath.Join(hwmon, "hwmon2", "device")); err != nil {
		t.Fatal(err)
	}

	// rotational flags: sda = SSD, sdb = HDD.
	writeTestFile(t, filepath.Join(block, "sda", "queue", "rotational"), "0\n")
	writeTestFile(t, filepath.Join(block, "sdb", "queue", "rotational"), "1\n")

	// product models (device/model), trailing whitespace to be trimmed.
	writeTestFile(t, filepath.Join(block, "sda", "device", "model"), "FakeSSD 123 \n")
	writeTestFile(t, filepath.Join(block, "sdb", "device", "model"), "FakeHDD 456\n")
	writeTestFile(t, filepath.Join(block, "nvme0n1", "device", "model"), "FakeNVMe 789\n")

	n := &linuxDisks{
		log:       testLogger(),
		diskstats: diskstats,
		hwmonDir:  hwmon,
		blockDir:  block,
		prev:      map[string][2]int64{},
	}

	first := n.sample()
	if len(first) != 3 {
		t.Fatalf("first sample: got %d disks, want 3 (sda, sdb, nvme0n1): %+v", len(first), first)
	}
	byName := map[string]DiskSample{}
	for _, d := range first {
		byName[d.Name] = d
	}

	sda := byName["sda"]
	if sda.Kind != DiskKindSATA {
		t.Errorf("sda kind = %q, want sata", sda.Kind)
	}
	if sda.TempC == nil || *sda.TempC != 27.0 {
		t.Errorf("sda temp = %v, want 27", deref(sda.TempC))
	}
	if sda.Rotational == nil || *sda.Rotational != false {
		t.Errorf("sda rotational = %v, want false", deref(sda.Rotational))
	}
	if sda.Model != "FakeSSD 123" {
		t.Errorf("sda model = %q, want FakeSSD 123 (trimmed)", sda.Model)
	}
	if sda.ReadBps != nil {
		t.Errorf("sda first-sample read = %v, want nil (baseline only)", deref(sda.ReadBps))
	}

	sdb := byName["sdb"]
	if sdb.Kind != DiskKindSATA {
		t.Errorf("sdb kind = %q, want sata", sdb.Kind)
	}
	if sdb.TempC == nil || *sdb.TempC != 40.0 {
		t.Errorf("sdb temp = %v, want 40", deref(sdb.TempC))
	}
	if sdb.Rotational == nil || *sdb.Rotational != true {
		t.Errorf("sdb rotational = %v, want true", deref(sdb.Rotational))
	}
	if sdb.Model != "FakeHDD 456" {
		t.Errorf("sdb model = %q, want FakeHDD 456", sdb.Model)
	}

	nvme := byName["nvme0n1"]
	if nvme.Kind != DiskKindNVMe {
		t.Errorf("nvme0n1 kind = %q, want nvme", nvme.Kind)
	}
	if nvme.TempC == nil || *nvme.TempC != 41.85 {
		t.Errorf("nvme0n1 temp = %v, want 41.85", deref(nvme.TempC))
	}
	if nvme.Rotational != nil {
		t.Errorf("nvme0n1 rotational = %v, want nil (only SATA carries it)", deref(nvme.Rotational))
	}
	if nvme.Model != "FakeNVMe 789" {
		t.Errorf("nvme0n1 model = %q, want FakeNVMe 789", nvme.Model)
	}

	// Second sample: bump the sector counters and check the deltas.
	writeTestFile(t, diskstats,
		"  8       0 sda 110 0 1100 55 220 0 330 44 0 0 0 0\n"+
			"  8      16 sdb 210 0 2100 66 420 0 550 77 0 0 0 0\n"+
			"  8       1 sda1 11 0 110 5 22 0 33 6 0 0 0 0\n"+
			"259       0 nvme0n1 310 0 3100 77 620 0 720 84 0 0 0 0\n"+
			"  7       0 loop0 0 0 0 0 0 0 0 0 0 0 0 0 0\n")
	second := n.sample()
	byName2 := map[string]DiskSample{}
	for _, d := range second {
		byName2[d.Name] = d
	}
	// sda sectorsRead 1000 -> 1100 = +100 sectors = +51200 bytes.
	if byName2["sda"].ReadBps == nil || *byName2["sda"].ReadBps != 51200 {
		t.Errorf("sda second-sample read = %v, want 51200", deref(byName2["sda"].ReadBps))
	}
	// sda sectorsWritten 300 -> 330 = +30 sectors = +15360 bytes.
	if byName2["sda"].WriteBps == nil || *byName2["sda"].WriteBps != 15360 {
		t.Errorf("sda second-sample write = %v, want 15360", deref(byName2["sda"].WriteBps))
	}
}

// TestLinuxDisksNoDrivetemp checks the degradation path: with no
// drivetemp sensors the SATA disks are still listed (kind, rotational,
// throughput) but without a temperature.
func TestLinuxDisksNoDrivetemp(t *testing.T) {
	root := t.TempDir()
	diskstats := filepath.Join(root, "diskstats")
	hwmon := filepath.Join(root, "hwmon")
	block := filepath.Join(root, "block")

	writeTestFile(t, diskstats, "  8 0 sda 100 0 1000 50 200 0 300 40 0 0 0 0\n")
	writeTestFile(t, filepath.Join(block, "sda", "queue", "rotational"), "0\n")
	// An unrelated hwmon sensor (not drivetemp) must be ignored.
	writeTestFile(t, filepath.Join(hwmon, "hwmon0", "name"), "coretemp")
	writeTestFile(t, filepath.Join(hwmon, "hwmon0", "temp1_input"), "35000")

	n := &linuxDisks{
		log:       testLogger(),
		diskstats: diskstats,
		hwmonDir:  hwmon,
		blockDir:  block,
		prev:      map[string][2]int64{},
	}
	disks := n.sample()
	if len(disks) != 1 {
		t.Fatalf("got %d disks, want 1", len(disks))
	}
	if disks[0].TempC != nil {
		t.Errorf("sda temp = %v, want nil (no drivetemp)", deref(disks[0].TempC))
	}
	if disks[0].Kind != DiskKindSATA {
		t.Errorf("sda kind = %q, want sata", disks[0].Kind)
	}
	if disks[0].Rotational == nil || *disks[0].Rotational != false {
		t.Errorf("sda rotational = %v, want false", deref(disks[0].Rotational))
	}
}
