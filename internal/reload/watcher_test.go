package reload

import (
	"context"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"
)

func testLogger() *slog.Logger {
	return slog.New(slog.NewTextHandler(io.Discard, nil))
}

func waitChange(t *testing.T, changes <-chan struct{}) {
	t.Helper()
	select {
	case <-changes:
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for config change")
	}
}

func drainChanges(changes <-chan struct{}) {
	for {
		select {
		case <-changes:
		default:
			return
		}
	}
}

func TestWatcherDirectWriteAndAtomicRename(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "config.yaml")
	if err := os.WriteFile(path, []byte("before"), 0o600); err != nil {
		t.Fatal(err)
	}
	changes := make(chan struct{}, 16)
	watcher, err := New(context.Background(), path, testLogger(), func() { changes <- struct{}{} })
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(watcher.Close)

	if err := os.WriteFile(path, []byte("after direct write"), 0o600); err != nil {
		t.Fatal(err)
	}
	waitChange(t, changes)
	drainChanges(changes)

	// Some Windows filesystems cannot rename over an existing file. Remove
	// it first there; the directory watch must still observe the replacement.
	if runtime.GOOS == "windows" {
		if err := os.Remove(path); err != nil {
			t.Fatal(err)
		}
	}
	replacement := filepath.Join(dir, "replacement.yaml")
	if err := os.WriteFile(replacement, []byte("after rename"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(replacement, path); err != nil {
		t.Fatalf("rename replacement: %v", err)
	}
	waitChange(t, changes)
}

func TestWatcherIgnoresOtherFilesAndClose(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "config.yaml")
	if err := os.WriteFile(path, []byte("config"), 0o600); err != nil {
		t.Fatal(err)
	}
	changes := make(chan struct{}, 16)
	watcher, err := New(context.Background(), path, testLogger(), func() { changes <- struct{}{} })
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	if err := os.WriteFile(filepath.Join(dir, "other.yaml"), []byte("other"), 0o600); err != nil {
		t.Fatal(err)
	}
	select {
	case <-changes:
		t.Fatal("callback invoked for an unrelated file")
	case <-time.After(400 * time.Millisecond):
	}

	watcher.Close()
	watcher.Close() // idempotent
	if err := os.WriteFile(path, []byte("after close"), 0o600); err != nil {
		t.Fatal(err)
	}
	select {
	case <-changes:
		t.Fatal("callback invoked after Close")
	case <-time.After(400 * time.Millisecond):
	}
}

func TestWatcherInvalidDirectory(t *testing.T) {
	_, err := New(context.Background(), filepath.Join(t.TempDir(), "missing", "config.yaml"), testLogger(), nil)
	if err == nil {
		t.Fatal("expected an error for a missing parent directory")
	}
}
